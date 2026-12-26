"""Free-text columns: detection, TF-IDF + SVD, and pretrained sentence embeddings.

A free-text column (descriptions, comments, titles) used to be treated as a category: every distinct sentence
became its own level, so the models learned almost nothing from it. Here each text column becomes a few dense
numeric features, fitted inside each CV fold like every other preprocessing step:

* ``method="tfidf"``: word 1-2-gram and character 3-5-gram TF-IDF, reduced by truncated SVD (latent semantic
  analysis). No extra dependencies, fast, a strong baseline.
* ``method="embedding"``: a pretrained sentence-embedding model, frozen, then PCA inside the fold. Embeddings
  capture meaning (synonyms, paraphrases, other languages) that word counts miss. The model runs locally:
  ``fastembed`` (ONNX, no PyTorch) by default, or sentence-transformers, or a local Ollama / LM Studio server.

Folds are fixed for a whole search, so the text step of a fold is identical for every trial. It is fitted once
and shared (an in-process cache keyed by the fold's texts); embeddings are computed once per distinct text.
"""
from __future__ import annotations

import hashlib
import os
import threading
from collections import OrderedDict

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# A column is free text when its values are long and mostly different (IDs and codes are short).
TEXT_MIN_MEAN_CHARS = 30
TEXT_MIN_MEAN_WORDS = 4
TEXT_MIN_UNIQUE_RATIO = 0.3

# Named embedding models (all run locally through fastembed; downloaded once on first use).
EMBEDDING_PRESETS = {
    "fast": "fastembed:minishlab/potion-multilingual-128M",                       # static vectors, ~100 languages
    "balanced": "fastembed:sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",  # 50 languages, 220 MB
    "best": "fastembed:Qwen/Qwen3-Embedding-0.6B-Q",                              # multilingual, 1.1 GB
}
DEFAULT_EMBEDDER = "balanced"


def is_text(s: pd.Series, sample: int = 2000) -> bool:
    """Long, mostly distinct strings."""
    if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
        return False
    v = s.dropna()
    if len(v) < 20:
        return False
    v = v.sample(min(sample, len(v)), random_state=0).astype(str)
    if v.str.len().mean() < TEXT_MIN_MEAN_CHARS or v.str.split().str.len().mean() < TEXT_MIN_MEAN_WORDS:
        return False
    return v.nunique() >= TEXT_MIN_UNIQUE_RATIO * len(v)


def detect_text_columns(X: pd.DataFrame, candidates) -> list:
    return [c for c in candidates if is_text(X[c])]


def _texts(X) -> pd.Series:
    col = X.iloc[:, 0] if isinstance(X, pd.DataFrame) else pd.Series(np.asarray(X, dtype=object).reshape(len(X), -1)[:, 0])
    return col.astype(object).where(col.notna(), "").astype(str).reset_index(drop=True)


def _digest(texts: pd.Series, *parts) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(repr(parts).encode())
    h.update(pd.util.hash_pandas_object(texts, index=False).to_numpy().tobytes())
    return h.hexdigest()


class _LRU:
    """Small thread-safe cache with one lock per key, so parallel trials compute each entry once."""

    def __init__(self, size: int):
        self.size, self.data, self.lock, self.key_locks = size, OrderedDict(), threading.Lock(), {}

    def get_or_compute(self, key, compute):
        with self.lock:
            if key in self.data:
                self.data.move_to_end(key)
                return self.data[key]
            klock = self.key_locks.setdefault(key, threading.Lock())
        with klock:
            try:
                with self.lock:
                    if key in self.data:
                        return self.data[key]
                value = compute()
                with self.lock:
                    self.data[key] = value
                    while len(self.data) > self.size:
                        self.data.popitem(last=False)
                return value
            finally:  # also when compute() raises: a key that keeps failing must not leave its lock behind
                with self.lock:
                    if self.key_locks.get(key) is klock:
                        del self.key_locks[key]

    def clear(self):
        with self.lock:
            self.data.clear()


_FITTED = _LRU(64)       # fitted text steps, per fold
_OUTPUT = _LRU(48)       # their outputs on the same texts (validation folds repeat every trial)


def clear_caches():
    _FITTED.clear()
    _OUTPUT.clear()
    for e in list(_EMBEDDERS.values()):
        with e._lock:  # another search in this process may be reading what it has just stored
            e.cache.clear()


# ----------------------------------------------------------------------------- embedders
_EMBEDDERS: dict = {}           # one shared embedder per spec in a process
_EMBEDDERS_LOCK = threading.RLock()  # re-entrant: make_embedder holds it while Embedder.__init__ registers


class Embedder:
    """Turns texts into vectors. Subclasses implement ``_embed``; vectors are cached per distinct text.

    Pickles as its spec only, so a saved model does not carry the network or the cache; the model is loaded
    again (from the local download cache) the first time a loaded predictor sees text.
    """

    def __init__(self, spec: str):
        self.spec = spec
        self.cache: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        with _EMBEDDERS_LOCK:  # copies and unpickled models resolve to this instance by spec
            _EMBEDDERS.setdefault(spec, self)

    def _embed(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def embed(self, texts, batch: int = 256) -> np.ndarray:
        texts = [t if t else " " for t in texts]
        with self._lock:
            missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
            for i in range(0, len(missing), batch):
                chunk = missing[i:i + batch]
                for t, v in zip(chunk, np.asarray(self._embed(chunk), dtype=np.float32)):
                    self.cache[t] = v
            return np.vstack([self.cache[t] for t in texts]) if texts else np.zeros((0, 1), np.float32)

    def __reduce__(self):  # unpickles to the process's shared embedder for this spec
        return (make_embedder, (self.spec,))


class FastEmbedEmbedder(Embedder):
    def __init__(self, spec):
        super().__init__(spec)
        self.model_name = spec.split(":", 1)[1]
        self._model = None

    def _embed(self, texts):
        if self._model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as e:
                raise ImportError("Text embeddings need fastembed: pip install fastembed") from e
            cache = os.environ.get("AUTOML_EMBEDDINGS_CACHE",
                                   os.path.join(os.path.expanduser("~"), ".cache", "automl_v2", "embeddings"))
            threads = int(os.environ.get("AUTOML_EMBED_THREADS", 0)) or None
            self._model = TextEmbedding(self.model_name, cache_dir=cache, threads=threads)
        return np.vstack(list(self._model.embed(texts)))


class SentenceTransformersEmbedder(Embedder):
    def __init__(self, spec):
        super().__init__(spec)
        self.model_name = spec.split(":", 1)[1]
        self._model = None

    def _embed(self, texts):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ImportError("Install sentence-transformers to use this embedder") from e
            self._model = SentenceTransformer(self.model_name)
        return self._model.encode(texts, batch_size=64, normalize_embeddings=True)


class OpenAICompatibleEmbedder(Embedder):
    """A local server with the OpenAI ``/v1/embeddings`` API: Ollama, LM Studio, llama.cpp, vLLM.

    ``ollama:<model>``, ``lmstudio:<model>`` or ``openai-compatible:<base url>|<model>``.
    """

    DEFAULT_URLS = {"ollama": "http://localhost:11434/v1", "lmstudio": "http://localhost:1234/v1"}

    def __init__(self, spec):
        super().__init__(spec)
        kind, rest = spec.split(":", 1)
        if kind == "openai-compatible":
            self.base, self.model_name = rest.split("|", 1)
        else:
            env = {"ollama": "OLLAMA_HOST", "lmstudio": "LMSTUDIO_HOST"}[kind]
            host = os.environ.get(env)
            self.base = (host.rstrip("/") + "/v1") if host else self.DEFAULT_URLS[kind]
            self.model_name = rest
        self.base = self.base.rstrip("/")

    def _embed(self, texts):
        import httpx
        r = httpx.post(f"{self.base}/embeddings", json={"model": self.model_name, "input": texts}, timeout=600)
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        return np.asarray([d["embedding"] for d in data], dtype=np.float32)


def make_embedder(spec=None) -> Embedder:
    """One shared embedder per spec in a process (the model is loaded once). Accepts a preset name
    ("fast", "balanced", "best"), "fastembed:<model>", "sentence-transformers:<model>", "ollama:<model>",
    "lmstudio:<model>", "openai-compatible:<url>|<model>", or any object with an ``embed(texts)`` method."""
    if spec is not None and not isinstance(spec, str):
        return spec
    spec = EMBEDDING_PRESETS.get(spec or DEFAULT_EMBEDDER, spec or EMBEDDING_PRESETS[DEFAULT_EMBEDDER])
    kind = spec.split(":", 1)[0]
    cls = {"fastembed": FastEmbedEmbedder, "sentence-transformers": SentenceTransformersEmbedder,
           "ollama": OpenAICompatibleEmbedder, "lmstudio": OpenAICompatibleEmbedder,
           "openai-compatible": OpenAICompatibleEmbedder}.get(kind)
    with _EMBEDDERS_LOCK:  # held while it is made: parallel trials get one instance, and never a half-made one
        if spec in _EMBEDDERS:
            return _EMBEDDERS[spec]
        if cls is None:
            raise ValueError(f"unknown embedder {spec!r}")
        try:
            return cls(spec)
        except Exception:
            _EMBEDDERS.pop(spec, None)  # __init__ registers first: a spec it refuses must not stay registered
            raise


def embedder_available(spec=None) -> tuple[bool, str]:
    """Whether the embedder's backend is installed (does not download the model)."""
    import importlib.util
    e = make_embedder(spec)
    if isinstance(e, FastEmbedEmbedder):
        return importlib.util.find_spec("fastembed") is not None, "pip install fastembed"
    if isinstance(e, SentenceTransformersEmbedder):
        return importlib.util.find_spec("sentence_transformers") is not None, "pip install sentence-transformers"
    return True, ""


# ----------------------------------------------------------------------------- the fold step
class _Fitted:
    """The fitted part of a text step (shared between trials that use the same fold)."""

    def __init__(self, method, word=None, char=None, reducer=None, embedder=None):
        self.method, self.word, self.char, self.reducer, self.embedder = method, word, char, reducer, embedder

    def transform(self, texts: pd.Series) -> np.ndarray:
        if self.method == "tfidf":
            if self.reducer is None:  # no usable vocabulary (maybe no vectorizer at all): one constant column
                return np.zeros((len(texts), 1))
            from scipy.sparse import hstack
            m = hstack([v.transform(texts) for v in (self.word, self.char) if v is not None]).tocsr()
            return self.reducer.transform(m).astype(np.float32)
        v = self.embedder.embed(list(texts))
        return (self.reducer.transform(v) if self.reducer is not None else v).astype(np.float32)


def _fit_tfidf(texts: pd.Series, n_components: int, max_features: int, random_state: int) -> _Fitted:
    from scipy.sparse import hstack
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    vecs = []
    for kw in (dict(analyzer="word", ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b"),
               dict(analyzer="char_wb", ngram_range=(3, 5))):
        v = TfidfVectorizer(min_df=2, max_features=max_features, sublinear_tf=True, strip_accents="unicode",
                            lowercase=True, dtype=np.float32, **kw)
        try:
            v.fit(texts)
            vecs.append(v)
        except ValueError:  # empty vocabulary (e.g. every text distinct and shorter than min_df allows)
            vecs.append(None)
    word, char = vecs
    if word is None and char is None:
        return _Fitted("tfidf")
    m = hstack([v.transform(texts) for v in vecs if v is not None]).tocsr()
    k = int(min(n_components, m.shape[1] - 1, m.shape[0] - 1))
    if k < 1:
        return _Fitted("tfidf", word, char)
    svd = TruncatedSVD(k, algorithm="randomized", n_iter=4, random_state=random_state).fit(m)
    return _Fitted("tfidf", word, char, svd)


def _fit_embedding(texts: pd.Series, n_components: int, embedder: Embedder, random_state: int) -> _Fitted:
    from sklearn.decomposition import PCA
    v = embedder.embed(list(texts))
    k = int(min(n_components, v.shape[1], v.shape[0] - 1)) if n_components else 0
    reducer = PCA(k, random_state=random_state).fit(v) if 0 < k < v.shape[1] else None
    return _Fitted("embedding", reducer=reducer, embedder=embedder)


class TextEncoder(BaseEstimator, TransformerMixin):
    """One text column -> ``n_components`` dense features (see the module docstring)."""

    def __init__(self, method: str = "tfidf", n_components: int = 32, embedder=None, max_features: int = 20000,
                 random_state: int = 0, name: str = "text"):
        self.method, self.n_components, self.embedder = method, n_components, embedder
        self.max_features, self.random_state, self.name = max_features, random_state, name

    def fit(self, X, y=None):
        texts = _texts(X)
        if self.method not in ("tfidf", "embedding"):
            raise ValueError(f"unknown text method {self.method!r}")
        emb = make_embedder(self.embedder) if self.method == "embedding" else None
        key = _digest(texts, self.method, self.n_components, self.max_features, self.random_state,
                      getattr(emb, "spec", None))
        if self.method == "tfidf":
            self.fitted_ = _FITTED.get_or_compute(
                key, lambda: _fit_tfidf(texts, self.n_components, self.max_features, self.random_state))
        else:
            self.fitted_ = _FITTED.get_or_compute(
                key, lambda: _fit_embedding(texts, self.n_components, emb, self.random_state))
        self.key_ = key
        self.n_out_ = self.fitted_.transform(texts.iloc[:1]).shape[1]
        return self

    def transform(self, X):
        texts = _texts(X)
        if len(texts) <= 8:  # single-row prediction: no cache bookkeeping
            return self.fitted_.transform(texts)
        out = _OUTPUT.get_or_compute(_digest(texts, self.key_), lambda: self.fitted_.transform(texts))
        return out.copy()

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{self.name}__t{i}" for i in range(self.n_out_)], dtype=object)


# ----------------------------------------------------------------------------- categories learned from labels
class TextCategorizer:
    """Adds two-level categories for a text column: ``<column>_group``, ``<column>_subgroup`` and
    ``<column>_category_confidence``.

    It is a small local classifier (TF-IDF or sentence embeddings, then logistic regression) trained on labelled
    examples, typically labelled by an LLM and reviewed by a person (AutoML Studio). Prediction never calls an
    LLM, so a model that uses it stays self-contained and deterministic. Labels never involve the prediction
    target. Pass it to ``AutoMLClassifier(feature_steps=[...])`` so the saved model applies it to raw rows.
    """

    def __init__(self, column, taxonomy: dict, method: str = "tfidf", embedder=None, prefix: str | None = None,
                 random_state: int = 0):
        """taxonomy: {subgroup_id: (group name, subgroup name)}."""
        self.column, self.taxonomy, self.method, self.embedder = column, dict(taxonomy), method, embedder
        self.prefix = prefix or str(column)
        self.random_state = random_state

    def _features(self, texts: pd.Series):
        if self.method == "embedding":
            return make_embedder(self.embedder).embed(list(texts))
        if self.vectorizer_ is None:  # no usable vocabulary: one constant column, like the text step of a fold
            return np.zeros((len(texts), 1))
        return self.vectorizer_.transform(texts)

    def fit(self, texts, subgroup_ids):
        from sklearn.linear_model import LogisticRegression
        texts = pd.Series(list(texts), dtype=object).fillna("").astype(str)
        y = np.asarray(subgroup_ids, dtype=object)
        unknown = set(y) - set(self.taxonomy)
        if unknown:
            raise ValueError(f"labels not in the taxonomy: {sorted(map(str, unknown))[:5]}")
        if self.method == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.pipeline import make_union
            vecs = [
                TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode",
                                token_pattern=r"(?u)\b\w+\b", min_df=1, max_features=50000),
                TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, strip_accents="unicode",
                                min_df=2, max_features=50000)]
            try:
                self.vectorizer_ = make_union(*vecs).fit(texts)
            except ValueError:  # an empty vocabulary (e.g. a few short texts that share no character n-gram):
                kept = []       # keep the vectorizers that have one, as the text step of a fold does
                for v in vecs:
                    try:
                        kept.append(v.fit(texts))
                    except ValueError:
                        pass
                self.vectorizer_ = make_union(*kept).fit(texts) if kept else None
        self.classes_ = np.unique(y)
        if len(self.classes_) == 1:
            self.clf_ = None
        else:
            self.clf_ = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced").fit(self._features(texts), y)
        return self

    def predict(self, texts) -> tuple[np.ndarray, np.ndarray]:
        """(subgroup ids, confidence) per text."""
        texts = pd.Series(list(texts), dtype=object).fillna("").astype(str)
        if self.clf_ is None:
            return np.full(len(texts), self.classes_[0], dtype=object), np.ones(len(texts))
        p = self.clf_.predict_proba(self._features(texts))
        return self.clf_.classes_[p.argmax(1)], p.max(1)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.column not in df.columns:
            raise ValueError(f"the text column {self.column!r} is missing")
        col = df[self.column]
        filled = col.notna() & (col.astype(str).str.strip() != "")
        ids = np.full(len(df), None, dtype=object)
        conf = np.zeros(len(df))
        if filled.any():
            ids[filled.to_numpy()], conf[filled.to_numpy()] = self.predict(col[filled].astype(str))
        out = df.copy()
        out[f"{self.prefix}_group"] = [self.taxonomy[i][0] if i is not None else None for i in ids]
        out[f"{self.prefix}_subgroup"] = [" / ".join(self.taxonomy[i]) if i is not None else None for i in ids]
        out[f"{self.prefix}_category_confidence"] = np.where(filled, conf, np.nan)
        return out

    @property
    def output_columns(self) -> list[str]:
        return [f"{self.prefix}_group", f"{self.prefix}_subgroup", f"{self.prefix}_category_confidence"]
