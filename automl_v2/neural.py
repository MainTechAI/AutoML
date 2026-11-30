"""Neural networks for tables with PyTorch, on CPU or GPU (optional: ``pip install "automl-studio[torch]"``).

Six architectures, as scikit-learn estimators so the search treats them like any other model family (they get the
"dense" preprocessing: numbers imputed and standardised, categories one-hot encoded, fitted inside each fold):

* ``mlp``: a multilayer perceptron with dropout and weight decay;
* ``resnet``: the ResNet-like baseline of Gorishniy et al. (2021): residual blocks with batch normalisation;
* ``ft_transformer``: Feature Tokenizer + Transformer (Gorishniy et al. 2021): every column becomes a token and
  self-attention learns how columns interact;
* ``lstm``, ``gru``: recurrent networks reading the columns one after another as a sequence of tokens;
* ``cnn``: a 1-D convolutional network over the same sequence of column tokens.

The column order of a table is arbitrary, so the sequence models (LSTM, GRU, CNN) assume a structure tables don't
have; they are offered for comparison and research, and the guide says so.

Inputs are clipped to +-``clip`` (5 by default) after the standardisation the preprocessing does: one extreme value
(say 600 standard deviations out) otherwise drives a network's prediction far outside the range it learned, where a
tree would simply use its last leaf. Training: AdamW, mini-batches, early stopping on 10% of the training rows (stratified for classes) with the best
epoch's weights restored, and a time cap per fit. Regression targets are standardised for training. The device is
chosen automatically: an NVIDIA GPU (CUDA), else Apple's GPU (MPS), else the CPU; GPU work is serialised, so
parallel trials share one GPU safely. Fitted models are moved to the CPU when saved, so a model trained on a GPU
loads and predicts anywhere PyTorch is installed.
"""
from __future__ import annotations

import copy
import importlib.util
import math
import threading
import time

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

ARCHITECTURES = ("mlp", "resnet", "ft_transformer", "lstm", "gru", "cnn")
_GPU_LOCK = threading.Lock()

try:  # the module imports without torch, so the registry and the guide can describe these families anyway
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised when torch is not installed
    torch = None
    nn = None


def available() -> bool:
    return importlib.util.find_spec("torch") is not None


def pick_device(device: str = "auto"):
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


if torch is not None:
    class _Tokens(nn.Module):
        """Each input column j becomes a d-dimensional token: x_j * W_j + b_j (FT-Transformer's tokenizer)."""

        def __init__(self, n_in: int, d: int):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(n_in, d))
            self.bias = nn.Parameter(torch.empty(n_in, d))
            bound = 1 / math.sqrt(d)
            nn.init.uniform_(self.weight, -bound, bound)
            nn.init.uniform_(self.bias, -bound, bound)

        def forward(self, x):  # (batch, n_in) -> (batch, n_in, d)
            return x.unsqueeze(-1) * self.weight + self.bias

    class MLPNet(nn.Module):
        def __init__(self, n_in, n_out, width=256, depth=2, dropout=0.1):
            super().__init__()
            layers, d = [], n_in
            for _ in range(depth):
                layers += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(dropout)]
                d = width
            self.body = nn.Sequential(*layers)
            self.head = nn.Linear(d, n_out)

        def forward(self, x):
            return self.head(self.body(x))

    class ResNetNet(nn.Module):
        def __init__(self, n_in, n_out, width=256, depth=2, dropout=0.1):
            super().__init__()
            self.first = nn.Linear(n_in, width)
            self.blocks = nn.ModuleList(nn.Sequential(
                nn.BatchNorm1d(width), nn.Linear(width, 2 * width), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(2 * width, width), nn.Dropout(dropout)) for _ in range(depth))
            self.head = nn.Sequential(nn.BatchNorm1d(width), nn.ReLU(), nn.Linear(width, n_out))

        def forward(self, x):
            x = self.first(x)
            for block in self.blocks:
                x = x + block(x)
            return self.head(x)

    class FTTransformerNet(nn.Module):
        def __init__(self, n_in, n_out, d_token=64, depth=2, heads=8, dropout=0.1):
            super().__init__()
            self.tokens = _Tokens(n_in, d_token)
            self.cls = nn.Parameter(torch.zeros(1, 1, d_token))
            layer = nn.TransformerEncoderLayer(d_token, heads, dim_feedforward=2 * d_token, dropout=dropout,
                                               batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, n_out))

        def forward(self, x):
            t = self.tokens(x)
            t = torch.cat([self.cls.expand(len(t), -1, -1), t], dim=1)
            return self.head(self.encoder(t)[:, 0])

    class SequenceRNNNet(nn.Module):
        def __init__(self, n_in, n_out, cell="lstm", d_token=32, width=128, depth=1, bidirectional=False, dropout=0.1):
            super().__init__()
            self.tokens = _Tokens(n_in, d_token)
            rnn = nn.LSTM if cell == "lstm" else nn.GRU
            self.rnn = rnn(d_token, width, num_layers=depth, batch_first=True, bidirectional=bidirectional,
                           dropout=dropout if depth > 1 else 0.0)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width * (2 if bidirectional else 1), n_out))

        def forward(self, x):
            out, _ = self.rnn(self.tokens(x))
            if self.rnn.bidirectional:  # the forward pass's last step and the backward pass's first
                h = self.rnn.hidden_size
                out = torch.cat([out[:, -1, :h], out[:, 0, h:]], dim=1)
            else:
                out = out[:, -1]
            return self.head(out)

    class CNNNet(nn.Module):
        def __init__(self, n_in, n_out, d_token=32, width=128, depth=2, dropout=0.1):
            super().__init__()
            self.tokens = _Tokens(n_in, d_token)
            layers, c = [], d_token
            for _ in range(depth):
                layers += [nn.Conv1d(c, width, kernel_size=3, padding=1), nn.BatchNorm1d(width), nn.ReLU(),
                           nn.Dropout(dropout)]
                c = width
            self.body = nn.Sequential(*layers)
            self.head = nn.Linear(2 * width, n_out)

        def forward(self, x):
            z = self.body(self.tokens(x).transpose(1, 2))  # (batch, channels, columns)
            return self.head(torch.cat([z.mean(dim=2), z.amax(dim=2)], dim=1))


def build_network(arch: str, n_in: int, n_out: int, p: dict):
    if torch is None:
        raise ImportError('PyTorch is needed for neural network families: pip install "automl-studio[torch]"')
    drop = p.get("dropout", 0.1)
    if arch == "mlp":
        return MLPNet(n_in, n_out, p.get("width", 256), p.get("depth", 2), drop)
    if arch == "resnet":
        return ResNetNet(n_in, n_out, p.get("width", 256), p.get("depth", 2), drop)
    if arch == "ft_transformer":
        return FTTransformerNet(n_in, n_out, p.get("d_token", 64), p.get("depth", 2), p.get("heads", 8), drop)
    if arch in ("lstm", "gru"):
        return SequenceRNNNet(n_in, n_out, arch, p.get("d_token", 32), p.get("width", 128), p.get("depth", 1),
                              bool(p.get("bidirectional", False)), drop)
    if arch == "cnn":
        return CNNNet(n_in, n_out, p.get("d_token", 32), p.get("width", 128), p.get("depth", 2), drop)
    raise ValueError(f"unknown architecture {arch!r}; one of {ARCHITECTURES}")


class _TorchTabular(BaseEstimator):
    _classification = True

    def __init__(self, arch: str = "mlp", width: int = 256, depth: int = 2, d_token: int = 64, heads: int = 8,
                 bidirectional: bool = False, dropout: float = 0.1, lr: float = 1e-3, weight_decay: float = 1e-5,
                 batch_size: int = 256, max_epochs: int = 200, patience: int = 16, max_seconds: float = 60.0,
                 clip: float | None = 5.0, device: str = "auto", random_state: int = 0, n_jobs: int = 1):
        self.arch, self.width, self.depth, self.d_token, self.heads = arch, width, depth, d_token, heads
        self.bidirectional, self.dropout, self.lr, self.weight_decay = bidirectional, dropout, lr, weight_decay
        self.batch_size, self.max_epochs, self.patience, self.max_seconds = batch_size, max_epochs, patience, max_seconds
        self.clip, self.device, self.random_state, self.n_jobs = clip, device, random_state, n_jobs

    # -------------------------------------------------------------- training
    def _params(self) -> dict:
        return dict(width=self.width, depth=self.depth, d_token=self.d_token, heads=self.heads,
                    bidirectional=self.bidirectional, dropout=self.dropout)

    def _split(self, y: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
        n = len(y)
        idx = rng.permutation(n)
        n_val = max(1, int(round(0.1 * n))) if n >= 20 else 0
        if not n_val:
            return idx, idx  # too few rows to hold some out: early stopping watches the training loss
        if self._classification:
            val = np.concatenate([np.flatnonzero(y == c)[: max(1, int(round(0.1 * (y == c).sum())))]
                                  for c in np.unique(y) if (y == c).sum() > 1])
            val = rng.permutation(val)[:n_val] if len(val) else idx[:n_val]
            train = np.setdiff1d(idx, val)
            return rng.permutation(train), val
        return idx[n_val:], idx[:n_val]

    def _train(self, X: np.ndarray, y: np.ndarray, n_out: int):
        if torch is None:
            raise ImportError('PyTorch is needed for neural network families: pip install "automl-studio[torch]"')
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        device = pick_device(self.device)
        if device.type == "cpu":
            torch.set_num_threads(max(1, int(self.n_jobs)))
        X = self._inputs(X)
        tr, va = self._split(y, rng)
        Xt = torch.from_numpy(X).to(device)
        yt = torch.from_numpy(y).to(device)
        model = build_network(self.arch, X.shape[1], n_out, self._params()).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.CrossEntropyLoss() if self._classification else nn.MSELoss()
        best, best_state, bad, start = math.inf, None, 0, time.perf_counter()
        bs = int(min(self.batch_size, max(16, len(tr))))
        self.n_epochs_ = 0
        for epoch in range(int(self.max_epochs)):
            model.train()
            order = torch.from_numpy(rng.permutation(tr)).to(device)
            for i in range(0, len(order), bs):
                b = order[i:i + bs]
                if len(b) < 2 and len(order) > 1:  # batch normalisation needs at least two rows
                    continue
                opt.zero_grad(set_to_none=True)
                out = model(Xt[b])
                loss = loss_fn(out, yt[b]) if self._classification else loss_fn(out[:, 0], yt[b])
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                vi = torch.from_numpy(va).to(device)
                out = torch.cat([model(Xt[vi[j:j + 4096]]) for j in range(0, len(vi), 4096)])
                val = (loss_fn(out, yt[vi]) if self._classification else loss_fn(out[:, 0], yt[vi])).item()
            self.n_epochs_ = epoch + 1
            if val < best - 1e-6:
                best, bad = val, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if bad >= self.patience or time.perf_counter() - start > self.max_seconds or not math.isfinite(val):
                break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        self.model_, self.device_ = model, device
        self.n_features_in_ = X.shape[1]
        return self

    def _fit(self, X, y, n_out):
        device = pick_device(self.device) if torch is not None else None
        if device is not None and device.type != "cpu":
            with _GPU_LOCK:  # one fit at a time on the GPU: parallel trials share its memory
                return self._train(X, y, n_out)
        return self._train(X, y, n_out)

    def _inputs(self, X) -> np.ndarray:
        X = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(X, -self.clip, self.clip) if getattr(self, "clip", None) else X

    def _raw(self, X) -> np.ndarray:
        X = self._inputs(X)
        device = getattr(self, "device_", torch.device("cpu"))
        lock = _GPU_LOCK if device.type != "cpu" else None
        if lock:
            lock.acquire()
        try:
            with torch.no_grad():
                xt = torch.from_numpy(X)
                outs = [self.model_(xt[i:i + 4096].to(device)).float().cpu() for i in range(0, len(xt), 4096)]
            return torch.cat(outs).numpy() if outs else np.zeros((0, 1), dtype=np.float32)
        finally:
            if lock:
                lock.release()

    def __getstate__(self):
        """Saved models live on the CPU, so a model trained on a GPU loads anywhere."""
        state = self.__dict__.copy()
        if state.get("model_") is not None and torch is not None:
            state["model_"] = copy.deepcopy(state["model_"]).to("cpu")
            state["device_"] = torch.device("cpu")
        return state


class TorchClassifier(ClassifierMixin, _TorchTabular):
    _classification = True

    def fit(self, X, y):
        self.classes_, yi = np.unique(np.asarray(y), return_inverse=True)
        return self._fit(X, yi.astype(np.int64), len(self.classes_))

    def predict_proba(self, X):
        logits = torch.from_numpy(self._raw(X))
        return torch.softmax(logits, dim=1).numpy().astype(np.float64)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


class TorchRegressor(RegressorMixin, _TorchTabular):
    _classification = False

    def fit(self, X, y):
        y = np.asarray(y, dtype=np.float64)
        self.y_mean_, self.y_std_ = float(y.mean()), float(y.std() or 1.0)
        return self._fit(X, ((y - self.y_mean_) / self.y_std_).astype(np.float32), 1)

    def predict(self, X):
        return self._raw(X)[:, 0].astype(np.float64) * self.y_std_ + self.y_mean_
