import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import type { Settings, Taxonomy, TextLabel, TrainedCategories } from "../types";
import { BarList } from "./charts";
import { Button, ErrorNote } from "./ui";

const LOCAL = new Set(["ollama", "lmstudio"]);
const BATCH = 40;

type Step = "setup" | "taxonomy" | "review";

/** AI categories for one text column: propose a two-level scheme, label a sample, let a person review both,
 * then train a small local classifier that categorises every row (and future rows) without an LLM. */
export default function TextCategories({ datasetId, column, settings, onUse, onClose }: {
  datasetId: string; column: string; settings: Settings | null;
  onUse: (modelId: string) => void; onClose: () => void;
}) {
  const [step, setStep] = useState<Step>("setup");
  const [tax, setTax] = useState<Taxonomy | null>(null);
  const [labels, setLabels] = useState<TextLabel[]>([]);
  const [trained, setTrained] = useState<TrainedCategories | null>(null);
  const [nLabels, setNLabels] = useState(300);
  const [instructions, setInstructions] = useState("");
  const [consent, setConsent] = useState(false);
  const [method, setMethod] = useState<"tfidf" | "embedding">("tfidf");
  const [busy, setBusy] = useState<string | null>(null);
  const [progress, setProgress] = useState<[number, number] | null>(null);
  const [filter, setFilter] = useState<"all" | "disagree" | "person">("all");
  const [error, setError] = useState<string | null>(null);
  const cancel = useRef(false);
  useEffect(() => () => { cancel.current = true; }, []);  // leaving stops the labelling: no more texts are sent

  const provider = settings?.provider ?? "";
  const providerTitle = settings?.providers.find((p) => p.name === provider)?.title ?? provider;
  // On this computer only if the studio says so (Ollama or LM Studio at a localhost address); the name alone is
  // not enough, and the "sample rows" setting is not a yes to sending hundreds of texts.
  const local = settings?.local_providers ? settings.local_providers.includes(provider) : LOCAL.has(provider);
  const remote = !local;
  const allowed = !remote || consent;

  const subgroups = useMemo(() => (tax?.groups ?? []).flatMap((g) => g.subgroups.map((s) => ({ id: s.id, label: `${g.name} / ${s.name}` }))), [tax]);
  const labelOf = useMemo(() => Object.fromEntries(subgroups.map((s) => [s.id, s.label])), [subgroups]);
  const predicted = useMemo(() => Object.fromEntries((trained?.review ?? []).map((r) => [r.text, r])), [trained]);

  async function propose() {
    setBusy("propose");
    setError(null);
    try {
      const r = await api.post<{ taxonomy: Taxonomy }>("/api/text-categories/propose",
        { dataset_id: datasetId, column, instructions, allow_remote: consent });
      setTax(r.taxonomy);
      setStep("taxonomy");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  }

  async function labelSample() {
    if (!tax) return;
    setBusy("label");
    setError(null);
    cancel.current = false;
    try {
      const { texts } = await api.post<{ texts: string[] }>("/api/text-categories/sample",
        { dataset_id: datasetId, column, n: nLabels });
      const done = new Map(labels.map((l) => [l.text, l]));
      const todo = texts.filter((t) => !done.has(t));
      const out: TextLabel[] = [...labels];
      for (let i = 0; i < todo.length && !cancel.current; i += BATCH) {
        setProgress([i, todo.length]);
        const r = await api.post<{ labels: TextLabel[] }>("/api/text-categories/label",
          { taxonomy: tax, texts: todo.slice(i, i + BATCH), allow_remote: consent });
        out.push(...r.labels);
        setLabels([...out]);
      }
      setStep("review");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
      setProgress(null);
    }
  }

  async function train() {
    if (!tax) return;
    setBusy("train");
    setError(null);
    try {
      const r = await api.post<TrainedCategories>("/api/text-categories/train",
        { dataset_id: datasetId, column, taxonomy: tax, labels, method, embedder: method === "embedding" ? "balanced" : null });
      setTrained(r);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  }

  // ---- taxonomy edits (ids stay stable, so labels survive renames)
  const editGroup = (gi: number, name: string) => setTax((t) => t && { ...t, groups: t.groups.map((g, i) => (i === gi ? { ...g, name } : g)) });
  const editSub = (gi: number, si: number, name: string) => setTax((t) => t && {
    ...t, groups: t.groups.map((g, i) => (i !== gi ? g : { ...g, subgroups: g.subgroups.map((s, j) => (j === si ? { ...s, name } : s)) })),
  });
  const removeSub = (gi: number, si: number) => {
    const id = tax!.groups[gi].subgroups[si].id;
    setTax((t) => t && { ...t, groups: t.groups.map((g, i) => (i !== gi ? g : { ...g, subgroups: g.subgroups.filter((_, j) => j !== si) })).filter((g) => g.subgroups.length) });
    setLabels((ls) => ls.map((l) => (l.subgroup_id === id ? { ...l, subgroup_id: "other.other" } : l)));
    setTrained(null);
  };
  const addSub = (gi: number) => setTax((t) => t && {
    ...t, groups: t.groups.map((g, i) => (i !== gi ? g : { ...g, subgroups: [...g.subgroups, { id: `${g.id}.n${Date.now() % 100000}`, name: "New subgroup", description: "" }] })),
  });
  const addGroup = () => setTax((t) => {
    if (!t) return t;
    const id = `n${Date.now() % 100000}`;
    const other = t.groups.filter((g) => g.id === "other");
    return { ...t, groups: [...t.groups.filter((g) => g.id !== "other"), { id, name: "New group", description: "", subgroups: [{ id: `${id}.s1`, name: "New subgroup", description: "" }] }, ...other] };
  });
  const relabel = (text: string, subgroup_id: string) => {
    setLabels((ls) => ls.map((l) => (l.text === text ? { ...l, subgroup_id, source: "person" } : l)));
  };

  const shown = labels.filter((l) => filter === "all" || (filter === "person" ? l.source === "person"
    : predicted[l.text] && predicted[l.text].predicted !== l.subgroup_id));
  const disagreements = labels.filter((l) => predicted[l.text] && predicted[l.text].predicted !== l.subgroup_id).length;
  const people = labels.filter((l) => l.source === "person").length;

  return (
    <section className="panel stack" aria-label={`AI categories for ${column}`}>
      <div className="spread">
        <div>
          <h2>Categories for “{column}”</h2>
          <p className="muted small">An AI proposes groups and subgroups and labels a sample of texts. You review and correct both. Then a small model trained on your reviewed labels sorts every row, here and when you predict later, without calling an AI. The outcome you predict is never shown to the AI.</p>
        </div>
        <Button onClick={onClose}>Close</Button>
      </div>

      {step === "setup" && (
        <div className="stack">
          <p className="small">Uses <strong>{providerTitle || "no AI model"}</strong>{local ? ", which runs on this computer: your texts stay here."
            : LOCAL.has(provider) ? ", set up in Settings at an address on another computer: your texts are sent there." : "."}</p>
          {remote && (
            <label className="toggle">
              <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
              <span>Send about {150 + nLabels} sample texts from “{column}” to {providerTitle}
                <span className="small muted" style={{ display: "block" }}>Or use Ollama or LM Studio on this computer (Settings) to keep the texts here.</span></span>
            </label>
          )}
          <div className="grid2">
            <label className="field">Texts to label
              <select className="input" value={nLabels} onChange={(e) => setNLabels(+e.target.value)}>
                {[100, 300, 600, 1000, 2000].map((n) => <option key={n} value={n}>{n}</option>)}
              </select>
            </label>
            <label className="field">Anything the categories should capture (optional)
              <input className="input" value={instructions} placeholder="e.g. separate billing problems from delivery problems"
                onChange={(e) => setInstructions(e.target.value)} />
            </label>
          </div>
          <div className="row"><Button kind="primary" onClick={propose} busy={busy === "propose"} disabled={!allowed || !provider}>Propose categories</Button></div>
        </div>
      )}

      {tax && step !== "setup" && (
        <div className="stack">
          <h3>Groups and subgroups</h3>
          {tax.notes && !/^(none|n\/a|-)?$/i.test(tax.notes.trim()) && <p className="small muted">{tax.notes}</p>}
          <ul className="taxonomy">
            {tax.groups.map((g, gi) => (
              <li key={g.id} className="stack" style={{ gap: 6 }}>
                <input className="input group" aria-label="Group name" value={g.name} disabled={g.id === "other"} onChange={(e) => editGroup(gi, e.target.value)} />
                <div className="chips">
                  {g.subgroups.map((s, si) => (
                    <span key={s.id} className="chip editable" title={s.description}>
                      <input aria-label={`Subgroup of ${g.name}`} value={s.name} disabled={s.id === "other.other"} onChange={(e) => editSub(gi, si, e.target.value)} size={Math.max(6, s.name.length)} />
                      {s.id !== "other.other" && <button aria-label={`Remove ${s.name}`} onClick={() => removeSub(gi, si)}>×</button>}
                    </span>
                  ))}
                  {g.id !== "other" && <button className="chip" onClick={() => addSub(gi)}>+ subgroup</button>}
                </div>
              </li>
            ))}
          </ul>
          <div className="row">
            <Button onClick={addGroup}>+ group</Button>
            <Button kind={step === "taxonomy" ? "primary" : undefined} onClick={labelSample} busy={busy === "label"} disabled={!allowed}>
              {labels.length ? `Label ${nLabels} more texts` : `Label ${nLabels} sample texts`}</Button>
            {busy === "label" && <Button onClick={() => { cancel.current = true; }}>Stop</Button>}
            {progress && <span className="small muted">{progress[0]} of {progress[1]} labelled…</span>}
          </div>
        </div>
      )}

      {step === "review" && labels.length > 0 && (
        <div className="stack">
          <div className="spread">
            <h3>Review the labels</h3>
            <div className="chips" role="group" aria-label="Show">
              <button className="chip" aria-pressed={filter === "all"} onClick={() => setFilter("all")}>All {labels.length}</button>
              <button className="chip" aria-pressed={filter === "disagree"} disabled={!trained} onClick={() => setFilter("disagree")}>Model disagrees {trained ? disagreements : ""}</button>
              <button className="chip" aria-pressed={filter === "person"} onClick={() => setFilter("person")}>Corrected by you {people}</button>
            </div>
          </div>
          <div className="tablewrap" tabIndex={0} style={{ maxHeight: 420 }}>
            <table className="data review">
              <thead><tr><th>Text</th><th>Category</th><th>By</th>{trained && <th>Trained model says</th>}</tr></thead>
              <tbody>
                {shown.slice(0, 400).map((l) => {
                  const p = predicted[l.text];
                  return (
                    <tr key={l.text}>
                      <td className="wrap">{l.text}</td>
                      <td>
                        <select className="input" aria-label="Category" value={l.subgroup_id} onChange={(e) => relabel(l.text, e.target.value)}>
                          {subgroups.map((s) => <option key={s.id} value={s.id}>{s.label}</option>)}
                        </select>
                      </td>
                      <td><span className="badge">{l.source === "person" ? "You" : "AI"}</span></td>
                      {trained && <td className="small">{p ? `${labelOf[p.predicted] ?? p.predicted} (${Math.round(100 * p.confidence)}%)` : ""}</td>}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div className="row">
            <label className="field" style={{ maxWidth: 360 }}>The model that sorts every row reads
              <select className="input" value={method} onChange={(e) => setMethod(e.target.value as "tfidf" | "embedding")}>
                <option value="tfidf">Words and spelling (fast, no download)</option>
                <option value="embedding">Meaning, with a local language model</option>
              </select>
            </label>
            <Button kind="primary" onClick={train} busy={busy === "train"}>{trained ? "Train again with my corrections" : "Train on these labels"}</Button>
          </div>
        </div>
      )}

      {trained && (
        <div className="stack">
          <p>
            Trained on {trained.n_labels} labels ({trained.n_person} from you). On texts it did not train on, it agrees with them{" "}
            <strong>{Math.round(100 * trained.agreement.group)}%</strong> of the time on the group and{" "}
            <strong>{Math.round(100 * trained.agreement.subgroup)}%</strong> on the subgroup.
            {trained.agreement.group < 0.7 && " That is low: merge similar subgroups or correct more labels."}
          </p>
          <BarList label="Rows per group, whole table" format={(v) => v.toLocaleString()}
            items={trained.groups.slice(0, 12).map((g) => ({ name: g.name, value: g.rows }))} />
          <details>
            <summary className="small">Least certain rows in the whole table ({trained.preview.length})</summary>
            <ul className="small">
              {trained.preview.slice(0, 25).map((p, i) => <li key={i}>{labelOf[p.predicted] ?? p.predicted} ({Math.round(100 * p.confidence)}%): {p.text}</li>)}
            </ul>
          </details>
          <div className="row">
            <Button kind="primary" onClick={() => onUse(trained.id)}>Use these categories</Button>
            <span className="small muted">Adds {trained.output_columns.slice(0, 2).map((c) => `“${c}”`).join(" and ")} for the models; the text itself is still used too.</span>
          </div>
        </div>
      )}
      <ErrorNote message={error} />
    </section>
  );
}
