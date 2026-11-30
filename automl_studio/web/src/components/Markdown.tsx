import { Fragment, type ReactNode } from "react";

// A small Markdown renderer for the wiki articles in docs/wiki (built by docs/wiki/build.py): headings, paragraphs,
// nested "-" lists, pipe tables, **bold**, *italic*, `code`, [links](url) and <a id="..."></a> anchors. It builds
// React elements (no innerHTML), so article text can never inject markup. In-page links scroll instead of changing
// the address, which the app uses for its own navigation.

export function slug(text: string): string {
  return text.toLowerCase().replace(/[`*_[\]()]/g, "").replace(/[^\p{L}\p{N}\s-]/gu, "").trim().replace(/\s+/g, "-");
}

const INLINE = /(\*\*[^*]+?\*\*|`[^`]+`|\[[^\]]+\]\([^)\s]+\)|<a id="[^"]+"><\/a>|\*[^*\s][^*]*?\*)/g;

function jump(e: React.MouseEvent, id: string) {
  e.preventDefault();
  const el = document.getElementById(id);
  if (!el) return;
  // scroll only the article's own scrolling container (scrollIntoView would also move the page around it)
  let box = el.parentElement;
  while (box && !(box.scrollHeight > box.clientHeight && /(auto|scroll)/.test(getComputedStyle(box).overflowY))) box = box.parentElement;
  if (box) box.scrollTo({ top: el.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop - 16, behavior: "smooth" });
  else window.scrollTo({ top: el.getBoundingClientRect().top + window.scrollY - 16, behavior: "smooth" });
}

function inline(text: string, key = "i"): ReactNode[] {
  const out: ReactNode[] = [];
  let last = 0;
  for (const m of text.matchAll(INLINE)) {
    const t = m[0];
    if (m.index! > last) out.push(text.slice(last, m.index));
    const k = `${key}-${m.index}`;
    if (t.startsWith("**")) out.push(<strong key={k}>{inline(t.slice(2, -2), k)}</strong>);
    else if (t.startsWith("`")) out.push(<code key={k}>{t.slice(1, -1)}</code>);
    else if (t.startsWith("<a id=")) out.push(<span key={k} id={t.slice(7, t.indexOf('"', 7))} />);
    else if (t.startsWith("[")) {
      const label = t.slice(1, t.indexOf("]("));
      const href = t.slice(t.indexOf("](") + 2, -1);
      out.push(href.startsWith("#")
        ? <a key={k} href={href} onClick={(e) => jump(e, href.slice(1))}>{inline(label, k)}</a>
        : /^https?:\/\//.test(href) ? <a key={k} href={href} target="_blank" rel="noreferrer">{inline(label, k)}</a>
          : <Fragment key={k}>{inline(label, k)}</Fragment>);
    } else out.push(<em key={k}>{inline(t.slice(1, -1), k)}</em>);
    last = m.index! + t.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

interface Item { text: string; children: Item[] }

function listTree(lines: string[]): Item[] {
  const root: Item = { text: "", children: [] };
  const stack: { depth: number; item: Item }[] = [{ depth: -1, item: root }];
  for (const line of lines) {
    const m = /^(\s*)- (.*)$/.exec(line);
    if (!m) {  // a continuation line of the previous item
      const top = stack[stack.length - 1].item;
      top.text += " " + line.trim();
      continue;
    }
    const depth = Math.floor(m[1].length / 2);
    while (stack[stack.length - 1].depth >= depth) stack.pop();
    const item = { text: m[2], children: [] };
    stack[stack.length - 1].item.children.push(item);
    stack.push({ depth, item });
  }
  return root.children;
}

function List({ items, k }: { items: Item[]; k: string }) {
  return (
    <ul>
      {items.map((it, i) => (
        <li key={i}>{inline(it.text, `${k}-${i}`)}{it.children.length > 0 && <List items={it.children} k={`${k}-${i}`} />}</li>
      ))}
    </ul>
  );
}

function Table({ lines, k }: { lines: string[]; k: string }) {
  const cells = (l: string) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
  const [head, , ...rows] = lines;
  return (
    <div className="tablewrap"><table className="data wiki-table">
      <thead><tr>{cells(head).map((c, i) => <th key={i} scope="col">{inline(c, `${k}-h${i}`)}</th>)}</tr></thead>
      <tbody>{rows.map((r, i) => <tr key={i}>{cells(r).map((c, j) => <td key={j}>{inline(c, `${k}-${i}-${j}`)}</td>)}</tr>)}</tbody>
    </table></div>
  );
}

export default function Markdown({ source }: { source: string }) {
  const lines = source.replace(/\r\n/g, "\n").replace(/<!--[\s\S]*?-->/g, "").split("\n");
  const blocks: ReactNode[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const k = `b${i}`;
    if (!line.trim()) { i++; continue; }
    const h = /^(#{1,4}) (.*)$/.exec(line);
    if (h) {
      const level = h[1].length;
      const Tag = (["h1", "h2", "h3", "h4"] as const)[level - 1];
      blocks.push(<Tag key={k} id={slug(h[2])}>{inline(h[2], k)}</Tag>);
      i++;
      continue;
    }
    if (line.trimStart().startsWith("|")) {
      const rows: string[] = [];
      while (i < lines.length && lines[i].trimStart().startsWith("|")) rows.push(lines[i++]);
      blocks.push(<Table key={k} lines={rows} k={k} />);
      continue;
    }
    if (/^\s*- /.test(line)) {
      const rows: string[] = [];
      while (i < lines.length && lines[i].trim() && (/^\s*- /.test(lines[i]) || /^\s+\S/.test(lines[i]))) rows.push(lines[i++]);
      blocks.push(<List key={k} items={listTree(rows)} k={k} />);
      continue;
    }
    const para: string[] = [];
    while (i < lines.length && lines[i].trim() && !/^(#{1,4} |\s*- |\s*\|)/.test(lines[i])) para.push(lines[i++].trim());
    blocks.push(<p key={k}>{inline(para.join(" "), k)}</p>);
  }
  return <div className="wiki">{blocks}</div>;
}
