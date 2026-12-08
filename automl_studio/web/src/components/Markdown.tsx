import { Fragment, useEffect, useRef, useState, type ReactNode } from "react";
import { Command, isCommand } from "./ui";

// A small Markdown renderer for the wiki articles in docs/wiki (built by docs/wiki/build.py): headings, paragraphs,
// nested "-" lists, pipe tables, **bold**, *italic*, `code`, [links](url) and <a id="..."></a> anchors. It builds
// React elements (no innerHTML), so article text can never inject markup.
//
// In-page links (a citation to its reference, a link to a heading) never change the address, which the app uses for
// its own navigation. A jump scrolls the target into view (to the top, or centred when the page cannot scroll that
// far, as at the end of the reference list) and marks it until the next jump or a click elsewhere; the marked entry
// has a "Back to the text" button, and the browser's Back button does the same (each jump adds a history entry with
// the same address). Every id is prefixed with "wiki-", so a heading can never take the id of a part of the app, and
// headings with the same text get "-1", "-2"... as on GitHub.

export function slug(text: string): string {
  return text.toLowerCase().replace(/[`*_[\]()]/g, "").replace(/[^\p{L}\p{N}\s-]/gu, "").trim().replace(/\s+/g, "-");
}

const PREFIX = "wiki-";
const INLINE = /(\*\*[^*]+?\*\*|`[^`]+`|\[[^\]]+\]\([^)\s]+\)|<a id="[^"]+"><\/a>|\*[^*\s][^*]*?\*)/g;
const ANCHOR = /^<a id="([^"]+)"><\/a>/;

/** The marked target of the last jump (an id) and the link it came from, if any. */
interface Mark { target: string; from: string | null }
/** What the rendering functions need to make in-page links and marks. */
interface Ctx { mark: Mark | null; go: (e: React.MouseEvent, href: string, from: string) => void; back: () => void }

const reduced = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;

/** Scroll ``el`` to the top of the visible part of its scrolling container (below a sticky bar), or centre it when
 *  the container cannot scroll that far. Only that container moves (scrollIntoView would move the page around it). */
function reveal(el: HTMLElement) {
  let box = el.parentElement;
  while (box && !(box.scrollHeight > box.clientHeight && /(auto|scroll)/.test(getComputedStyle(box).overflowY))) box = box.parentElement;
  const rail = document.querySelector<HTMLElement>(".rail");  // on a phone a sticky bar across the top of the page
  const r = rail?.getBoundingClientRect();
  const bar = !box && r && getComputedStyle(rail!).position === "sticky" && r.width > window.innerWidth / 2 && r.top < 40 ? r.bottom : 0;
  const viewTop = box ? box.getBoundingClientRect().top : 0;
  const viewH = box ? box.clientHeight : window.innerHeight;
  const scrolled = box ? box.scrollTop : window.scrollY;
  const max = (box ? box.scrollHeight : document.documentElement.scrollHeight) - viewH;
  const at = el.getBoundingClientRect().top - viewTop + scrolled;
  let top = at - bar - 16;
  if (top > max) top = at - (viewH + bar - el.offsetHeight) / 2;  // it cannot be at the top: centre it instead
  top = Math.max(0, Math.min(max, top));
  const behavior: ScrollBehavior = reduced() ? "auto" : "smooth";
  if (box) box.scrollTo({ top, behavior });
  else window.scrollTo({ top, behavior });
}

function BackButton({ ctx }: { ctx: Ctx }) {
  return <button type="button" className="btn quiet wiki-back" onClick={ctx.back}><span aria-hidden="true">↩ </span>Back to the text</button>;
}

/** ``link``: inside a link's label, where a command stays plain code (a button may not sit inside a link). */
function inline(text: string, ctx: Ctx, key = "i", link = false): ReactNode[] {
  const out: ReactNode[] = [];
  let last = 0;
  for (const m of text.matchAll(INLINE)) {
    const t = m[0];
    if (m.index! > last) out.push(text.slice(last, m.index));
    const k = `${key}-${m.index}`;
    if (t.startsWith("**")) out.push(<strong key={k}>{inline(t.slice(2, -2), ctx, k, link)}</strong>);
    else if (t.startsWith("`")) out.push(!link && isCommand(t.slice(1, -1)) ? <Command key={k} text={t.slice(1, -1)} /> : <code key={k}>{t.slice(1, -1)}</code>);
    else if (t.startsWith("<a id=")) {
      const id = PREFIX + t.slice(7, t.indexOf('"', 7));
      out.push(<span key={k} id={id} tabIndex={-1} className={ctx.mark?.target === id ? "wiki-target" : undefined} />);
    } else if (t.startsWith("[")) {
      const label = t.slice(1, t.indexOf("]("));
      const href = t.slice(t.indexOf("](") + 2, -1);
      const from = `${PREFIX}from-${k}`;  // where a jump starts, so "Back to the text" can return to it
      out.push(href.startsWith("#")
        ? <a key={k} id={from} href={href} className={ctx.mark?.target === from ? "wiki-target" : undefined}
            onClick={(e) => ctx.go(e, href, from)}>{inline(label, ctx, k, true)}</a>
        : /^https?:\/\//.test(href) ? <a key={k} href={href} target="_blank" rel="noreferrer">{inline(label, ctx, k, true)}</a>
          : <Fragment key={k}>{inline(label, ctx, k)}</Fragment>);
    } else out.push(<em key={k}>{inline(t.slice(1, -1), ctx, k, link)}</em>);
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

function List({ items, k, ctx }: { items: Item[]; k: string; ctx: Ctx }) {
  return (
    <ul>
      {items.map((it, i) => {
        // an item that starts with an anchor (a reference) is itself the target: the whole entry gets marked
        const a = ANCHOR.exec(it.text);
        const id = a ? PREFIX + a[1] : undefined;
        const marked = id !== undefined && ctx.mark?.target === id;
        return (
          <li key={i} id={id} tabIndex={id ? -1 : undefined} className={marked ? "wiki-target" : undefined}>
            {inline(a ? it.text.slice(a[0].length) : it.text, ctx, `${k}-${i}`)}
            {marked && ctx.mark?.from && <> <BackButton ctx={ctx} /></>}
            {it.children.length > 0 && <List items={it.children} k={`${k}-${i}`} ctx={ctx} />}
          </li>
        );
      })}
    </ul>
  );
}

function Table({ lines, k, ctx }: { lines: string[]; k: string; ctx: Ctx }) {
  const cells = (l: string) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
  const [head, , ...rows] = lines;
  return (
    <div className="tablewrap whole"><table className="data wiki-table">
      <thead><tr>{cells(head).map((c, i) => <th key={i} scope="col">{inline(c, ctx, `${k}-h${i}`)}</th>)}</tr></thead>
      <tbody>{rows.map((r, i) => <tr key={i}>{cells(r).map((c, j) => <td key={j}>{inline(c, ctx, `${k}-${i}-${j}`)}</td>)}</tr>)}</tbody>
    </table></div>
  );
}

/** The history entry of a jump: its number in this article, where it went and where it came from. */
interface Jump { i: number; to: string; from: string }
const jumpOf = (state: unknown): Jump | null => (state as { wikiJump?: Jump } | null)?.wikiJump ?? null;

export default function Markdown({ source }: { source: string }) {
  const [mark, setMark] = useState<Mark | null>(null);
  const root = useRef<HTMLDivElement>(null);
  const current = useRef<Jump | null>(null);  // the jump whose history entry is the current one
  const count = useRef(0);

  /** Mark ``target`` and bring it into view; focus moves there too (for a keyboard or a screen reader). */
  const show = (target: string, from: string | null) => {
    setMark({ target, from });
    requestAnimationFrame(() => {  // after the mark is drawn: the back button may change the entry's height
      const el = document.getElementById(target);
      if (!el) return;
      reveal(el);
      el.focus({ preventScroll: true });
    });
  };

  const go = (e: React.MouseEvent, href: string, from: string) => {
    e.preventDefault();
    const target = PREFIX + decodeURIComponent(href.slice(1));
    if (!document.getElementById(target)) return;
    const jump = { i: ++count.current, to: target, from };
    try {
      history.pushState({ ...(history.state ?? {}), wikiJump: jump }, "");  // the same address: Back returns here
      current.current = jump;
    } catch {
      current.current = null;  // no history (a sandboxed frame): the button still works
    }
    show(target, from);
  };

  const back = () => {
    const j = current.current;
    if (j && jumpOf(history.state)?.i === j.i) history.back();  // the popstate handler returns to the text
    else if (mark?.from) show(mark.from, null);
  };

  useEffect(() => {
    const onPop = (e: PopStateEvent) => {
      const j = current.current, s = jumpOf(e.state);
      if (j && (!s || s.i < j.i)) {  // Back: return to the link the last jump started from
        current.current = s;
        if (document.getElementById(j.from)) show(j.from, null);
      } else if (s && document.getElementById(s.to)) {  // Forward: the jump again
        current.current = s;
        show(s.to, s.from);
      }
    };
    const onDown = (e: PointerEvent) => {  // a click elsewhere ends the mark
      const t = e.target as Element | null;
      if (t?.closest(".wiki-target") || t?.closest(".wiki a[href^='#']")) return;
      setMark(null);
    };
    window.addEventListener("popstate", onPop);
    document.addEventListener("pointerdown", onDown);
    return () => { window.removeEventListener("popstate", onPop); document.removeEventListener("pointerdown", onDown); };
  }, []);  // eslint-disable-line react-hooks/exhaustive-deps

  const ctx: Ctx = { mark, go, back };
  const lines = source.replace(/\r\n/g, "\n").replace(/<!--[\s\S]*?-->/g, "").split("\n");
  const blocks: ReactNode[] = [];
  const seen = new Map<string, number>();  // heading ids so far: a repeated heading gets "-1", "-2"...
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const k = `b${i}`;
    if (!line.trim()) { i++; continue; }
    const h = /^(#{1,4}) (.*)$/.exec(line);
    if (h) {
      const level = h[1].length;
      const Tag = (["h1", "h2", "h3", "h4"] as const)[level - 1];
      const base = slug(h[2]);
      const n = seen.get(base) ?? 0;
      seen.set(base, n + 1);
      const id = PREFIX + (n ? `${base}-${n}` : base);
      const marked = mark?.target === id;
      blocks.push(
        <Tag key={k} id={id} tabIndex={-1} className={marked ? "wiki-target" : undefined}>
          {inline(h[2], ctx, k)}{marked && mark?.from && <> <BackButton ctx={ctx} /></>}
        </Tag>);
      i++;
      continue;
    }
    if (line.trimStart().startsWith("|")) {
      const rows: string[] = [];
      while (i < lines.length && lines[i].trimStart().startsWith("|")) rows.push(lines[i++]);
      blocks.push(<Table key={k} lines={rows} k={k} ctx={ctx} />);
      continue;
    }
    if (/^\s*- /.test(line)) {
      const rows: string[] = [];
      while (i < lines.length && lines[i].trim() && (/^\s*- /.test(lines[i]) || /^\s+\S/.test(lines[i]))) rows.push(lines[i++]);
      blocks.push(<List key={k} items={listTree(rows)} k={k} ctx={ctx} />);
      continue;
    }
    const para: string[] = [];
    while (i < lines.length && lines[i].trim() && !/^(#{1,4} |\s*- |\s*\|)/.test(lines[i])) para.push(lines[i++].trim());
    blocks.push(<p key={k}>{inline(para.join(" "), ctx, k)}</p>);
  }
  return <div className="wiki" ref={root}>{blocks}</div>;
}
