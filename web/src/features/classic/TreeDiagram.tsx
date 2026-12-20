import { type KeyboardEvent, useEffect, useLayoutEffect, useRef } from "react";
import { figure, percent, type TreeNode } from "./api";
import { formatCount } from "../../components/format";

/** Short names for the five columns, to fit inside a drawn box. */
export const SHORT_FEATURES = ["tokens since word start", "previous token's length", "previous starts a word", "previous ends in a letter", "previous ends in punctuation"];
/** Columns that are only ever 0 or 1: a cut between them asks "is it 0?". */
const YES_NO = new Set([2, 3, 4]);

/** The condition a split box tests, without the column: "≤ 2.5?" or "= 0 (no)?". */
export function condition(node: TreeNode): string {
  return YES_NO.has(node.feature!) && node.threshold === 0.5 ? "= 0 (no)?" : `≤ ${figure(node.threshold!)}?`;
}

/** The question a split box asks, in words: "previous piece's length ≤ 2.5?". */
export function question(node: TreeNode): string {
  return `${SHORT_FEATURES[node.feature!]} ${condition(node)}`;
}

const BOX_W = 178;
const BOX_H = 66;
const GAP_X = 12;
const ROW_H = 84;

/** Each box's centre: leaves side by side in left-to-right order, a parent above the middle of its leaves. */
function layout(nodes: TreeNode[]) {
  const x = new Map<number, number>();
  let next = 0;
  const place = (index: number): number => {
    const node = nodes[index]!;
    if (node.feature === null) {
      const at = next * (BOX_W + GAP_X) + BOX_W / 2;
      next++;
      x.set(index, at);
      return at;
    }
    const middle = (place(node.left!) + place(node.right!)) / 2;
    x.set(index, middle);
    return middle;
  };
  if (nodes.length) place(0);
  return { x, width: Math.max(1, next) * (BOX_W + GAP_X) - GAP_X };
}

/**
 * A fitted tree drawn as boxes joined by lines, root at the top. A split box shows its
 * question; every box shows how many training rows reached it and, for a classification
 * tree, the share of them whose next piece started a word (the bar along its foot).
 * A regression tree (one round of boosting) shows each leaf's number instead.
 * `path` is outlined: the boxes one held-back row passes through.
 */
export function TreeDrawing({ nodes, path, selected, kind, label }: {
  nodes: TreeNode[]; path: number[]; selected?: number | undefined; kind: "share" | "value"; label: string;
}) {
  const { x, width } = layout(nodes);
  const depth = Math.max(0, ...nodes.map(n => n.depth));
  const height = (depth + 1) * ROW_H - (ROW_H - BOX_H) + 4;
  const on = new Set(path);
  // A tree wider than its box (most trees at phone width) opens scrolled so the root
  // question sits in the middle, rather than showing only the leftmost leaves.
  const scroller = useRef<HTMLDivElement>(null);
  const rootX = x.get(0) ?? 0;
  useLayoutEffect(() => {
    const box = scroller.current;
    if (box && box.scrollWidth > box.clientWidth) box.scrollLeft = Math.max(0, rootX - box.clientWidth / 2);
  }, [rootX, width]);
  return <div ref={scroller} className="classic-tree__scroll" tabIndex={0} role="group" aria-label={`${label}: drawing, scrolls sideways when wide`}>
    <svg className="classic-tree__svg" width={width + 4} height={height} viewBox={`-2 -2 ${width + 4} ${height}`} aria-hidden="true">
      {nodes.map(node => node.feature !== null && [node.left!, node.right!].map((child, side) => {
        const x1 = x.get(node.index)!, y1 = node.depth * ROW_H + BOX_H;
        const x2 = x.get(child)!, y2 = (node.depth + 1) * ROW_H;
        const lit = on.has(node.index) && on.has(child);
        return <g key={`${node.index}-${child}`}>
          <line x1={x1} y1={y1} x2={x2} y2={y2} className={lit ? "classic-tree__edge classic-tree__edge--path" : "classic-tree__edge"} />
          <text x={(x1 + x2) / 2 + (side ? 4 : -4)} y={(y1 + y2) / 2} textAnchor={side ? "start" : "end"} className="classic-tree__edge-label">{side ? "no" : "yes"}</text>
        </g>;
      }))}
      {nodes.map(node => {
        const left = x.get(node.index)! - BOX_W / 2, top = node.depth * ROW_H;
        const share = node.rows ? node.positives / node.rows : 0;
        const classes = ["classic-tree__box", on.has(node.index) && "classic-tree__box--path", selected === node.index && "classic-tree__box--selected"].filter(Boolean).join(" ");
        return <g key={node.index}>
          <rect x={left} y={top} width={BOX_W} height={BOX_H} rx={4} className={classes} />
          <text x={left + 6} y={top + 15} className="classic-tree__text">{node.feature !== null ? SHORT_FEATURES[node.feature] : "leaf"}</text>
          <text x={left + 6} y={top + 29} className="classic-tree__text">{node.feature !== null ? condition(node) : kind === "value" ? `adds 0.1 × ${figure(node.value, 3)}` : `answers ${percent(node.value)}`}</text>
          <text x={left + 6} y={top + 44} className="classic-tree__meta">{formatCount(node.rows)} rows{kind === "share" ? ` · ${percent(share)} yes` : ""}</text>
          {kind === "share" && <>
            <rect x={left + 6} y={top + 52} width={BOX_W - 12} height={6} className="classic-tree__bar-track" />
            <rect x={left + 6} y={top + 52} width={(BOX_W - 12) * share} height={6} className="classic-tree__bar" />
          </>}
        </g>;
      })}
    </svg>
  </div>;
}

/**
 * The same tree as an outline a keyboard can walk (the WAI-ARIA tree pattern): up and
 * down move through the boxes in order, left goes to the parent, right to the "yes"
 * child, Home and End to the first and last. The focused box is the selected one.
 */
export function TreeOutline({ nodes, selected, onSelect, path, kind, label }: {
  nodes: TreeNode[]; selected: number; onSelect: (index: number) => void; path: number[]; kind: "share" | "value"; label: string;
}) {
  const items = useRef(new Map<number, HTMLLIElement>());
  const order: number[] = [];
  const parent = new Map<number, number>();
  const walk = (i: number) => {
    order.push(i);
    const n = nodes[i]!;
    if (n.feature !== null) { parent.set(n.left!, i); parent.set(n.right!, i); walk(n.left!); walk(n.right!); }
  };
  if (nodes.length) walk(0);
  const current = nodes[selected] ? selected : 0;
  // Focus follows a keyboard move once the new selection is drawn, not on the next frame,
  // which on a slow machine need not come in step with the redraw.
  const focusAfterMove = useRef<number>(undefined);
  useEffect(() => {
    const target = focusAfterMove.current;
    if (target === undefined) return;
    focusAfterMove.current = undefined;
    if (target === current) items.current.get(target)?.focus();
  });
  const move = (index: number | undefined) => {
    if (index === undefined) return;
    // Selecting the box already selected draws nothing again, so the effect would not run until
    // some unrelated redraw, and would then pull focus back here: focus that box at once instead.
    if (index === current) { items.current.get(index)?.focus(); return; }
    focusAfterMove.current = index;
    onSelect(index);
  };
  const keys = (event: KeyboardEvent) => {
    const at = order.indexOf(current);
    const node = nodes[current]!;
    const target = {
      ArrowDown: order[at + 1], ArrowUp: order[at - 1], Home: order[0], End: order.at(-1),
      ArrowLeft: parent.get(current), ArrowRight: node.feature !== null ? node.left! : undefined,
    }[event.key];
    if (event.key in { ArrowDown: 1, ArrowUp: 1, Home: 1, End: 1, ArrowLeft: 1, ArrowRight: 1 }) {
      event.preventDefault();
      move(target);
    }
  };
  const on = new Set(path);
  const render = (i: number, side: string) => {
    const n = nodes[i]!;
    const share = n.rows ? n.positives / n.rows : 0;
    const detail = kind === "share" ? `${percent(share)} yes` : n.feature === null ? `leaf number ${figure(n.value, 3)}` : "";
    const text = `${side}${n.feature !== null ? question(n) : "Leaf"} · ${formatCount(n.rows)} rows${detail ? " · " + detail : ""}${on.has(i) ? " · on the chosen row's path" : ""}`;
    return <li key={i} role="treeitem" aria-level={n.depth + 1} aria-selected={i === current} aria-expanded={n.feature !== null ? true : undefined}
      tabIndex={i === current ? 0 : -1} ref={element => { if (element) items.current.set(i, element); else items.current.delete(i); }}
      onClick={event => { event.stopPropagation(); onSelect(i); }} onKeyDown={event => { event.stopPropagation(); keys(event); }}
      className={on.has(i) ? "classic-outline__item classic-outline__item--path" : "classic-outline__item"}>
      <span className="classic-outline__text">{text}</span>
      {n.feature !== null && <ul role="group">{render(n.left!, "Yes: ")}{render(n.right!, "No: ")}</ul>}
    </li>;
  };
  return nodes.length ? <ul role="tree" aria-label={label} className="classic-outline">{render(0, "")}</ul> : null;
}
