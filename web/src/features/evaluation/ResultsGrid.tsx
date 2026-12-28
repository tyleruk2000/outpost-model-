/**
 * The results grid (section 2): one row per case, one column per model and prompt at the
 * seed shown, each cell the call's outcome under the scorer shown, in words as well as
 * colour. A cell opens the saved reply with every scorer's reading of it. A held-out case's
 * cell says only that it is held out: its outcome reaches the page through the counted look
 * alone (the server sends no score for it here, and refuses its reply).
 *
 * The table is one tab stop: the arrow keys, Home and End move between cells, Enter or Space
 * opens one.
 */
import { useQuery } from "@tanstack/react-query";
import { type KeyboardEvent, useEffect, useMemo, useRef, useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { callQuery, isGoing, SCORERS, type CaseSet, type Line, type ScorerId, type RunView } from "./evaluationApi";
import { ENDED_WORDS, OUTCOME_WORDS, SCORER_NAMES } from "./evaluationWords";

interface Cell { text: string; tone: "right" | "wrong" | "none" | "other"; marks: string[]; line: Line | null }

function cellOf(line: Line | undefined, scorer: ScorerId, kind: "number" | "text"): Cell {
  if (!line) return { text: "not yet run", tone: "other", marks: [], line: null };
  // A held-out call's cut-off is said nowhere here: a reply cut short is likely to have no
  // answer line, so it would hint at the outcome the counted look alone may show.
  const marks = [line.source === "store" ? "saved" : "", line.cut_off && line.part !== "held-out" ? "cut off" : "", line.other_ollama_work?.length ? "shared" : ""].filter(Boolean);
  if (line.ended !== "ok") return { text: line.ended ? ENDED_WORDS[line.ended] : "in flight", tone: "other", marks, line };
  if (!line.scores) return { text: "held out", tone: "other", marks, line };
  const outcome = line.scores[kind === "text" ? "exact-text" : scorer];
  if (!outcome) return { text: "scorer does not apply", tone: "other", marks, line };
  return { text: OUTCOME_WORDS[outcome], tone: outcome === "right" ? "right" : outcome === "wrong-answer" ? "wrong" : "none", marks, line };
}

function CallDetail({ set, line }: { set: CaseSet; line: Line }) {
  const call = useQuery({ ...callQuery(set.id, line.key) });
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => { heading.current?.focus(); }, [line.key]);
  const question = set.cases.find(c => c.id === line.case)?.question;
  return <section className="ev-detail" aria-labelledby="ev-call">
    <h3 id="ev-call" tabIndex={-1} ref={heading}>Case {line.case}, prompt {line.prompt}, seed {line.seed}, {line.model}</h3>
    {question && <p><span className="ev-caption">Question:</span> {question}</p>}
    <p><span className="ev-caption">Expected answer:</span> {String(line.expected)}</p>
    {call.isPending ? <Loading label="Reading the saved reply" /> : call.isError ? <ErrorState error={call.error} retry={() => void call.refetch()} /> : <>
      {call.data.reply === null ? <p>This call’s saved reply is no longer kept, so only its outcomes are shown.</p>
        : <pre className="ev-reply">{call.data.reply}</pre>}
      <ul className="ev-readings">{SCORERS.map(id => <li key={id}>{SCORER_NAMES[id]}: {call.data.line.scores?.[id] ? OUTCOME_WORDS[call.data.line.scores[id]!] : "does not apply to this case"}</li>)}</ul>
      <p className="ev-caption">{line.source === "store" ? "Answered from the saved replies: this request was already kept, so it was not sent again."
        : `Sent to Ollama: ${line.wall_ms == null ? "time not recorded" : `${formatCount(Math.round(line.wall_ms))} ms`} on the lab’s clock, ${line.fields?.eval_count ?? "an unrecorded number of"} tokens written by Ollama’s count, ended “${line.fields?.done_reason ?? "not recorded"}”.`}
        {line.cut_off ? " Cut off by the reply limit; scored as it is." : ""}
        {line.other_ollama_work?.length ? ` Sent while other lab work was using Ollama: ${line.other_ollama_work.join(", ")}.` : ""}
        {" "}This is the reply kept for this call; the same call sent again may not give the same reply.</p>
      {!call.data.current && <p role="status">The case or the prompt has changed since this call, so it no longer counts in the report.</p>}
    </>}
  </section>;
}

export function ResultsGrid({ set, run }: { set: CaseSet; run: RunView }) {
  const [scorer, setScorer] = useState<ScorerId>("tolerant");
  const [seed, setSeed] = useState(run.spec.seeds[0] ?? 1);
  const [at, setAt] = useState({ row: 0, col: 0 });
  const [open, setOpen] = useState<{ row: number; col: number } | null>(null);
  const table = useRef<HTMLTableElement>(null);
  useEffect(() => { setSeed(run.spec.seeds[0] ?? 1); setOpen(null); }, [run.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const columns = useMemo(() => run.spec.models.flatMap(model => run.spec.prompts.map(prompt => ({ model, prompt }))), [run.spec]);
  const rows = useMemo(() => {
    const planned = new Set(run.case_ids);
    const order = set.cases.filter(c => planned.has(c.id));
    const known = new Set(order.map(c => c.id));
    return [...order, ...run.case_ids.filter(id => !known.has(id)).map(id => ({ id, kind: "number" as const, part: "tuning" as const }))];
  }, [run.case_ids, set.cases]);
  const lines = useMemo(() => new Map(run.lines.map(line => [`${line.case}|${line.model}|${line.prompt}|${line.seed}`, line])), [run.lines]);
  const cell = (row: number, col: number) => {
    const c = rows[row]!, column = columns[col]!;
    return cellOf(lines.get(`${c.id}|${column.model}|${column.prompt}|${seed}`), scorer, c.kind);
  };
  const many = run.spec.models.length > 1;
  const heldOut = run.spec.cases === "held-out";

  function move(event: KeyboardEvent<HTMLTableElement>) {
    const last = { row: rows.length - 1, col: columns.length - 1 };
    const next = { ...at };
    if (event.key === "ArrowRight") next.col = Math.min(last.col, at.col + 1);
    else if (event.key === "ArrowLeft") next.col = Math.max(0, at.col - 1);
    else if (event.key === "ArrowDown") next.row = Math.min(last.row, at.row + 1);
    else if (event.key === "ArrowUp") next.row = Math.max(0, at.row - 1);
    else if (event.key === "Home") { next.col = 0; if (event.ctrlKey) next.row = 0; }
    else if (event.key === "End") { next.col = last.col; if (event.ctrlKey) next.row = last.row; }
    else return;
    event.preventDefault();
    setAt(next);
    table.current?.querySelector<HTMLButtonElement>(`[data-cell="${next.row}-${next.col}"]`)?.focus();
  }

  const chosen = open && rows[open.row] && columns[open.col] ? cell(open.row, open.col) : null;
  const done = run.lines.filter(line => line.seed === seed).length;
  return <div className="ev-part">
    <div className="ev-fields">
      <Explained id="evaluation.score.grid_scorer">{control => <label>Scorer shown<select {...control} value={scorer} onChange={event => setScorer(event.target.value as ScorerId)}>
        {SCORERS.filter(id => id !== "exact-text").map(id => <option key={id} value={id}>{SCORER_NAMES[id]}</option>)}
      </select></label>}</Explained>
      {run.spec.seeds.length > 1 && <Explained id="evaluation.score.grid_seed">{control => <label>Seed shown<select {...control} value={seed} onChange={event => { setSeed(Number(event.target.value)); setOpen(null); }}>
        {run.spec.seeds.map(n => <option key={n} value={n}>{n}</option>)}
      </select></label>}</Explained>}
    </div>
    <p className="ev-caption">{heldOut ? "A held-out run: each cell says only whether its call ended ok. Its outcomes are shown through the counted look below, never here." : "A case whose answer is text is scored by exact text whatever scorer is shown."} Marks: <strong>saved</strong>, answered from the saved replies; <strong>cut off</strong>, stopped by the reply limit; <strong>shared</strong>, sent while other lab work was using Ollama. {formatCount(done)} {done === 1 ? "call" : "calls"} held at seed {seed}{isGoing(run.state) ? " so far" : ""}.</p>
    <TableScroll label={`Outcomes of ${rows.length} cases at seed ${seed}`}>
      <table className="data-table teaching-table ev-grid" ref={table} onKeyDown={move}>
        <caption>Each call’s outcome, by the {SCORER_NAMES[scorer].toLowerCase()} scorer, at seed {seed}</caption>
        <thead><tr><th scope="col">Case</th>{columns.map(column => <th key={`${column.model}|${column.prompt}`} scope="col">{column.prompt}{many ? `, ${column.model}` : ""}</th>)}</tr></thead>
        <tbody>{rows.map((c, row) => <tr key={c.id}>
          <th scope="row">{c.id}</th>
          {columns.map((column, col) => {
            const shown = cell(row, col);
            return <td key={`${column.model}|${column.prompt}`} data-tone={shown.tone}>
              <button type="button" className="ev-cell selectable" data-no-explain="view" data-cell={`${row}-${col}`} tabIndex={at.row === row && at.col === col ? 0 : -1}
                aria-pressed={open?.row === row && open.col === col} onFocus={() => setAt({ row, col })} onClick={() => setOpen({ row, col })}>
                {shown.text}{shown.marks.length ? <span className="ev-marks"> · {shown.marks.join(" · ")}</span> : null}
              </button>
            </td>;
          })}
        </tr>)}</tbody>
      </table>
    </TableScroll>
    {chosen && (chosen.line && chosen.line.scores && chosen.line.ended === "ok" ? <CallDetail set={set} line={chosen.line} />
      : <p role="status" className="ev-detail">{!chosen.line ? "This call has not been made yet."
        : chosen.line.ended !== "ok" ? `This call did not end ok (${chosen.text}), so it has no outcome and is left out of every count.`
          : "This is a held-out case: its reply and outcome are shown only through the counted look at the held-out cases."}</p>)}
  </div>;
}
