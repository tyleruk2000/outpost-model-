/**
 * Section 5, change one token of the prompt: the prompt's tokens (one forward pass in the
 * server, from the person's button) to choose the position, a replacement from the run's
 * vocabulary, and from one record of `cache_lab.changed_prompt` the key and value change
 * heatmaps (layers down, positions across), each layer's changed positions in words, the
 * rebuild against the reuse of the cache before the change, and the gap between them.
 */
import { useMemo, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import type { Token } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { formatCount, formatNumber } from "../../components/format";
import { Heatmap } from "../../components/Heatmap";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { TokenStrip, visibleText } from "../../components/TokenStrip";
import { VisualReading } from "../../components/VisualReading";
import { readDistribution, type ChangedResult, type InferenceRecord } from "./inferenceApi";
import { compareWords, gap, spreadWords } from "./timings";

/** Each position from `start` to the end where a row's value is above 0, as ranges in words: "6", "6 to 15", "6, 8 and 10 to 12". */
export function positionsWords(row: number[], start = 0): string {
  const changed = row.map((value, index) => ({ value, index })).filter(entry => entry.index >= start && entry.value > 0).map(entry => entry.index);
  const ranges: [number, number][] = [];
  for (const index of changed) {
    const last = ranges.at(-1);
    if (last && last[1] === index - 1) last[1] = index; else ranges.push([index, index]);
  }
  const words = ranges.map(([from, to]) => (from === to ? String(from) : `${from} to ${to}`));
  return words.length <= 1 ? (words[0] ?? "none") : `${words.slice(0, -1).join(", ")} and ${words.at(-1)}`;
}

/** One layer's grid row in words: which positions changed, and what was measured before the change. */
export function layerWords(row: number[], layer: number, position: number): string {
  const before = row.slice(0, position);
  const largestBefore = before.length ? Math.max(...before) : null;
  const changed = positionsWords(row, position);
  const after = row.slice(position);
  const all = after.every(value => value > 0);
  const where = changed === "none" ? "no position changed" : changed === String(position) ? `only position ${position} changed` : all ? `every position from ${position} on changed` : `positions ${changed} changed`;
  const beforeWords = largestBefore === null ? "" : `; before position ${position} the largest difference was ${gap(largestBefore)}`;
  return `Layer ${layer}: ${where} (largest ${gap(Math.max(...after))})${beforeWords}.`;
}

/** One token's text as a token box draws it: whitespace visible (␣, ↵, ⇥), an empty token as ∅. */
export const shownToken = (text: string) => (text === "" ? "∅" : visibleText(text));

export interface Picked { position: number | null; replacement: number | null; length: number | null }

/** Choose the position and the replacement: the prompt's tokens are read only when the person asks. */
export function ChangePicker({ request, vocab, picked, onPick, disabled }: {
  request: { run_id: string; step: number | null; text: string | null; confirm_private: boolean } | null;
  vocab: { id: number; text: string }[] | undefined;
  picked: Picked; onPick: (picked: Picked) => void; disabled: boolean;
}) {
  const read = useMutation({ mutationFn: () => readDistribution(request!) });
  const [search, setSearch] = useState("");
  const tokens: Token[] = useMemo(() => read.data ? read.data.prompt.ids.map((id, index) => ({ id, text: read.data.prompt.texts[index] ?? "" })) : [], [read.data]);
  const matches = useMemo(() => (vocab ?? []).filter(entry => !search || entry.text.includes(search) || String(entry.id) === search).slice(0, 200), [vocab, search]);
  const current = picked.position !== null && tokens[picked.position] ? tokens[picked.position]!.id : null;
  return <div className="inside-part">
    <p>By default the lab changes the token in the middle of the prompt to the next token id. To choose, read the prompt’s tokens (one forward pass in the server, on the processor; nothing is saved), then choose a token and its replacement.</p>
    <div className="inside-actions">
      <Explained action="inference.changed.read_tokens">{control => <button {...control} type="button" className="button" disabled={!request || disabled || read.isPending} onClick={() => read.mutate()}>Read the prompt’s tokens</button>}</Explained>
    </div>
    <div aria-live="polite">{read.isPending && <Loading label="Reading the prompt’s tokens" />}</div>
    {read.isError && <ErrorState error={read.error} retry={() => read.mutate()} />}
    {read.data && <>
      <TokenStrip tokens={tokens} selected={picked.position ?? undefined} label="The prompt’s tokens" explain="inference.changed.position"
        onSelect={index => onPick({ ...picked, position: index, length: tokens.length })} />
      <div className="inside-fields">
        <Explained id="inference.changed.search">{control => <label>Find a replacement<input {...control} type="search" value={search} onChange={event => setSearch(event.target.value)} /></label>}</Explained>
        <Explained id="inference.changed.replacement">{control => <label>Replacement token<select {...control} value={picked.replacement ?? ""} onChange={event => onPick({ ...picked, length: tokens.length, replacement: event.target.value === "" ? null : Number(event.target.value) })}>
          <option value="">The next token id (the default)</option>
          {matches.filter(entry => entry.id !== current).map(entry => <option key={entry.id} value={entry.id}>“{shownToken(entry.text)}” (id {entry.id})</option>)}
        </select></label>}</Explained>
      </div>
      <p className="inside-caption">{picked.position === null ? `No token chosen: the middle one, position ${Math.floor(tokens.length / 2)}, is changed.` : `Position ${picked.position} (“${shownToken(tokens[picked.position]?.text ?? "?")}”) is changed.`} ␣ marks a space and ↵ a new line. {matches.length === 200 ? "The list shows the first 200 matches." : ""}</p>
    </>}
  </div>;
}

export function ChangedPrompt({ record, tokenText }: { record: InferenceRecord<ChangedResult>; tokenText: (id: number) => string }) {
  const { result } = record;
  const [part, setPart] = useState<"keys" | "values">("keys");
  const grid = result.difference[part];
  const p = result.position;
  const P = result.original.length;
  const columns = Array.from({ length: P }, (_, index) => String(index));
  const rows = grid.map((_, layer) => `Layer ${layer}`);
  const { summary } = result;
  return <div className="inside-part">
    <p>The prompt of {P} tokens had position {p} changed from “{tokenText(result.original[p]!)}” to “{tokenText(result.replacement)}”. The lab ran the original prompt with the cache and kept it, ran the changed prompt from nothing (<strong>rebuild</strong>: {result.positions.rebuild} positions computed), and ran it again keeping the original cache’s first {result.reused_positions} positions and computing only from the change (<strong>reuse</strong>: {result.positions.reuse} positions computed).</p>
    <div className="inside-tabs" role="group" aria-label="Which stored tensors the heatmap compares">
      {(["keys", "values"] as const).map(name => <button key={name} type="button" className="button button--small" data-no-explain="view" aria-pressed={part === name} onClick={() => setPart(name)}>{name === "keys" ? "Keys" : "Values"}</button>)}
    </div>
    <div className="inside-frame">
      <Heatmap values={grid} rowLabels={rows} colLabels={columns} selected={{ col: p }} strongest={0} curve="sqrt"
        marks={grid.flatMap((row, layer) => row.flatMap((value, col) => value > 0 ? [{ row: layer, col, symbol: "•", label: "changed: not exactly 0" }] : []))}
        label={`The largest difference between the original and the changed prompt’s stored ${part}, per layer and position; position ${p} is the changed one`}
        formatValue={gap} />
    </div>
    <ul>{grid.map((row, layer) => <li key={layer}>{layerWords(row, layer, p)}</li>)}</ul>
    <VisualReading what={`Per layer and position, the largest difference between the original and the changed prompt’s stored ${part}, over every head and every number each head stores.`}
      how="Darker is a larger difference; a dot marks every cell that is not exactly 0, however small, so a tiny change is not mistaken for none. The outlined column is the changed position. The list above says where each layer was exactly 0."
      why="A position attends only to itself and earlier positions, so nothing before the change can differ; in layer 0 a key depends only on its own token and position."
      source="This record’s rebuilt cache against the original prompt’s cache."
      limits={`“Exactly 0” is said only where the measured difference was 0.0. Measured on ${record.device === "mps" ? "MPS" : "the CPU"}; the server’s tests assert it on the CPU only.`} />
    <p>Rebuild took {spreadWords(summary.rebuild)}; reuse {spreadWords(summary.reuse)}. By the lesson’s rule, {compareWords(summary.reuse, summary.rebuild, summary.comparison, { slowerName: "rebuild", fasterName: "reuse" })}. Worked out from the shapes: {formatCount(result.multiply_adds.rebuild)} multiply-adds to rebuild, {formatCount(result.multiply_adds.reuse)} to reuse.</p>
    <p role="note">The largest gap between rebuild and reuse’s scores for the first new token was {gap(result.worst_gap.gap)}, where the largest score was {formatNumber(result.worst_gap.largest_logit, { digits: 3 })}. {record.meanings.worst_gap ?? ""}</p>
    <details className="inside-twin">
      <summary>The heatmap as a table</summary>
      <TableScroll label={`The ${part} differences as a table`}>
        <table className="data-table teaching-table">
          <caption>The largest difference in the stored {part}, per layer (rows) and position (columns)</caption>
          <thead><tr><th scope="col">Layer</th>{columns.map(column => <th key={column} scope="col">{column}</th>)}</tr></thead>
          <tbody>{grid.map((row, layer) => <tr key={layer}><th scope="row">{layer}</th>{row.map((value, index) => <td key={index} className="inside-num">{gap(value)}</td>)}</tr>)}</tbody>
        </table>
      </TableScroll>
    </details>
  </div>;
}
