import type { ReactNode } from "react";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Link } from "react-router";
import { TableScroll } from "../../components/TableScroll";
import { formatCount, formatDuration } from "../../components/format";
import type { AnswerArm, ArmName, Level, Model, PromptPreview, Retrieval, RowRange, SearchReceipt, Split, SourceRecord } from "./types";
import { shortId } from "../../components/recordNames";

export const stages = [
  { name: "Prepare documents", input: "Saved text", operation: "Cut into passages", output: "Saved snapshot",
    purpose: "Save the passages that future searches can return. Each snapshot keeps the version of your notes used by its searches." },
  { name: "Find passages", input: "Question + snapshot", operation: "Score the passages", output: "Saved ranks",
    purpose: "Find passages worth reading or passing to the answer model." },
  { name: "Build model input", input: "Question + chosen passages", operation: "Assemble both inputs", output: "Reviewed input",
    purpose: "The lab puts the same question into both inputs and adds selected evidence to one. Check what fits before asking the model to answer." },
  { name: "Answer and check", input: "Reviewed input", operation: "Generate and check", output: "Saved comparison",
    purpose: "Check the original text and the saved replies for the same question." },
] as const;

export type Stage = 0 | 1 | 2 | 3;

export const armTitle: Record<ArmName, string> = { without_passages: "Model only", with_passages: "Model with RAG" };
/** A search method's name, with BM25 linked to its glossary entry. */
export function RetrievalTitle({ kind }: { kind: Retrieval["kind"] }) {
  return kind === "bm25" ? <>Word search (<GlossaryTerm term="BM25">BM25</GlossaryTerm>)</> : <>{retrievalTitle[kind]}</>;
}

export const retrievalTitle: Record<Retrieval["kind"], string> = {
  bm25: "Word search (BM25)", scratch_encoder: "Saved scratch encoder", base_minilm: "Local base MiniLM",
};
export const stateTitle = { complete: "Complete", cancelled: "Cancelled", failed: "Failed", running: "Running", stopping: "Stopping" };
export const splitTitle: Record<Split, string> = { train: "Training split", val: "Validation split" };

/** A grouped record's rows in words: "rows 2,001 to 2,016", "row 7". */
export function rowsInWords({ first, count }: RowRange): string {
  if (count === 0) return "no rows (a split of one row holds nothing back)";
  return count === 1 ? `row ${formatCount(first)}` : `rows ${formatCount(first)} to ${formatCount(first + count - 1)}`;
}

/** What a record is called wherever it is listed or cited: its document, and for grouped
 * Hub rows the rows it holds. */
export function recordName(record: Pick<SourceRecord, "document" | "rows">): string {
  return record.rows ? `${record.document}, ${rowsInWords(record.rows)}` : record.document;
}
export function modelTitle(model: Model) {
  return model.kind === "native" ? `GPT run ${shortId(model.run_id, "run")}, step ${model.step}` : model.model;
}
/** A knowledge-base record's short id; a run, dataset, digest or revision uses its own kind. */
export const short = (id: string) => shortId(id, "knowledge");
export const number = (value: number | null | undefined) => value == null ? "Unavailable" : value.toString();
export const samplingTopKDefault = (provider: Model["kind"]) => provider === "native" ? "All candidates" : "Runtime default";
export function wallDuration(ms: number | null | undefined) {
  if (ms == null || !Number.isFinite(ms) || ms < 0) return "Unavailable";
  return formatDuration(ms, "ms");
}
export const codePoints = (text: string, start: number, end?: number) => Array.from(text).slice(start, end).join("");
export function inputReachedRuntime(arm?: AnswerArm): boolean {
  return arm?.state === "complete" || Boolean(arm?.events?.length || arm?.output_ids?.length || arm?.output || arm?.thinking);
}
/**
 * After the lab GPT fell back from Keep input through output: true when the input without passages
 * had room for its reply, so the chosen passages are what did not fit (native.py _prepare,
 * knowledge_no_evidence_fits); false when even the question and reply did not.
 */
export function passagesDidNotFit(preview: PromptPreview) {
  const bare = preview.arms.find(arm => arm.name === "without_passages")?.context;
  return preview.mode === "with_without" && bare?.input_tokens != null && bare.capacity != null &&
    bare.input_tokens + bare.output_budget <= bare.capacity;
}
export function searchForInput(preview: PromptPreview, search?: SearchReceipt) {
  return search?.id === preview.search_id && search.digest === preview.search_digest &&
    search.snapshot_id === preview.snapshot_id && search.snapshot_digest === preview.snapshot_digest ? search : undefined;
}
export const guide = "/guides/knowledge-base-lab";

export function Teaching({ stage, level, onLevel }: { stage: Stage; level: Level; onLevel: (level: Level) => void }) {
  const reading = stages[stage];
  return <div className="kb-teaching">
    <p>{reading.purpose}</p>
    <dl className="kb-flow" aria-label="Current stage flow">
      <div><dt>Input</dt><dd>{reading.input}</dd></div>
      <div><dt>Operation</dt><dd>{reading.operation}</dd></div>
      <div><dt>Output</dt><dd>{reading.output}</dd></div>
    </dl>
    <div className="kb-actions kb-level" role="group" aria-label="Teaching detail">
      {(["Beginner", "Technical", "Developer"] as const).map(item =>
        <button key={item} className="button button--small" type="button" aria-pressed={level === item} data-no-explain="view"
          onClick={() => onLevel(item)}>{item}</button>)}
    </div>
  </div>;
}

export function Table({ label, headings, children }: { label: string; headings: ReactNode[]; children: ReactNode }) {
  return <TableScroll label={label}><table className="data-table teaching-table kb-table">
    <caption>{label}</caption>
    <thead><tr>{headings.map((heading, index) => <th key={index} scope="col">{heading}</th>)}</tr></thead>
    <tbody>{children}</tbody>
  </table></TableScroll>;
}

export function Developer({ label, value, source }: { label: string; value: unknown; source?: string }) {
  return <details className="kb-details"><summary>{label}</summary>
    <p><Link to={guide}>Run the lab from a terminal</Link>{source && <> · Server source <code>{source}</code></>}</p>
    <pre className="kb-text">{JSON.stringify(value, null, 2)}</pre>
  </details>;
}

export function Text({ children, label }: { children: ReactNode; label?: string }) {
  return <pre className="kb-text" aria-label={label}>{children}</pre>;
}
