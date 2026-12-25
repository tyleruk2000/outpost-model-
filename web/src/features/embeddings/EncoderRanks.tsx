import { useLayoutEffect, useRef, useState, type FormEvent } from "react";
import { Explained } from "../../components/ControlHelp";
import { knowledgeEncoderPath } from "../knowledge/api";
import { Link } from "react-router";
import type { RunInfo } from "../../api/types";
import { LearningFlow } from "../../components/LearningFlow";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { useRunMetrics } from "../runs/metrics";
import { type Split } from "./api";
import { prepareEvidencePath } from "./evidenceLinks";
import { ObservationDetails, RequestFeedback } from "./EncoderMeasurements";
import { GradeLabel } from "./Grades";
import { SavedPassage, splitNames } from "./Passages";
import { SavedQuestionPicker, StepSelect } from "./ScratchControls";
import { numberReading, scratchApi, type RankArm, type RankReceipt, type RankRow } from "./scratchApi";
import { inspectEncoderPath, type RankInspection } from "./scratchLinks";
import { fullStep, settledEncoder, useSavedEvidence } from "./scratchState";
import { shortId } from "../../components/recordNames";

export function EncoderRanks({ run, bundle, requested, steps, confirmed, permission }: {
  run: RunInfo; bundle: string; requested: string | null; steps: number[]; confirmed: boolean; permission: string;
}) {
  const metrics = useRunMetrics(run.id);
  const [earlierValue, setEarlier] = useState("0");
  const [laterChoice, setLater] = useState<string | null>(requested === "0" ? null : requested);
  const latestHint = steps.findLast(step => step > 0 && metrics.data?.embedding_evals?.some(row => row.step === step));
  const laterValue = laterChoice ?? latestHint?.toString() ?? "";
  const earlier = fullStep(earlierValue);
  const later = fullStep(laterValue);
  const earlierSaved = earlier !== null && steps.includes(earlier);
  const laterSaved = later !== null && steps.includes(later);
  const unordered = earlier !== null && later !== null && earlier >= later;
  const [split, setSplit] = useState<Split>("train");
  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState(3);
  const evidence = useSavedEvidence<RankReceipt>(run, [earlier, later], permission);
  const finalBlocked = split === "final" && !settledEncoder(run);
  const canCompare = earlierSaved && laterSaved && !unordered && !!question && !finalBlocked &&
    !evidence.busy && evidence.state.status !== "pending";
  const result = evidence.state.status === "ready" ? evidence.state.value : null;

  function compare() {
    if (!canCompare || earlier === null || later === null) return;
    setLater(String(later));
    void evidence.submit(async signal => {
      const value = await scratchApi.evaluate(run.id, {
        earlier_step: earlier, later_step: later, query_id: question, top_k: topK,
        ...(confirmed ? { confirm_private: true as const } : {}),
      }, signal);
      if (value.run_id !== run.id || value.bundle_id !== bundle || value.query.id !== question ||
        value.query.split !== split || value.held_back !== (split === "final") ||
        value.earlier.step !== earlier || value.later.step !== later ||
        typeof value.earlier.revision !== "string" || !value.earlier.revision ||
        typeof value.later.revision !== "string" || !value.later.revision) {
        throw new Error("The reply did not match the two saved updates and question. Choose Compare again to retry.");
      }
      return value;
    });
  }
  function submit(event: FormEvent) { event.preventDefault(); compare(); }
  return <div className="corpus-stack">
    <p><strong>Why compare saved ranks?</strong> Use the same question and the same candidate passages with both sets of weights. A useful result can move up, stay put or move down.</p>
    {requested === "0" && <p>Update 0 is the starting point. Choose a later full save to compare against it.</p>}
    <LearningFlow label="How search is checked" steps={[
      { visual: "save", label: "Choose two updates", detail: "Each has its own full saved weights.", why: "You can compare the start with later practice." },
      { visual: "lookup", label: "Rank the same passages", detail: "Use all 32 vector coordinates.", why: "Both runs of the calculation need the same candidates." },
      { visual: "compare", label: "Read the saved grades", detail: "Find the first known answer.", why: "Similarity and usefulness are measured separately." },
    ]} />
    {steps.length < 2 && <Empty title="Two saved checkpoints are needed" hint="Wait for another full checkpoint before comparing ranks." />}
    <form className="corpus-stack" onSubmit={submit}>
      <div className="corpus-fields">
        <StepSelect use="earlier" steps={steps} value={earlierValue} select={value => { setEarlier(value); evidence.clear(); }} />
        <StepSelect use="later" steps={steps} value={laterValue} select={value => { setLater(value); evidence.clear(); }} />
      </div>
      {metrics.isPending && laterChoice === null && <Loading label="Checking which checkpoints have recorded evaluations" />}
      {metrics.isError && laterChoice === null && <ErrorState error={metrics.error} retry={() => void metrics.refetch()} />}
      {!earlierSaved && <p role="status">{earlier === null ? "Choose an earlier full saved checkpoint." :
        `Update ${earlier} is not a full saved checkpoint. Choose an earlier save.`}</p>}
      {!laterSaved && laterChoice !== null && <p role="status">{laterChoice === ""
        ? "The requested later update is blank. Choose a full saved checkpoint."
        : later === null ? "Choose a later update from the saved list."
          : `Update ${later} is not a full saved checkpoint. Choose a later save.`}</p>}
      {!laterSaved && laterChoice === null && metrics.isSuccess &&
        <p role="status">No later full save has a recorded evaluation. Choose a later saved update to compare.</p>}
      {unordered && <p role="status">Choose a later update with more completed updates than the earlier one.</p>}
      <div className="corpus-fields">
        <Explained id="embeddings.ranks.split">{control => <label>Question split
          <select {...control} value={split} onChange={event => { setSplit(event.target.value as Split); setQuestion(""); evidence.clear(); }}>
            <option value="train">Train</option><option value="validation">Validation</option>
            <option value="final" disabled={!settledEncoder(run)}>Final · held back</option>
          </select>
        </label>}</Explained>
        <Explained id="embeddings.ranks.top_k">{control => <label>Show first results <select {...control} value={topK} onChange={event => { setTopK(Number(event.target.value)); evidence.clear(); }}>
          {Array.from({ length: 10 }, (_, index) => <option key={index} value={index + 1}>{index + 1}</option>)}
        </select></label>}</Explained>
      </div>
      {finalBlocked && <p role="status">Finish or stop this run before choosing a Final question.</p>}
      {!finalBlocked && <SavedQuestionPicker use="evaluation" bundle={bundle} split={split} allowFinal
        value={question} select={value => { setQuestion(value); evidence.clear(); }} />}
      {split === "final" && !finalBlocked && <p>Compare will open a held-back Final question for these two exact checkpoints.</p>}
      <Explained action="embeddings.ranks.run">{control => <button {...control} type="submit" className="button button--primary" disabled={!canCompare}>Compare saved ranks</button>}</Explained>
    </form>
    {evidence.busy && <p role="status">Wait for the storage or run action to finish before comparing.</p>}
    {evidence.state.status === "pending" && <Loading label="Calculating both ranks on the same passage set" />}
    <RequestFeedback status={evidence.state.status} error={evidence.state.status === "error" ? evidence.state.error : undefined} retry={compare} />
    {result && <RankResults result={result} />}
    <Link to="/guides/embedding-training#7-judge-the-result-on-questions-kept-out-of-updates">Read how the rank and coverage are measured</Link>
  </div>;
}

function rankChange(a: number | null, b: number | null) {
  if (a === null && b === null) return "No rank for a known answer in either result.";
  if (a === null) return `The later weights ranked a known answer at ${b}.`;
  if (b === null) return `The earlier weights ranked a known answer at ${a}. The later weights have no rank for one.`;
  if (a === b) return `Unchanged at rank ${a}.`;
  return b < a ? `Moved up from rank ${a} to ${b}.` : `Moved down from rank ${a} to ${b}.`;
}

function RankResults({ result }: { result: RankReceipt }) {
  const { query } = result;
  const heading = useRef<HTMLHeadingElement>(null);
  const [passage, setPassage] = useState("");
  useLayoutEffect(() => { heading.current?.focus(); }, [result]);
  return <section className="corpus-stack scratch-result" aria-label="Measured rank comparison">
    <h3 tabIndex={-1} ref={heading}>{query.text}</h3>
    <div className="scratch-inset corpus-stack" role="status">
      <strong>{splitNames[query.split]}{result.held_back ? " · held-back question" : ""}</strong>
      {result.held_back && <p>This checks one Final question. A split-wide success rate would need the other eligible Final questions too.</p>}
      <p>{result.inventory_count} candidate passages · {result.judged_count} judged · {result.known_answer_count} known {result.known_answer_count === 1 ? "answer" : "answers"}.
        {" "}{query.coverage === "complete" ? "Complete coverage." : query.coverage === "partial" ? "Partial coverage." : "Coverage unknown."}</p>
      {query.answer_status === "declared_no_answer" ? <p>Declared no answer. The rows show similarity scores for this question. Use the saved grades to see the no-answer declaration.</p> :
        query.answer_status === "undetermined" ? <p>Answer not determined. The saved grades do not establish an answer.</p> :
        <p><strong>First known answer.</strong> {rankChange(result.earlier.first_known_answer_rank, result.later.first_known_answer_rank)}</p>}
      <Link to={prepareEvidencePath(result.bundle_id, { question: query.id })}>Open question and saved grades</Link>
    </div>
    <RankTable result={result} selected={passage} onSelect={setPassage} />
    {passage && <>
      <SavedPassage key={passage} bundleId={result.bundle_id} selected={passage} />
      <div className="corpus-actions">
        {[result.earlier, result.later].map(arm => {
          const row = arm.rows.find(candidate => candidate.passage_id === passage);
          if (!row || row.cosine === null) return null;
          const rankInspection: RankInspection = { run: result.run_id, bundle: result.bundle_id, step: arm.step,
            revision: arm.revision, split: query.split, question: query.id, passage };
          return <Link className="button" key={arm.step} to={inspectEncoderPath(result.run_id, arm.step)} state={{ rankInspection }}>
            Inspect this score at update {arm.step}
          </Link>;
        })}
      </div>
    </>}
    <section className="scratch-inset corpus-stack" aria-label="Use the saved encoder in document search">
      <h3>Try this encoder on documents</h3>
      <p>Knowledge searches documents you prepare there from a dataset. This field-station corpus is not a dataset, so Knowledge cannot search it, and the encoder’s ranks there can differ from these.</p>
      <p>The link opens Knowledge with run <strong>{shortId(result.run_id, "run")}</strong> at saved step <strong>{result.later.step}</strong> chosen under Find passages. Prepare a snapshot from any ready dataset (with none yet, the <Link to="/knowledge/changed-note">Change a note experiment</Link> imports two short notes), pin the encoder and ask a question about those documents.</p>
      <Link to={knowledgeEncoderPath(result.run_id, result.later.step)}>Open Knowledge with this encoder chosen</Link>
    </section>
    <details><summary>Per-update rows, source links and measurements</summary>
      <div className="scratch-inputs">
        <RankColumn arm={result.earlier} result={result} />
        <RankColumn arm={result.later} result={result} />
      </div>
    </details>
    <details><summary>Exact comparison identity</summary>
      <dl className="corpus-data">
        <dt>Earlier checkpoint revision</dt><dd><code>{result.earlier.revision}</code></dd>
        <dt>Later checkpoint revision</dt><dd><code>{result.later.revision}</code></dd>
        <dt>Fixed passage inventory</dt><dd><code>{result.inventory_sha256}</code></dd>
      </dl>
    </details>
  </section>;
}

function RankTable({ result, selected, onSelect }: { result: RankReceipt; selected: string; onSelect: (id: string) => void }) {
  const earlier = new Map(result.earlier.rows.map(row => [row.passage_id, row]));
  const later = new Map(result.later.rows.map(row => [row.passage_id, row]));
  const candidates = [...later.values(), ...result.earlier.rows.filter(row => !later.has(row.passage_id))];
  if (!candidates.length) return <Empty title="No passage rows available" hint="Open the per-update measurements to check the inputs." />;
  const label = "Same passages at two saved updates";
  return <div className="corpus-stack">
    <p>Compare each passage across the two saves. The rank orders the full <GlossaryTerm term="cosine similarity">cosine</GlossaryTerm> scores:
      how closely the question’s and the passage’s lists of numbers point the same way, at most 1. The grade is separate evidence about how useful the passage is for this question. Increase Show first results to see more rows, or choose a passage to read its source text.</p>
    {(result.earlier.unranked_count > 0 || result.later.unranked_count > 0) &&
      <p>Some passages could not be ranked. Open the per-update measurements to check why.</p>}
    <TableScroll label={label}><table className="data-table scratch-rank-table">
      <caption>{label}</caption>
      <thead><tr><th scope="col">Candidate passage</th><th scope="col">Saved grade</th>
        <th scope="col">Update {result.earlier.step}</th><th scope="col">Update {result.later.step}</th></tr></thead>
      <tbody>{candidates.map(row => {
        const title = row.heading_path.join(" › ") || row.source_path;
        return <tr key={row.passage_id} className="scratch-rank-card">
          <th scope="row"><button className="button button--small" type="button" data-no-explain="selection"
            aria-pressed={selected === row.passage_id}
            aria-label={`Read passage: ${title}`}
            onClick={() => onSelect(selected === row.passage_id ? "" : row.passage_id)}>{title}</button></th>
          <td data-label="Saved grade">{row.grade === null ? "No saved grade" : <GradeLabel grade={row.grade} />}</td>
          <td data-label={`Update ${result.earlier.step}`}><RankReading row={earlier.get(row.passage_id)} /></td>
          <td data-label={`Update ${result.later.step}`}><RankReading row={later.get(row.passage_id)} /></td>
        </tr>;
      })}</tbody>
    </table></TableScroll>
    <CosineRange earlier={result.earlier} later={result.later} />
  </div>;
}

/** What is worth noticing in the table: how far apart the shown scores are at each update. */
function CosineRange({ earlier, later }: { earlier: RankArm; later: RankArm }) {
  const range = (arm: RankArm) => {
    const scores = arm.rows.flatMap(row => row.cosine === null ? [] : [row.cosine]);
    return scores.length > 1 ? [Math.min(...scores), Math.max(...scores)] as const : undefined;
  };
  const [first, second] = [range(earlier), range(later)];
  if (!first || !second) return null;
  const words = (arm: RankArm, [low, high]: readonly [number, number]) =>
    `update ${arm.step} from ${numberReading(low)} to ${numberReading(high)} (a spread of ${numberReading(high - low)})`;
  return <p className="note"><strong>What to notice:</strong> among the rows each update returned, the cosines run at{" "}
    {words(earlier, first)} and at {words(later, second)}. A wider spread means the encoder tells these passages further apart for this question; the grades say whether it put the useful ones first.</p>;
}

function RankReading({ row }: { row: RankRow | undefined }) {
  if (!row) return "Outside returned rows";
  return <>{row.rank === null ? "Unranked" : `Rank ${row.rank}`}
    <br />Full cosine {row.cosine === null ? "unavailable" : numberReading(row.cosine)}</>;
}

function RankColumn({ arm, result }: { arm: RankArm; result: RankReceipt }) {
  return <section className="scratch-inset corpus-stack" aria-label={`Ranks at update ${arm.step}`}>
    <h3>Update {arm.step}{arm.step === 0 ? " · starting weights" : ""}</h3>
    <p>First known answer rank <strong>{arm.first_known_answer_rank ?? "Unavailable"}</strong></p>
    {arm.invalid_query_reason && <p role="status">The query vector is unavailable for ranking ({arm.invalid_query_reason === "empty" ? "no text tokens" : "near-zero length"}).</p>}
    {!!arm.unranked_count && <p>{arm.unranked_count} candidates could not be ranked.</p>}
    {arm.rows.length ? <ol className="corpus-list scratch-ranks">
      {arm.rows.map(row => <li key={row.passage_id}>
        <div><strong>{row.rank === null ? "Unranked" : `Rank ${row.rank}`}</strong><span>Full cosine {row.cosine === null ? "unavailable" : numberReading(row.cosine)}</span></div>
        <Link to={prepareEvidencePath(result.bundle_id, { question: result.query.id, passage: row.passage_id })}>
          {row.heading_path.join(" › ") || row.source_path}
        </Link>
        <p><GradeLabel grade={row.grade ?? undefined} />{" "}
          <span className="corpus-tag">{row.seen_in_update ? "Used in updates by this step" : "Unseen in updates at this step"}</span></p>
      </li>)}
    </ol> : <Empty title="No ranked rows are available" />}
    <ObservationDetails observation={arm.observation} step={arm.step} />
  </section>;
}
