import { useState } from "react";
import { Link } from "react-router";
import { Explained } from "../../../components/ControlHelp";
import { evidenceId, evidenceQuery, knowledgePath } from "../api";
import { inputReachedRuntime, modelTitle, short, Table } from "../Teaching";
import { firstInputChange, sameSearchPolicy, verifiedSearch } from "./evidence";
import { AnswerEvidence, InputEvidence, checkPreview, matchesModel, SearchEvidence, type Reading } from "./Trial";
import { ActionStatus, useLessonAction } from "./work";
import { SourceDiff } from "./EditionPanel";

export function ReadingPanel({ reading, label }: { reading: Reading; label: string }) {
  const answer = reading.answer;
  return <details className="kb-details"><summary>{label} · {answer?.state ?? "search only"} · {short(reading.snapshot.id)}</summary>
    {reading.prediction && <p><strong>My prediction</strong> · {reading.prediction}</p>}
    <SearchEvidence {...reading} />
    {answer ? <><AnswerEvidence answer={answer} />
      <details className="kb-details"><summary>Prepared and recorded model inputs</summary><InputEvidence preview={answer.preview} results={answer.arms} /></details>
    </> : <p>This arm has a search receipt. No answer was selected for the comparison.</p>}
  </details>;
}

export function Results({ readings }: { readings: { label: string; reading: Reading }[] }) {
  const arm = (r: Reading) => r.answer?.preview.arms.find(a => a.name === "with_passages");
  const stale = readings.find(row => row.label === "Stale index")?.reading;
  const fresh = readings.find(row => row.label === "Refreshed index")?.reading;
  const first = stale ?? readings[0]?.reading;
  const last = fresh ?? readings.at(-1)?.reading;
  return <section className="kb-panel"><h3>What changed between answers?</h3>
    <p>Follow one row from left to right. Search supplies temporary input for generation. The model can ignore a passage or generate an incorrect answer.</p>
    <Table label="Saved experimental evidence" headings={["Arm", "Searchable snapshot", "Model weights", "Temporary model input", "Actual output"]}>
      {readings.flatMap(({label,reading}) => reading.answer?.arms.length ? reading.answer.arms.map(a => {
        const prompt = reading.answer!.preview.arms.find(p => p.name === a.name);
        return <tr key={label+a.name}><th scope="row">{label} · {a.name === "with_passages" ? "with passages" : "no passages"}</th>
          <td><Link to={knowledgePath("snapshots",reading.snapshot.id)}>{short(reading.snapshot.id)}</Link></td>
          <td>{a.identity_verified_after ? "Fixed · verified" : "Final identity unverified"}<br/>{modelTitle(reading.answer!.preview.model)}</td>
          <td>{prompt?.first_window_decoded_input ?? prompt?.text ?? "Unavailable"}
            {prompt?.context.tokenisation === "provider_internal_unknown" && <p>{inputReachedRuntime(a) ? "Submitted text" : "Prepared text · submission unconfirmed"}
              {" · provider tokens unavailable"}</p>}
            {prompt?.context.tokenisation === "exact_saved_tokeniser" && !inputReachedRuntime(a) && <p>Prepared input · model execution unconfirmed</p>}</td>
          <td>{a.output || "(empty output)"} · {a.state}</td></tr>;
      }) : [<tr key={label}><th scope="row">{label} · search only</th><td>{short(reading.snapshot.id)}</td><td colSpan={3}>No completed model reply for this search.</td></tr>])}
    </Table>
    {first && last && first !== last && <>
      <p><strong>Compare {short(first.snapshot.id)} and {short(last.snapshot.id)}</strong> · {firstInputChange(arm(first), arm(last))}</p>
      {first.snapshot.id !== last.snapshot.id && <SourceDiff before={first.snapshot} after={last.snapshot} />}
    </>}
    {readings.map(({label, reading}) => <ReadingPanel key={label} reading={reading} label={label} />)}
  </section>;
}

async function loadReading(id: string, signal: AbortSignal): Promise<Reading> {
  const answer = await evidenceQuery("comparisons", id).queryFn({ signal });
  if (answer.id !== id || !evidenceId(answer.search_id) || !evidenceId(answer.snapshot_id)) throw new Error("This attempt has an unavailable source association.");
  const [search, snapshot] = await Promise.all([evidenceQuery("searches", answer.search_id).queryFn({signal}),
    evidenceQuery("snapshots", answer.snapshot_id).queryFn({signal})]);
  if (search.id !== answer.search_id || snapshot.id !== answer.snapshot_id) throw new Error("These saved records do not belong to this attempt.");
  verifiedSearch(snapshot, search, answer.preview.question);
  checkPreview(answer.preview, snapshot, search, answer.preview.model);
  return {answer, search, snapshot};
}

export function Reopen() {
  const action = useLessonAction();
  const [left, setLeft] = useState(""), [right, setRight] = useState("");
  const [pair, setPair] = useState<Reading[]>([]);
  return <details className="kb-panel"><summary>Reopen two saved answer attempts</summary>
    <p>Copy the complete attempt IDs from the lesson or Knowledge history. Opening them reads the saved private replies and their linked sources.</p>
    <fieldset className="kb-fields" disabled={!!action.busy}>
      <Explained id="knowledge.note.earlier_id">
        {control => <label>Earlier attempt ID<input {...control} maxLength={32} value={left} onChange={e => {setLeft(e.target.value); setPair([]);}} /></label>}
      </Explained>
      <Explained id="knowledge.note.later_id">
        {control => <label>Later attempt ID<input {...control} maxLength={32} value={right} onChange={e => {setRight(e.target.value); setPair([]);}} /></label>}
      </Explained>
      <button className="button" data-no-explain="view" disabled={!evidenceId(left) || !evidenceId(right) || left === right}
        onClick={() => void action.run("Opening saved private evidence", async ({signal}) => {
          const [a,b] = await Promise.all([loadReading(left, signal), loadReading(right, signal)]);
          signal.throwIfAborted();
          if (!sameSearchPolicy(a.snapshot, a.search, b.snapshot, b.search))
            throw new Error("These saved attempts use different chunking or word search settings. Open each separately in Knowledge history.");
          if (a.search.question !== b.search.question || !matchesModel(a.answer!.preview.model,b.answer!.preview.model))
            throw new Error("These attempts use a different question or model. Open each separately in Knowledge history.");
          setPair([a,b]);
        })}>Read both private attempts</button>
    </fieldset>
    <ActionStatus action={action} />
    {!!pair.length && <><Results readings={[{label:"Selected earlier attempt",reading:pair[0]!},{label:"Selected later attempt",reading:pair[1]!}]} /></>}
  </details>;
}
