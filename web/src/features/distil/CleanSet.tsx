/**
 * Section 5: clean the data. The chosen set's funnel as a flow (one box a step, in the code's
 * order), what each step removed with its examples, the protect step's pairs (the only place a
 * held-back query's text is shown before a scoring read: it is the evidence of what was kept
 * out) and its limit, coverage, a page of kept lines, Re-run cleaning (no model call) and Save
 * as a dataset with the licence line as the server words it.
 */
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { cleanSet, distilKey, type Funnel, type Label, type Lines, linesQuery, saveDataset, type SetRecord, type Stage } from "./distilApi";
import { funnelFlow } from "./distilFlow";
import { Refusal, Status, useFocusOn } from "./parts";

/**
 * What the protect step was measured to catch, on copies planted in the 70 development queries only, as
 * `server/tests/test_distil_funnel.py` recomputes it (`test_the_protect_threshold_measured_on_planted_copies_of_development_queries`).
 * The share of one-word synonym copies it missed is not said: the hand-made synonym list it was measured on is not
 * kept, so no test can recompute it (phase 5).
 */
export const PROTECT_MEASURED = "At its three-letter threshold of 0.6 it caught every copy of the 70 development queries with one letter dropped, doubled or swapped, and every copy with a word added at either end (the lab's tests recompute both)";

export function CleanSetSection({ set, testN }: { set: SetRecord | null; testN: number }) {
  if (!set) return <Empty title="No set chosen" hint="Write a set in section 4, or choose one under Kept here." />;
  if (!set.funnel) return <p className="dl-caption">Set {set.id} has no funnel yet: it is cleaned once the teacher has written and labelled its lines.</p>;
  return <CleanedSet set={set} funnel={set.funnel} testN={testN} />;
}

function CleanedSet({ set, funnel, testN }: { set: SetRecord; funnel: Funnel; testN: number }) {
  const record = funnelFlow(set);
  return <div className="dl-stack">
    <p>
      Code cleans the teacher’s lines before any is used. Each step removes lines for a stated reason; the protect step keeps out anything close to a query held back for choosing or for the final test, so the test is not <GlossaryTerm term="Leak">leaked</GlossaryTerm> into training.
      Choose a step to see what it removed.
    </p>
    {record && <ProcessFlow label={`Set ${set.id}: its cleaning funnel`} record={record} 
      detail={node => { const chosen = funnel.stages.find(entry => entry.id === node.id); return chosen ? <StageDetail stage={chosen} /> : null; }} />}
    <Protect funnel={funnel} />
    <Certainty funnel={funnel} />
    <Coverage funnel={funnel} testN={testN} />
    <KeptLines set={set} />
    <CleanAgain set={set} funnel={funnel} />
    <SaveDataset set={set} />
  </div>;
}

function StageDetail({ stage }: { stage: Stage }) {
  return <div className="dl-stack">
    <h4>{stage.label}: {formatCount(stage.entered)} in, {formatCount(stage.left)} out</h4>
    {stage.removed.length === 0 ? <p>This step removed nothing.</p> : <ul>
      {stage.removed.map(entry => <li key={entry.reason}>
        <strong>{entry.reason}</strong>: {formatCount(entry.count)}{entry.examples.length > 0 && <>, for example {entry.examples.slice(0, 3).map(text => `“${text}”`).join(", ")}</>}
      </li>)}
    </ul>}
  </div>;
}

function Protect({ funnel }: { funnel: Funnel }) {
  const protect = funnel.stages.find(entry => entry.id === "protect");
  const pairs = protect?.removed.flatMap(entry => entry.pairs ?? []).filter((pair): pair is { text: string; protected: string; kind: "dev" | "test" | "outside"; three_grams: number; words: number } => "protected" in pair) ?? [];
  const threshold = protect?.figures.three_gram_threshold;
  return <div className="dl-part">
    <h3><GlossaryTerm term="Test-set protection">Protect the held-back queries</GlossaryTerm></h3>
    <p>
      Removed {funnel.leakage.removed}: {funnel.leakage.test} close to a test query, {funnel.leakage.dev} close to a development query, {funnel.leakage.outside} close to an outside-task string.
      A line counts as close when it shares at least {String(threshold ?? "the threshold")} of its three-letter pieces, or 0.8 of its words, with a protected query.
    </p>
    <p className="dl-warn">The step compares letters and words, not meanings. {PROTECT_MEASURED}. A line that says the same thing in other words can still get through.</p>
    {pairs.length > 0 && <TableScroll label="Lines removed as close to a held-back query">
      <table className="data-table teaching-table">
        <caption>Lines removed as close to a held-back query, with the query they were close to</caption>
        <thead><tr><th scope="col">Teacher’s line</th><th scope="col">Close to</th><th scope="col">Which</th><th scope="col">Three-letter pieces shared</th><th scope="col">Words shared</th></tr></thead>
        <tbody>{pairs.map(pair => <tr key={`${pair.text}|${pair.protected}`}>
          <td>{pair.text}</td><td>{pair.protected}</td><td>{pair.kind === "dev" ? "development" : pair.kind === "test" ? "test" : "outside"}</td>
          <td className="dl-num">{pair.three_grams.toFixed(2)}</td><td className="dl-num">{pair.words.toFixed(2)}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>}
    {funnel.closest.three_grams.length > 0 && <details className="dl-details">
      <summary>The closest lines that were kept</summary>
      <TableScroll label="The closest kept lines to a held-back query">
        <table className="data-table teaching-table">
          <caption>The kept lines closest to a held-back query, by three-letter pieces</caption>
          <thead><tr><th scope="col">Kept line</th><th scope="col">Closest held-back query</th><th scope="col">Pieces shared</th></tr></thead>
          <tbody>{funnel.closest.three_grams.map(pair => <tr key={`${pair.text}|${pair.protected}`}><td>{pair.text}</td><td>{pair.protected}</td><td className="dl-num">{pair.three_grams.toFixed(2)}</td></tr>)}</tbody>
        </table>
      </TableScroll>
    </details>}
    <p className="dl-caption">{funnel.order_note}</p>
  </div>;
}

/** How often the teacher was unsure of its label, before and after its second labelling: why soft targets may add little here. */
function Certainty({ funnel }: { funnel: Funnel }) {
  const { before, after, below } = funnel.certainty;
  const part = (entry: typeof before) => `${formatCount(entry.uncertain)} of ${formatCount(entry.readable)} readable lines`;
  return <div className="dl-part">
    <h3>How sure the teacher was</h3>
    <p>
      When the teacher labelled the lines again, {part(before)} had a top probability below {below}; of the lines kept after that step, {part(after)}.
      {" "}When nearly every label is that sure, <GlossaryTerm term="Soft targets">soft targets</GlossaryTerm> are almost the same targets as <GlossaryTerm term="Hard labels">hard labels</GlossaryTerm>.
    </p>
  </div>;
}

function Coverage({ funnel, testN }: { funnel: Funnel; testN: number }) {
  const coverage = funnel.coverage;
  const found = coverage.test_words_in_training;
  const own = coverage.own_label_name;
  return <div className="dl-part">
    <h3><GlossaryTerm term="Data coverage">Coverage</GlossaryTerm></h3>
    <p>
      {formatCount(coverage.lines)} lines with {formatCount(coverage.distinct_words)} different words.
      Of the {formatCount(found.of)} different words in the {formatCount(testN)} test queries, {formatCount(found.found)} occur somewhere in these lines (counted on words only; no query is shown).
    </p>
    <TableScroll label="Lines that contain their own label's name">
      <table className="data-table teaching-table">
        <caption>Lines that contain their own label’s name: the teacher’s kept lines against the authored test queries (counts only)</caption>
        <thead><tr><th scope="col">Label</th><th scope="col">Teacher’s kept lines</th><th scope="col">Authored test queries</th></tr></thead>
        <tbody>{Object.entries(own.training).map(([label, [k, n]]) => {
          const test = own.authored_test[label];
          return <tr key={label}><th scope="row">{label}</th><td className="dl-num">{formatCount(k)} of {formatCount(n)}</td>
            <td className="dl-num">{test ? `${formatCount(test[0])} of ${formatCount(test[1])}` : "not counted"}</td></tr>;
        })}</tbody>
      </table>
    </TableScroll>
    <TableScroll label="The commonest words for each label">
      <table className="data-table teaching-table">
        <caption>The commonest words in the lines of each label</caption>
        <thead><tr><th scope="col">Label</th><th scope="col">Words, with how many lines hold them</th></tr></thead>
        <tbody>{Object.entries(coverage.top_words).map(([label, words]) => <tr key={label}>
          <th scope="row">{label}</th><td>{words.map(([word, n]) => `${word} ${n}`).join(", ")}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
  </div>;
}

const LABELS: Label[] = ["water", "food", "power", "medical", "hazard", "contact", "other"];
const PAGE = 50;

function KeptLines({ set }: { set: SetRecord }) {
  const [split, setSplit] = useState<Lines["split"]>("train");
  const [label, setLabel] = useState<Label | "">("");
  const [offset, setOffset] = useState(0);
  const lines = useQuery({ ...linesQuery(set.id, split, label || null, offset, PAGE), placeholderData: keepPreviousData });
  return <div className="dl-part">
    <h3>The kept lines</h3>
    <div className="dl-fields">
      <Explained id="distil.lines.split">
        {control => <label><span>Which lines</span>
          <select {...control} value={split} onChange={event => { setSplit(event.target.value as Lines["split"]); setOffset(0); }}>
            <option value="train">Training</option><option value="held">Held back</option><option value="all">All kept</option>
          </select></label>}
      </Explained>
      <Explained id="distil.lines.label">
        {control => <label><span>Label</span>
          <select {...control} value={label} onChange={event => { setLabel(event.target.value as Label | ""); setOffset(0); }}>
            <option value="">Every label</option>{LABELS.map(entry => <option key={entry} value={entry}>{entry}</option>)}
          </select></label>}
      </Explained>
    </div>
    {lines.isPending ? <Loading label="Reading the kept lines" />
      : lines.isError ? <ErrorState error={lines.error} retry={() => void lines.refetch()} />
        : lines.data.total === 0 ? <p>No kept line matches.</p>
          : <>
            <TableScroll label="Kept lines">
              <table className="data-table teaching-table">
                <caption>Lines {formatCount(offset + 1)} to {formatCount(Math.min(offset + PAGE, lines.data.total))} of {formatCount(lines.data.total)}</caption>
                <thead><tr><th scope="col">Line</th><th scope="col">Teacher’s label</th><th scope="col">Written for</th><th scope="col">Style</th><th scope="col">Top probability</th></tr></thead>
                <tbody>{lines.data.lines.map((line, index) => <tr key={`${line.call}-${index}`}>
                  <td>{line.text}</td><td>{line.label}</td><td>{line.written_for ?? "not recorded"}</td><td>{line.style}</td>
                  <td className="dl-num">{line.top_p === null ? "not read" : line.top_p.toFixed(2)}</td>
                </tr>)}</tbody>
              </table>
            </TableScroll>
            <div className="dl-actions">
              <Explained action="distil.lines.previous">
                {control => <button type="button" className="button button--small" {...control} disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>Previous</button>}
              </Explained>
              <Explained action="distil.lines.next">
                {control => <button type="button" className="button button--small" {...control} disabled={offset + PAGE >= lines.data.total} onClick={() => setOffset(offset + PAGE)}>Next</button>}
              </Explained>
            </div>
          </>}
  </div>;
}

function CleanAgain({ set, funnel }: { set: SetRecord; funnel: Funnel }) {
  const client = useQueryClient();
  const [near, setNear] = useState(String(funnel.cleaning.near_threshold));
  const [filter, setFilter] = useState(funnel.cleaning.relabel_filter);
  const clean = useMutation({ mutationFn: () => cleanSet(set.id, { near_threshold: Number(near), relabel_filter: filter }),
    onSuccess: () => void client.invalidateQueries({ queryKey: distilKey }) });
  const focus = useFocusOn(clean.data ?? clean.error);
  const busy = (set.students?.length ?? 0) > 0;
  return <div className="dl-part">
    <h3>Clean it again</h3>
    <p>The same journals, cleaned again with other settings; nothing is sent to the teacher.{busy ? " A student trained on this set keeps its own copy of the lines it was trained on: cleaning again changes the set’s lines, not the student’s." : ""}</p>
    <div className="dl-fields">
      <Explained id="distil.clean.near_threshold">
        {control => <label><span>Near-duplicate threshold</span>
          <input {...control} type="number" step="0.05" min="0.3" max="1" value={near} onChange={event => setNear(event.target.value)} /></label>}
      </Explained>
      <Explained id="distil.clean.relabel_filter">
        {control => <label className="dl-check">
          <input {...control} type="checkbox" checked={filter} onChange={event => setFilter(event.target.checked)} />
          <span>Drop lines the teacher labels differently from what it wrote them for</span></label>}
      </Explained>
    </div>
    <div className="dl-actions">
      <Explained action="distil.clean.run">
        {control => <button type="button" className="button" {...control} disabled={clean.isPending} onClick={() => clean.mutate()}>{clean.isPending ? "Cleaning…" : "Re-run cleaning"}</button>}
      </Explained>
    </div>
    {clean.error ? <Refusal ref={focus} error={clean.error} />
      : clean.data && <Status ref={focus}>Cleaned again: {formatCount(clean.data.counts.train)} training lines and {formatCount(clean.data.counts.held)} held back.</Status>}
  </div>;
}

function SaveDataset({ set }: { set: SetRecord }) {
  const client = useQueryClient();
  const [form, setForm] = useState<"labelled" | "queries">("labelled");
  const save = useMutation({ mutationFn: () => saveDataset(set.id, { form }), onSuccess: () => void client.invalidateQueries({ queryKey: distilKey }) });
  const focus = useFocusOn(save.data ?? save.error);
  return <div className="dl-part">
    <h3>Save as a dataset</h3>
    <p>The training lines become a dataset in the Datasets screen, for the lab’s own training runs. The held-back lines are not included.</p>
    <div className="dl-fields">
      <Explained id="distil.dataset.form">
        {control => <label><span>Form</span>
          <select {...control} value={form} onChange={event => setForm(event.target.value as "labelled" | "queries")}>
            <option value="labelled">Query, then its label</option><option value="queries">Queries only</option>
          </select></label>}
      </Explained>
    </div>
    <div className="dl-actions">
      <Explained action="distil.dataset.save">
        {control => <button type="button" className="button" {...control} disabled={save.isPending || set.state !== "complete"} onClick={() => save.mutate()}>{save.isPending ? "Saving…" : "Save as a dataset"}</button>}
      </Explained>
    </div>
    {save.error ? <Refusal ref={focus} error={save.error} />
      : save.data && <Status ref={focus}><span>Saved “{save.data.saved.name}”: {formatCount(save.data.saved.lines)} lines.</span></Status>}
    {(save.data ? [save.data.saved] : set.datasets ?? []).slice(-1).map(saved => <p key={saved.dataset_id} className="dl-caption">{saved.licence.words}</p>)}
  </div>;
}
