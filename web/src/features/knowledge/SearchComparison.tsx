import { AskFirst } from "../../components/AskFirst";
import { useQueries, useQuery } from "@tanstack/react-query";
import { useId, useState } from "react";
import { Link } from "react-router";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { evidenceQuery, knowledgePath } from "./api";
import { Projection } from "./Projection";
import { number, retrievalTitle, short, Table } from "./Teaching";
import type { Chunk, Level, SearchReceipt, Snapshot } from "./types";

const methods = ["bm25", "scratch_encoder", "base_minilm"] as const;
const rowsPerPage = 10;
type Grade = "" | "0" | "1" | "2";
const gradeLabels: Record<Grade, string> = { "": "Unknown", "0": "Unrelated", "1": "Related", "2": "Supports the answer" };

function containsSamePassages(receipt: SearchReceipt, snapshot: Snapshot) {
  const ids = new Set(receipt.candidates.map(candidate => candidate.chunk_id));
  return ids.size === snapshot.chunks.length && snapshot.chunks.every(chunk => ids.has(chunk.id));
}

function mismatch(receipts: SearchReceipt[], snapshot: Snapshot) {
  const [first, ...others] = receipts;
  if (!first || receipts.length !== methods.length || !methods.every(kind => receipts.some(item => item.retrieval.kind === kind)))
    return "Choose one saved receipt for each of the three methods.";
  if (first.snapshot_id !== snapshot.id || first.snapshot_digest !== snapshot.digest ||
      others.some(item => item.snapshot_id !== first.snapshot_id || item.snapshot_digest !== first.snapshot_digest))
    return "These searches have different document snapshots. Repeat them against the same saved snapshot.";
  if (others.some(item => item.question !== first.question))
    return "These searches have different questions. Repeat them with the exact same question.";
  if (others.some(item => item.top_k !== first.top_k))
    return "These searches have different top-k values. Repeat them with the same number of top passages.";
  if (receipts.some(item => item.candidate_count !== snapshot.chunks.length ||
      item.candidates.length !== snapshot.chunks.length || !containsSamePassages(item, snapshot)))
    return "These searches did not retain the same passage inventory.";
  return null;
}

export function SearchComparison({ ids, level }: { ids: string[]; level: Level }) {
  const responses = useQueries({ queries: ids.map(id => evidenceQuery("searches", id)) });
  const receipts = responses.flatMap(response => response.data ? [response.data] : []);
  const snapshot = useQuery(evidenceQuery("snapshots", receipts[0]?.snapshot_id ?? ""));
  const failure = responses.find(item => item.isError) ?? (snapshot.isError ? snapshot : undefined);
  if (failure) return <ErrorState error={failure.error} retry={() => void failure.refetch()} />;
  if (!snapshot.data || responses.some(item => item.isPending)) return <Loading label="Opening saved searches" />;
  const reason = mismatch(receipts, snapshot.data);
  if (reason) return <Empty title="These searches cannot be compared" hint={reason} />;
  const ordered = receipts.slice().sort((a, b) => methods.indexOf(a.retrieval.kind) - methods.indexOf(b.retrieval.kind));
  return <RankReview receipts={ordered} chunks={snapshot.data.chunks} level={level} />;
}

function RankReview({ receipts, chunks, level }: { receipts: SearchReceipt[]; chunks: Chunk[]; level: Level }) {
  const title = useId();
  const grading = useExplained("knowledge.compare.grade");
  const [grades, setGrades] = useState<Record<string, Grade>>({});
  const [holdback, setHoldback] = useState(false);
  const [revealed, reveal] = useState(false);
  // Revealing is one-way (grades made after seeing ranks are no longer blind), so it asks first.
  const [asking, setAsking] = useState(false);
  const [page, setPage] = useState(0);
  const [selected, setSelected] = useState<string>();
  const judged = chunks.filter(chunk => grades[chunk.id]);
  const relevant = judged.filter(chunk => grades[chunk.id] === "2");
  const first = receipts[0]!;
  const visible = chunks.slice(page * rowsPerPage, (page + 1) * rowsPerPage);
  const active = chunks.find(chunk => chunk.id === selected);
  return <section className="kb-stack" aria-labelledby={title}>
    <h3 id={title}>Compare retrieval methods</h3>
    <p className="kb-wrap"><strong>Question</strong> {first.question}</p>
    <p>Same snapshot <code>{short(first.snapshot_id)}</code> · Same {chunks.length} passages · Same top-k {first.top_k}</p>
    <p className="section__note">The scoring methods and their saved settings vary. Comparing saved search results runs no models. Choose an answer model separately.</p>
    <Table label="Saved scoring inputs" headings={["Search method", "Settings used"]}>
      {receipts.map(({ id, retrieval }) => <tr key={id}>
        <th scope="row">{retrievalTitle[retrieval.kind]}</th>
        <td className="kb-wrap">{retrieval.kind === "scratch_encoder" ? <>
          Run <code>{retrieval.run_id}</code> · saved step {retrieval.step} · revision <code>{retrieval.revision}</code>
          {" · "}{retrieval.dimensions} coordinates · {retrieval.context}-character prefix
        </> : retrieval.kind === "base_minilm" ? <>
          <code>{retrieval.repository}</code> · revision <code>{retrieval.revision}</code>
          {" · "}{retrieval.dimensions} coordinates · <code>{retrieval.policy}</code>
        </> : <>Word policy <code>{retrieval.normalisation_version}</code> · k₁ {retrieval.k1} · b {retrieval.b}</>}</td>
      </tr>)}
    </Table>
    <p className="section__note">For a held-back question, choose it before tuning search. Read the passages and grade which ones support an answer before revealing the ranks. Grades stay in this comparison while it is open. Your grades are not saved anywhere: closing or clearing this comparison loses them.</p>
    {!revealed && <>
      <Explained id="knowledge.compare.holdback">
        {control => <label className="kb-check"><input {...control} type="checkbox" checked={holdback} onChange={event => setHoldback(event.target.checked)} />
          Question was held back before choosing search settings
        </label>}
      </Explained>
      <p className="section__note">This box records what you say about the question; the page cannot check it. Ticking it changes only the title of the evaluation table, not its counts.</p>
      <ControlHelp {...grading.help} />
      <span hidden id={`${title}-grade`}>Relevance for this passage</span>
      <Table label="Author relevance grades" headings={["Saved passage", "Grade"]}>
        {visible.map(chunk => <tr key={chunk.id}>
          <th scope="row" id={`${title}-${chunk.id}`}><code id={`${title}-${chunk.id}-name`}>{short(chunk.id)}</code><p className="kb-wrap">{chunk.text}</p></th>
          <td><select aria-labelledby={`${title}-grade ${title}-${chunk.id}-name`} data-explain="knowledge.compare.grade"
            aria-describedby={`${grading.help.describedId} ${title}-${chunk.id}`} value={grades[chunk.id] ?? ""}
            onChange={event => setGrades(old => ({ ...old, [chunk.id]: event.target.value as Grade }))}>
            {(["", "0", "1", "2"] as const).map(value => <option key={value} value={value}>{gradeLabels[value]}</option>)}
          </select></td>
        </tr>)}
      </Table>
      <Explained action="knowledge.compare.reveal">
        {control => <button {...control} type="button" className="button" onClick={() => setAsking(true)}>Reveal ranks and evaluate</button>}
      </Explained>
      {asking && <AskFirst title="Reveal the ranks?" onKeep={() => setAsking(false)}
        confirm={<Explained action="knowledge.compare.reveal_confirm">{control => <button {...control} type="button" className="button"
          onClick={() => { setAsking(false); reveal(true); }}>Reveal the ranks</button>}</Explained>}>
        <p>You have graded {judged.length} of {chunks.length} passages. Once the ranks are shown, the grading table closes and cannot be opened again in this review, because grades given after seeing the ranks would no longer be blind.</p>
        <p>Passages you have not graded count as unjudged.</p>
      </AskFirst>}
    </>}
    <p>{judged.length} of {chunks.length} passages judged · {chunks.length - judged.length} unknown · {relevant.length} known to support the answer</p>
    {revealed && <>
      <Table label={holdback ? "Held-back question evaluation" : "Relevance review"} headings={["Method", "Known supporting in top-k", "Known related in top-k", "Known unrelated in top-k", "Unjudged in top-k"]}>
        {receipts.map(receipt => {
          const top = receipt.selected_chunk_ids;
          return <tr key={receipt.id}>
            <th scope="row"><Link to={knowledgePath("searches", receipt.id)}>{retrievalTitle[receipt.retrieval.kind]}</Link></th>
            <td>{top.filter(id => grades[id] === "2").length} of {relevant.length} known supporting</td>
            <td>{top.filter(id => grades[id] === "1").length}</td>
            <td>{top.filter(id => grades[id] === "0").length}</td>
            <td>{top.filter(id => !grades[id]).length} of {top.length} selected</td>
          </tr>;
        })}
      </Table>
      <p className="section__note">Unknown passages may support the answer. These counts describe the grades you entered for one question and the ranked passages the methods selected.</p>
      <Table label="Ranks by stable passage ID" headings={["Saved passage", "Relevance", ...methods.map(method => retrievalTitle[method])]}>
        {visible.map(chunk => <tr key={chunk.id} data-selected={chunk.id === selected}>
          <th scope="row"><button type="button" className="button button--small" aria-pressed={chunk.id === selected} data-no-explain="selection"
            onClick={() => setSelected(chunk.id)}>Inspect {short(chunk.id)}</button><p className="kb-wrap">{chunk.text}</p></th>
          <td>{gradeLabels[grades[chunk.id] ?? ""]}</td>
          {receipts.map(receipt => {
            const row = receipt.candidates.find(candidate => candidate.chunk_id === chunk.id);
            return <td key={receipt.id}>{row?.rank == null ? "Unranked" : `Rank ${row.rank}`}
              {level !== "Beginner" && row?.score != null && <small>Score {number(row.score)}</small>}
              {receipt.selected_chunk_ids.includes(chunk.id) && <small>Selected</small>}</td>;
          })}
        </tr>)}
      </Table>
      {active && <p className="section__note">Passage <code>{active.id}</code> · Saved record <code>{short(active.record_id)}</code> · Characters {active.start}–{active.end}</p>}
      {receipts.filter(receipt => receipt.retrieval.kind !== "bm25").map(receipt => <details className="kb-details" key={receipt.id}>
        <summary>{retrievalTitle[receipt.retrieval.kind]} passage map</summary>
        <p className="section__note">This map is fitted in its own vector space. Compare the shared passage IDs and their ranks across methods.</p>
        <Projection projection={receipt.projection} space={receipt.projection_space} candidates={receipt.candidates}
          inspected={selected} chosen={receipt.selected_chunk_ids} level={level} onInspect={id => {
            setSelected(id);
            setPage(Math.floor(Math.max(0, chunks.findIndex(chunk => chunk.id === id)) / rowsPerPage));
          }} />
      </details>)}
    </>}
    {chunks.length > rowsPerPage && <div className="kb-actions">
      <button type="button" className="button button--small" data-no-explain="paging" disabled={!page} onClick={() => setPage(page - 1)}>Previous comparison passages</button>
      <span>{page * rowsPerPage + 1}–{Math.min(chunks.length, (page + 1) * rowsPerPage)} of {chunks.length}</span>
      <button type="button" className="button button--small" data-no-explain="paging" disabled={(page + 1) * rowsPerPage >= chunks.length}
        onClick={() => setPage(page + 1)}>Next comparison passages</button>
    </div>}
  </section>;
}
