import { useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { formatBytes } from "../../components/format";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router";
import { api } from "../../api/client";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { LearningFlow } from "../../components/LearningFlow";
import { TableScroll } from "../../components/TableScroll";
import type { Grade } from "./api";
import { GradeLabel } from "./Grades";
import { MacOnly, useNotMac } from "../../components/MacOnly";

type Corpus = "outpost" | "authored" | "hybrid";
type Metric = { numerator: number; denominator: number; rate: number | null };
type Arm = {
  coverage: { candidate_pairs: number; judged_pairs: number; complete_queries: number };
  metrics: Record<string, Metric>;
  pattern?: { eligible_patterns: number; ndcg_at_5: Metric };
  policy?: { unanchored_floor: number };
  resources?: { p50_ms: number; p95_ms: number; cold_original_ms: number[]; warm_observations: number;
    index_bytes: number; model_bytes: number; build_ms: number };
};
type Collection = {
  questions: { id: string; text: string }[];
  arms: Record<string, Arm>;
  comparisons: { before: string; after: string; changes: Record<string, { wins: number; ties: number; losses: number }> }[];
};
type Overview = {
  revision: string | null; configured: boolean; collections: Partial<Record<Corpus, Collection>>;
  index?: { entities: number; chunks: number };
  recorded_on?: string;
};
type Rank = {
  rank: number; id: string; grade: Grade | null; text: string; score: number; sources?: string[]; why?: string | null;
  passage?: { chunkId: number | null; heading: string | null; segments: { text: string; hit: boolean }[] } | null;
};
type Reading = {
  ranking: Rank[]; judged_count: number; candidate_count?: number; vector_width?: number;
  original?: string; scored?: string; followed?: boolean;
  metrics: { ndcg_at_5: number | null; success_at_3: boolean | null };
};
type Detail = { arms: Record<string, Reading> };

const endpoint = "/api/embeddings/development";
const queryKey = ["embeddings", "development"] as const;
const corpora: Record<Corpus, string> = {
  outpost: "Outpost documentation passages", authored: "Authored teaching passages", hybrid: "Outpost hybrid fixture",
};
const names: Record<string, string> = {
  "scratch-initial": "Scratch initial weights", "scratch-step-24": "Scratch after 24 updates",
  "base-pytorch": "Untouched MiniLM, PyTorch", "tuned-pytorch": "Tuned MiniLM, PyTorch",
  "tuned-onnx-fp32": "Tuned MiniLM, float ONNX", "shipping-q8": "Shipped quantised MiniLM",
  "tuned-onnx-per-channel-q8": "Tuned per-channel quantised MiniLM",
  shipping: "Shipped quantised MiniLM", tuned: "Tuned per-channel quantised MiniLM",
};

function metric(value: Metric | undefined, countHits = false) {
  if (!value || value.rate === null) return "Unavailable (0 eligible)";
  return countHits ? `${value.numerator} of ${value.denominator} eligible`
    : `${(100 * value.rate).toFixed(1)}% · ${value.denominator} eligible`;
}

export function DevelopmentEvaluation() {
  const notMac = useNotMac();
  const client = useQueryClient();
  const overview = useQuery({ queryKey, queryFn: ({ signal }) => api.get<Overview>(endpoint, { signal }) });
  const [recorded, showRecorded] = useState(false);
  const example = useQuery({
    queryKey: [...queryKey, "example"], enabled: recorded,
    queryFn: ({ signal }) => api.get<Overview>(endpoint + "/example", { signal }),
  });
  const rerun = useMutation({
    mutationFn: () => api.post<Overview>(endpoint + "/rerun"),
    onSuccess: result => {
      client.setQueryData(queryKey, result);
      showRecorded(false);
    },
  });
  const [corpus, setCorpus] = useState<Corpus>("outpost");
  const opened = recorded ? example : overview;
  const revision = opened.data?.revision;
  const collection = opened.data?.collections[corpus];
  return <section className="corpus-panel minilm-panel" aria-labelledby="development-title">
    <h2 id="development-title">Compare retrieval on fixed development questions</h2>
    <p>Pick a question to see what matched, how it was ranked and what its grade did to the score.</p>
    <div>
      <button type="button" data-no-explain="view" onClick={() => showRecorded(true)} disabled={recorded && (example.isPending || example.isSuccess)}>
        Open recorded example
      </button>
      <p>Follow actual saved results on public fixture texts. Opens without loading either model.</p>
      {recorded && overview.data?.revision && <button type="button" data-no-explain="view" onClick={() => showRecorded(false)}>Open my saved comparison</button>}
    </div>
    {opened.isPending && <Loading label={recorded ? "Opening the recorded example" : "Loading saved development comparisons"} />}
    {recorded && example.isError && <ErrorState error={example.error} retry={() => void example.refetch()} />}
    {overview.isError && <ErrorState error={overview.error} retry={() => void overview.refetch()} />}
    {overview.isSuccess && !overview.data.revision && !recorded && <Empty title="No local development comparison"
      hint="Configure the pinned local materials to run this exercise." />}
    {overview.isSuccess && (overview.data.configured
      ? <div>
        <Explained action="embeddings.development.rerun">{control => <button {...control} type="button" disabled={rerun.isPending} onClick={() => rerun.mutate()}>Rerun the frozen comparison</button>}</Explained>
        <ul><li>Rebuild two disposable indexes and measure the same saved questions.</li>
          <li>The existing report stays open while the new measurements run.</li></ul>
      </div>
      : notMac ? <MacOnly feature="Rerunning this comparison" why="the rerun runs under macOS’s sandbox-exec, which keeps it offline. The saved comparison below still opens." />
      : <p>Running your own comparison requires the pinned local tools. <Link to="/guides/embedding-training#compare-retrieval-on-fixed-development-questions">Open the encoder training guide</Link></p>)}
    {rerun.isPending && <Loading label="Measuring the frozen encoder and hybrid fixtures" />}
    {rerun.isError && <ErrorState error={rerun.error} />}
    {rerun.isSuccess && <p role="status">Saved a new development comparison.</p>}
    {opened.isSuccess && revision && <>
      {recorded && <p className="development-recorded" role="status">
        <strong>Recorded development example</strong> · <time dateTime={opened.data.recorded_on}>26 December 2026</time>
        <br />An earlier measurement on fixed public fixtures.
      </p>}
      <Explained id="embeddings.development.corpus">{control => <fieldset className="development-corpora">
        <legend>Measured corpus</legend>
        {(Object.keys(corpora) as Corpus[]).map(id => <label key={id}>
          <input {...control} type="radio" name="development-corpus" checked={corpus === id} onChange={() => setCorpus(id)} />
          {corpora[id]}
        </label>)}
      </fieldset>}</Explained>
      {collection && <DevelopmentRanks key={`${revision}/${corpus}/${recorded}`} corpus={corpus} revision={revision} recorded={recorded} collection={collection} index={opened.data.index} />}
    </>}
  </section>;
}

function DevelopmentRanks({ corpus, revision, collection, index, recorded }: {
  corpus: Corpus; revision: string; collection: Collection; index: Overview["index"]; recorded: boolean;
}) {
  const hybrid = corpus === "hybrid";
  const [selected, choose] = useState(collection.questions[0]?.id ?? "");
  const options = Object.entries(collection.arms);
  const [arm, chooseArm] = useState(hybrid ? "shipping" : "base-pytorch");
  const details = useQuery({
    queryKey: [...queryKey, revision, corpus, selected, recorded],
    enabled: Boolean(selected),
    queryFn: ({ signal }) => api.get<Detail>(endpoint + "/question?" + new URLSearchParams({ corpus, query_id: selected, revision, recorded: String(recorded) }), { signal }),
  });
  const current = details.data?.arms[arm];
  return <div className="minilm-rank-controls">
    {hybrid
      ? <p>Both searches used {index?.entities} library items and {index?.chunks} indexed passages. The shipped model’s meaning-only floor was 0.46, and the tuned model’s was 0. These results compare Outpost’s actual policies, including word matches, spelling and regrouping.</p>
      : <p>Every arm scored the full fixed passage inventory by cosine. For declared no-answer questions, every encoder used the same raw cosine floor of 0.46. Scores near that floor can behave differently across models.</p>}
    {corpus === "outpost" && <p>The documentation grades were derived from headings and reviewed passage selections. They cover only part of the inventory.</p>}
    <Explained id="embeddings.development.query">{control => <label>Development query <select {...control} value={selected} onChange={event => choose(event.target.value)}>
      {collection.questions.map(row => <option key={row.id} value={row.id}>{row.text}</option>)}
    </select></label>}</Explained>
    <Explained id="embeddings.development.arm">{control => <label>Show ranks for <select {...control} value={arm} onChange={event => chooseArm(event.target.value)}>
      {options.map(([id]) => <option key={id} value={id}>{names[id]}</option>)}
    </select></label>}</Explained>
    {details.isPending && <Loading label="Opening saved ranks" />}
    {details.isError && <ErrorState error={details.error} retry={() => void details.refetch()} />}
    {current && <QuestionReading reading={current} hybrid={hybrid}
      question={collection.questions.find(row => row.id === selected)?.text ?? ""} />}
    <details open><summary>Compare the scores across all questions</summary>
    <p>Known-gain nDCG@5 gives more weight to known useful results near the top. An unjudged result can still be useful.</p>
    <TableScroll label="Development metrics by arm"><table className="data-table">
      <thead><tr><th scope="col">Arm</th><th scope="col">Judged pairs</th><th scope="col">Known-gain nDCG@5</th>
        <th scope="col">Known-match success@3</th><th scope="col">Recall@5</th><th scope="col">No-answer false positives</th>
        {hybrid && <th scope="col">CLI pattern nDCG@5</th>}</tr></thead>
      <tbody>{options.map(([id, measured]) => {
        return <tr key={id}><th scope="row">{names[id]}</th><td>{measured.coverage.judged_pairs} of {measured.coverage.candidate_pairs}</td>
          <td>{metric(measured.metrics.ndcg_at_5)}</td><td>{metric(measured.metrics.success_at_3, true)}</td><td>{metric(measured.metrics.recall_at_5)}</td>
          <td>{metric(measured.metrics.no_answer_false_positive, true)}</td>
          {hybrid && <td>{metric(measured.pattern?.ndcg_at_5)} of {measured.pattern?.eligible_patterns} pattern queries</td>}</tr>;
      })}</tbody>
    </table></TableScroll>
    {hybrid && <p>The CLI pattern score grades what each arm returned and only counts questions with a positive returned ideal. Each arm can have a different denominator.</p>}
    {hybrid && <details><summary>Read the timing and storage measurements</summary><p>These times describe repeat runs on one device. The first searches started new model workers after both indexes had been built.</p><TableScroll label="Hybrid measurements on the same device"><table className="data-table">
      <thead><tr><th scope="col">Arm</th><th scope="col">Warm p50</th><th scope="col">Warm p95</th>
        <th scope="col">Cold first searches</th><th scope="col">Warm observations</th><th scope="col">Index build</th>
        <th scope="col">Model and tokeniser</th><th scope="col">Index database</th></tr></thead>
      <tbody>{options.map(([id, measured]) => measured.resources && <tr key={id}>
        <th scope="row">{names[id]}</th><td className="data-table__num">{measured.resources.p50_ms.toFixed(1)} ms</td>
        <td className="data-table__num">{measured.resources.p95_ms.toFixed(1)} ms</td>
        <td className="data-table__num">{measured.resources.cold_original_ms.map(value => value.toFixed(1)).join(", ")} ms</td>
        <td className="data-table__num">{measured.resources.warm_observations}</td><td className="data-table__num">{(measured.resources.build_ms / 1000).toFixed(2)} s</td>
        <td className="data-table__num">{formatBytes(measured.resources.model_bytes, { unit: "MB", digits: 2 })}</td>
        <td className="data-table__num">{formatBytes(measured.resources.index_bytes, { unit: "MB", digits: 2 })}</td>
      </tr>)}</tbody>
    </table></TableScroll></details>}
    {!!collection.comparisons.length && <TableScroll label="Paired changes in known-gain nDCG at 5"><table className="data-table">
      <thead><tr><th scope="col">Before</th><th scope="col">After</th><th scope="col">Wins</th>
        <th scope="col">Ties</th><th scope="col">Losses</th><th scope="col">Eligible questions</th></tr></thead>
      <tbody>{collection.comparisons.map(({ before, after, changes }) => {
        const change = changes.ndcg_at_5;
        return change && <tr key={before + "/" + after}><td>{names[before]}</td><td>{names[after]}</td>
          <td className="data-table__num">{change.wins}</td><td className="data-table__num">{change.ties}</td><td className="data-table__num">{change.losses}</td>
          <td className="data-table__num">{change.wins + change.ties + change.losses}</td></tr>;
      })}</tbody>
    </table></TableScroll>}
    </details>
  </div>;
}


function discountedGain(row: Rank) {
  if (row.grade === null || row.rank > 5) return null;
  return (2 ** row.grade - 1) / Math.log2(row.rank + 1);
}

function QuestionReading({ reading, hybrid, question }: { reading: Reading; hybrid: boolean; question: string }) {
  const first = reading.ranking[0];
  const ndcg = reading.metrics.ndcg_at_5;
  const hit = reading.metrics.success_at_3;
  return <div className="development-reading">
    {reading.followed && <p>Original search “{reading.original}”. The scored search follows the spelling offer “{reading.scored}”.</p>}
    <LearningFlow label="Follow this question from text to score" steps={[
      { label: "Question and passages", detail: reading.scored ?? question, visual: "text",
        why: hybrid ? "Outpost searched the same indexed library in both arms." : "Each encoder saw the same question and passage text." },
      { label: hybrid ? "Match words and meaning" : "Compare the search vectors", visual: "scores",
        detail: hybrid ? (first?.why ?? (first ? "The route recorded its available match signals." : "No result returned.")) : `Compare all ${reading.vector_width} coordinates by cosine.`,
        why: hybrid ? "The returned route score combines available signals and grouping." : "Cosine orders passages by the direction of their vectors." },
      { label: "Check rank and grade", visual: "compare",
        detail: first ? `Rank ${first.rank} · ${first.grade === null ? "unjudged" : `grade ${first.grade}`} · score ${first.score.toFixed(3)}` : "No result returned.",
        why: "The grade says how useful the known result is for this question." },
      { label: "Read the effect", visual: "record",
        detail: ndcg === null ? "No eligible known-gain score for this question." : `Known-gain nDCG@5 ${ndcg.toFixed(3)}`,
        why: hit === null ? "Known-match success needs a grade of at least 2 in the fixed inventory."
          : hit ? "A known useful result reached the first three." : "No known useful result reached the first three." },
    ]} />
    <p>{reading.judged_count} judged {hybrid ? "library items" : `of ${reading.candidate_count} passages`} for this question.</p>
    {reading.ranking.length
      ? <TableScroll label="Saved ranks for the selected query"><table className="data-table">
        <thead><tr><th scope="col">Rank</th><th scope="col">{hybrid ? "Library item and shown passage" : "Passage"}</th>
          <th scope="col">{hybrid ? "Route score" : "Cosine"}</th><th scope="col">Grade</th><th scope="col">Known gain at this rank</th></tr></thead>
        <tbody>{reading.ranking.map(row => <tr key={row.id}>
          <td className="data-table__num">{row.rank}</td><td className="corpus-table__text">{row.text}
            {row.why && <small className="development-result-why">{row.why}</small>}
            {row.sources && <small className="development-result-why">
              {row.sources.map(source => source === "keyword" ? "Words" : source === "semantic" ? "Meaning" : source).join(" + ")}
            </small>}
            {row.passage && <details><summary>Read the shown passage</summary>
              {row.passage.heading && <strong>{row.passage.heading}</strong>}
              <p>{row.passage.segments.map((segment, i) => segment.hit ? <mark key={i}>{segment.text}</mark> : segment.text)}</p>
            </details>}
          </td><td className="data-table__num">{row.score.toFixed(4)}</td><td>{row.grade === null ? "Unjudged" : <GradeLabel grade={row.grade} />}</td>
          <td>{discountedGain(row)?.toFixed(3) ?? (row.rank > 5 ? "Outside first five" : "Unknown")}</td>
        </tr>)}</tbody>
      </table></TableScroll>
      : <Empty title="This arm returned no result" />}
    <details><summary>How the grade changes the score</summary>
      <p>The first five positions add discounted gain. Grade g contributes (2ᵍ − 1) ÷ log₂(rank + 1).
        The best possible order of the fixed grades supplies the denominator.
        Unjudged rows add zero known gain and remain unjudged.</p>
      {hybrid && <p>Outpost reports the final route score, the signals it used and the shown passage. Separate word and vector scores before fusion are unavailable in these saved responses.</p>}
      <p>Switch arms on the same question to compare its passages, ranks and known gain.</p>
    </details>
  </div>;
}
