import { useLayoutEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useParams } from "react-router";
import { api } from "../../../api/client";
import { ControlHelp, Explained, useExplained } from "../../../components/ControlHelp";
import { LearningFlow } from "../../../components/LearningFlow";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { Table, wallDuration } from "../Teaching";
import { answerPassageLimit, RankMovement, type RankContext } from "./RankMovement";
import { DeleteAttempt, SavedAttempts } from "./SavedAttempts";
import "./practice.css";

const endpoint = "/api/knowledge/practice";
const caseNames: Record<string, string> = {
  "follow-up": "Follow a reference to the relay", paraphrase: "Ask in different words",
  literal: "Name the exact model", "topic-switch": "Switch to another model", ambiguous: "Two possible subjects",
  missing: "Ask for a number the notes lack", empty: "Look at wording that misses",
};
const armNames: Record<string, string> = {
  question_only: "Question without passages", fused_context: "Fused passages", retrieved: "Reranked passages",
  known_support: "Reviewed supporting passage", strict_context: "Same reranked passages, stricter instruction",
  without_evidence: "Stricter instruction, no passages",
};
const verdict: Record<string, string> = {
  correct: "Correct for this question", wrong: "Wrong for this question", mixed: "The reply leaves the answer unresolved",
  abstained: "The model gave no answer", accepted_abstention: "The model said the evidence was missing",
};

type Case = { id: string; question: string; history: { role: string; content: string }[] };
type Passage = { id: string; title: string; text: string; start: number; end: number; digest: string };
type Ranked = { id: string; rank: number | null; score: number; before_rank?: number; matched_pairs?: string[] };
type Branch = { state: string; elapsed_ms?: number; no_match_reason?: string | null;
  candidates?: Record<string, { rank: number | null; score: number | null }>; error?: { message: string } };
type SearchSide = {
  query: string; branches: Record<"bm25" | "minilm", Branch>;
  fusion: { rows: Ranked[]; elapsed_ms: number } | null;
  rerank: { rows: Ranked[]; elapsed_ms: number } | null;
};
type Search = {
  case: Case; inventory: Passage[]; context_ids: string[]; context_status: string; snapshot_digest: string;
  rewrite: { original: string; resolved: string | null; status: string; subject: string | null; elapsed_ms: number };
  original: SearchSide | null; resolved: SearchSide | null;
};
type Grade = { hit_at_5?: boolean | null; recall_at_5?: number | null; known_ndcg_at_5?: number | null; mrr?: number | null };
type Grades = {
  rubric: { answer_status: string; grades: Record<string, number>; supporting_ids: string[]; expected_claim?: string | null };
  metrics: Record<string, Record<string, Grade>>;
};
type ModelArm = { name: string; state: string; reason?: string; source_map?: (Passage & { marker: number })[]; payload?: unknown };
type Preview = { digest: string; arms: ModelArm[]; settings: unknown; identity: { model: string; version: string; digest: string } };
type Reply = {
  name: string; state: string; reason?: string; output?: string; error?: string; wall_ms?: number; done_reason?: string;
  contains_supporting_input?: boolean; markers?: { valid: { marker: number; chunk_id: string }[]; unknown: number[] };
  cited_supporting_ids?: string[]; metrics?: { prompt_eval_count?: number; eval_count?: number };
  assessment?: { correctness: string; support: string; note: string };
};
type Observation = {
  search: Search; grades: Grades; answers?: { state: string; preview?: Preview; arms?: Reply[]; reason?: string };
};
type Saved = { id: string; kind: string; created_at?: string; evidence: Observation };
type Example = { recorded_on: string; observations: Observation[] };

export function PracticeScreen() {
  const { id } = useParams();
  return id ? <SavedPractice key={id} id={id} /> : <PracticeHome />;
}

function SavedPractice({ id }: { id: string }) {
  const valid = /^[a-f0-9]{32}$/.test(id);
  const [deleted, setDeleted] = useState<string | null>(null);
  const doneLine = useRef<HTMLParagraphElement>(null);
  const saved = useQuery({ queryKey: [endpoint, "saved", id], enabled: valid && !deleted,
    queryFn: ({ signal }) => api.get<Saved>(endpoint + "/saved/" + id, { signal }) });
  useLayoutEffect(() => { if (deleted) doneLine.current?.focus(); }, [deleted]);
  const record = saved.data;
  return <section className="kb-panel kb-stack">
    <Link to="/knowledge/practice">Back to the practice questions</Link>
    <h2>Saved practice attempt</h2>
    {deleted ? <p role="status" tabIndex={-1} ref={doneLine}>{deleted}</p> : <>
      {!valid && <Empty title="Unknown practice attempt" />}
      {valid && saved.isPending && <Loading label="Opening the saved attempt" />}
      {saved.isError && <ErrorState error={saved.error} retry={() => void saved.refetch()} />}
      {record && <DeleteAttempt onDeleted={setDeleted} row={{ id: record.id, kind: record.kind === "answers" ? "answers" : "search",
        case_id: record.evidence.search.case.id, question: record.evidence.search.case.question, created_at: record.created_at ?? null,
        bytes: null, damaged: false }} />}
      {record && <Reading key={record.id} observation={record.evidence} />}
    </>}
  </section>;
}

function PracticeHome() {
  const cases = useQuery({ queryKey: [endpoint], queryFn: ({ signal }) => api.get<{ cases: Case[] }>(endpoint, { signal }) });
  const [caseId, choose] = useState("follow-up");
  const [useExample, showExample] = useState(false);
  const [saved, setSaved] = useState<Saved>();
  const [preview, setPreview] = useState<Preview>();
  const example = useQuery({ queryKey: [endpoint, "example"], enabled: useExample,
    queryFn: ({ signal }) => api.get<Example>(endpoint + "/example", { signal }) });
  const client = useQueryClient();
  // Each search and answer saves an attempt: the saved list must show it.
  const listChanged = () => void client.invalidateQueries({ queryKey: [endpoint, "saved-list"] });
  const search = useMutation({ mutationFn: (case_id: string) => api.post<Saved>(endpoint + "/search", { case_id }),
    onSuccess: result => { setPreview(undefined); setSaved(result); showExample(false); listChanged(); } });
  const review = useMutation({ mutationFn: (search_id: string) => api.post<Preview>(endpoint + "/preview", { search_id }),
    onSuccess: setPreview });
  const run = useMutation({ mutationFn: (body: { search_id: string; expected_prompt_digest: string }) =>
    api.post<Saved>(endpoint + "/answer", body), onSuccess: result => { setSaved(result); setPreview(undefined); listChanged(); } });
  const busy = search.isPending || review.isPending || run.isPending;
  const chosen = cases.data?.cases.find(row => row.id === caseId);
  const observation = useExample ? example.data?.observations.find(row => row.search.case.id === caseId) : saved?.evidence;
  const error = search.error ?? review.error ?? run.error;
  return <section className="kb-panel kb-stack kb-practice">
    <div className="kb-head"><h2>Find the right note before answering</h2>
      <Link to="/guides/real-world/rag">Retrieval and answers guide</Link></div>
    <p>Help a technician check a fictional relay. See what changes when search reads the earlier subject, combines two rankings or reorders five passages.</p>
    <div className="kb-actions"><button type="button" className="button button--primary" data-no-explain="view"
      onClick={() => showExample(true)} disabled={useExample || busy}>Open recorded example</button>
      <span>Read an actual saved comparison. Opens without running a model.</span></div>
    {cases.isPending && <Loading label="Opening the practice questions" />}
    {cases.isError && <ErrorState error={cases.error} />}
    {cases.data && <Explained id="knowledge.practice.case">
      {control => <label className="kb-single-field">Practice question
        <select {...control} value={caseId} disabled={busy} onChange={event => {
          choose(event.target.value); setSaved(undefined); setPreview(undefined);
          search.reset(); review.reset(); run.reset();
        }}>
          {cases.data.cases.map(row => <option key={row.id} value={row.id}>{caseNames[row.id]}</option>)}
        </select>
      </label>}
    </Explained>}
    {chosen && <p><strong>Question</strong> {chosen.question}</p>}
    {useExample && example.isPending && <Loading label="Opening recorded ranks and replies" />}
    {example.isError && <ErrorState error={example.error} retry={() => void example.refetch()} />}
    {useExample && example.data && <p role="status"><strong>Recorded public practice</strong> · <time dateTime={example.data.recorded_on}>2 December 2026</time></p>}
    <details className="kb-details">
      <summary>Try the same exercise with local tools</summary>
      <div className="kb-stack">
        <p>Use the same example text with the installed MiniLM reader and the reviewed local Qwen model.</p>
        <div className="kb-actions"><Explained action="knowledge.practice.find">
          {control => <button {...control} type="button" className="button" disabled={busy || !chosen}
            onClick={() => search.mutate(caseId)}>Find passages</button>}
        </Explained><span>Saves actual word, vector and reordered ranks.</span></div>
        {saved?.kind === "search" && saved.evidence.search.rewrite.status !== "needs_subject" &&
          <div className="kb-actions"><Explained action="knowledge.practice.review">
            {control => <button {...control} type="button" className="button" disabled={busy}
              onClick={() => review.mutate(saved.id)}>Review model inputs</button>}
          </Explained><span>Shows the exact Qwen requests before generating.</span></div>}
        {saved && <Link to={"/knowledge/practice/saved/" + saved.id}>Reopen this saved attempt</Link>}
        {preview && saved?.kind === "search" && <>
          <Requests preview={preview} />
          <div className="kb-actions"><Explained action="knowledge.practice.compare">
            {control => <button {...control} type="button" className="button button--primary" disabled={busy}
              onClick={() => run.mutate({ search_id: saved.id, expected_prompt_digest: preview.digest })}>Compare local answers</button>}
          </Explained>
            <span>Runs the reviewed requests one at a time.</span></div>
        </>}
        {busy && <Loading label={run.isPending ? "Comparing actual local replies" : review.isPending ? "Checking the exact model inputs" : "Finding passages"} />}
        {error && <ErrorState error={error} />}
      </div>
    </details>
    <SavedAttempts />
    {observation && <Reading key={`${useExample}/${caseId}/${saved?.id ?? ""}`} observation={observation} />}
    {useExample && example.data && <CaseSet observations={example.data.observations} />}
  </section>;
}

function CaseSet({ observations }: { observations: Observation[] }) {
  const names = { bm25: "Words", minilm: "Vectors", fusion: "Fused", rerank: "Reordered" };
  return <details className="kb-details"><summary>Compare all the fixed cases</summary>
    <p>Use the resolved wording where available. Five questions have known answers. One declares no answer and one requires a subject choice.</p>
    <Table label="Fixed question set measures" headings={["Method", "Top-five hits", "Mean recall at 5", "Mean known-gain nDCG at 5", "Mean reciprocal rank"]}>
      {Object.entries(names).map(([kind, name]) => {
        const rows = observations.flatMap(row => {
          const grades = row.grades.metrics[row.search.resolved ? "resolved" : "original"];
          return grades?.[kind] ? [grades[kind]] : [];
        });
        const eligible = rows.filter(row => typeof row.hit_at_5 === "boolean");
        const average = (key: "recall_at_5" | "known_ndcg_at_5" | "mrr") => {
          const values = rows.flatMap(row => typeof row[key] === "number" ? [row[key]] : []);
          return values.length ? `${(values.reduce((sum, value) => sum + value, 0) / values.length).toFixed(3)} · ${values.length} eligible`
            : "Unavailable · 0 eligible";
        };
        return <tr key={kind}><th scope="row">{name}</th>
          <td>{eligible.filter(row => row.hit_at_5).length} of {eligible.length} eligible</td>
          <td>{average("recall_at_5")}</td><td>{average("known_ndcg_at_5")}</td><td>{average("mrr")}</td></tr>;
      })}
    </Table>
    <p>The no-answer case still returned passages. The stricter reply on that case said the number was missing. Read the recorded passage and reply to check both events.</p>
  </details>;
}

function firstSupport(rows: Ranked[] | undefined, grades: Grades) {
  return rows?.find(row => row.rank !== null && grades.rubric.supporting_ids.includes(row.id))?.rank;
}

function Reading({ observation }: { observation: Observation }) {
  const { search, grades, answers } = observation;
  const [side, setSide] = useState<"original" | "resolved">(search.resolved ? "resolved" : "original");
  const words = useExplained("knowledge.practice.words");
  const data = search[side];
  const before = firstSupport(data?.fusion?.rows, grades);
  const after = firstSupport(data?.rerank?.rows, grades);
  const recipeSide = search.resolved ? "resolved" : "original";
  const recipe = search[recipeSide];
  const rerankedRequest = answers?.preview?.arms.find(arm => arm.name === "retrieved");
  const rerankedReply = answers?.arms?.find(arm => arm.name === "retrieved");
  const supplied = rerankedReply?.state === "complete" ? rerankedRequest?.source_map?.map(source => source.id) : undefined;
  const answerIds = supplied ?? search.context_ids;
  const covered = answerIds.filter(id => grades.rubric.supporting_ids.includes(id)).length;
  const context: RankContext = side === recipeSide
    ? { kind: supplied ? "supplied" : "prepared", ids: answerIds }
    : { kind: "preview", ids: data?.rerank?.rows.slice(0, answerPassageLimit).map(row => row.id) ?? [] };
  return <div className="kb-stack">
    <LearningFlow label="Follow this question from notes to reply" steps={[
      { label: "Read the question", visual: "text", detail: search.case.question,
        why: "Every answer arm receives these same words and earlier messages." },
      { label: "Choose words for search", visual: "adjust", detail: data?.query ?? "Two subjects. The rule asks for a choice.",
        why: side === "resolved" && search.rewrite.subject ? `The earlier message identifies ${search.rewrite.subject}.`
          : data ? "This list uses the question as asked." : "The earlier message can identify the subject." },
      { label: "Combine two rankings", visual: "split", detail: `${search.inventory.length} fixed passages`,
        why: "Word matches and cosine similarities can move different passages up." },
      { label: "Reorder the shortlist", visual: "scores", detail: before && after ? `First support rank ${before} → ${after}` : "No supporting rank available.",
        why: "Matching adjacent word pairs can reorder only the five passages already found." },
      { label: "Read the actual reply", visual: "chat", detail: supplied ? `${covered} supporting passages among ${answerIds.length} sent by the reranked arm`
          : `${covered} supporting passages among ${answerIds.length} selected for the reranked arm`,
        why: "Seeing the right note gives the model evidence. The reply still needs checking." },
    ]} />
    {!!search.case.history.length && <p><strong>Earlier message</strong> {search.case.history.map(row => row.content).join(" ")}</p>}
    {!!search.resolved && <fieldset className="kb-practice-choices"><legend>Words used for search</legend>
      {(["original", "resolved"] as const).map(name => <label key={name}>
        <input type="radio" name="practice-search-words" data-explain="knowledge.practice.words" aria-describedby={words.help.describedId}
          checked={side === name} onChange={() => setSide(name)} />
        {name === "original" ? "Question as asked" : "Resolved question"}
      </label>)}
      <ControlHelp {...words.help} />
    </fieldset>}
    {data ? <Ranking search={search} data={data} grades={grades} side={side} context={context} /> : <Empty title="A subject is needed"
      hint="The earlier message names two different parts. The fixed rule produced no search or answer." />}
    {answers?.preview && recipe && <AnswerReading answers={answers} grades={grades} recipeQuery={recipe.query} />}
  </div>;
}

function score(value: number | null | undefined) {
  return typeof value === "number" ? value.toFixed(4) : "Unavailable";
}

function Ranking({ search, data, grades, side, context }: {
  search: Search; data: SearchSide; grades: Grades; side: "original" | "resolved"; context: RankContext;
}) {
  const rows = data.fusion?.rows ?? search.inventory.map(row => ({ id: row.id, rank: null, score: 0 }));
  const words = data.branches.bm25;
  const vectors = data.branches.minilm;
  const measurements = grades.metrics[side] ?? {};
  return <section className="kb-panel kb-stack">
    <h3>See the same passages change places</h3>
    <p><strong>Searched</strong> {data.query}</p>
    {words.no_match_reason && <p>Word search returned no matching passage.</p>}
    {vectors.error && <p role="status">Vector branch unavailable. {vectors.error.message}</p>}
    <RankMovement key={side} inventory={search.inventory} fused={data.fusion?.rows ?? null}
      reranked={data.rerank?.rows ?? null} supportingIds={grades.rubric.supporting_ids} context={context} />
    <Table label="Passage ranks and scores" headings={["Passage", "Word rank / BM25", "Vector rank / cosine", "Fused rank / score", "Reordered rank / pairs", "Known grade", "Reranked answer input"]}>
      {rows.map(row => {
        const note = search.inventory.find(item => item.id === row.id);
        const after = data.rerank?.rows.find(item => item.id === row.id);
        const w = words.candidates?.[row.id], v = vectors.candidates?.[row.id];
        const grade = grades.rubric.grades[row.id];
        return <tr key={row.id}>
          <th scope="row">{note?.title}</th>
          <td>{w?.rank ?? "—"} / {score(w?.score)}</td><td>{v?.rank ?? "—"} / {score(v?.score)}</td>
          <td>{row.rank ?? "—"} / {score(row.rank === null ? null : row.score)}</td><td>{after?.rank ?? "—"}{after && <> · {after.score}
            {!!after.matched_pairs?.length && <small> · {after.matched_pairs.join(", ")}</small>}</>}</td>
          <td>{grade === undefined ? "Unjudged" : `${grade} · ${grade === 2 ? "Supports" : grade === 1 ? "Related" : "Unrelated"}`}</td>
          <td>{context.ids.includes(row.id) ? (context.kind === "supplied" ? "Supplied" : context.kind === "prepared" ? "Selected" : "Would supply")
            : after ? "Below the two-passage limit" : data.rerank ? "Outside the shortlist" : "Unavailable"}</td>
        </tr>;
      })}
    </Table>
    <p>The top five keep the same members during reordering. The first two feed the answer, so a change in order can change what Qwen sees.</p>
    <details className="kb-details"><summary>Read the scores, timing and evaluation rules</summary>
      <p>Fusion adds 1 ÷ (60 + rank) for each branch that ranked a passage. The reranker counts shared adjacent word pairs within the five candidates and keeps fused order on ties. This deterministic rule shares one idea with a learned cross-encoder: it can reorder the shortlist. A cross-encoder would run its own trained network on each query and passage pair.</p>
      <p>Word search {wallDuration(words.elapsed_ms)} · MiniLM search {wallDuration(vectors.elapsed_ms)} · Fusion {wallDuration(data.fusion?.elapsed_ms)} · Reordering {wallDuration(data.rerank?.elapsed_ms)}.</p>
      <Table label="Scores for this question" headings={["Method", "Top-five hit", "Recall at 5", "Known-gain nDCG at 5", "Reciprocal rank"]}>
        {Object.entries(measurements).map(([name, m]) => <tr key={name}><th scope="row">{name}</th>
          <td>{m.hit_at_5 === null ? "Unavailable" : m.hit_at_5 ? "Hit" : "Miss"}</td>
          <td>{score(m.recall_at_5)}</td><td>{score(m.known_ndcg_at_5)}</td><td>{score(m.mrr)}</td>
        </tr>)}
      </Table>
      <p>A hit means any known supporting passage appears in the first five. Recall counts how many of all supporting passages appear, so it needs a complete set of grades.</p>
    </details>
  </section>;
}

function Requests({ preview }: { preview: Preview }) {
  return <details className="kb-details" open><summary>Exact reviewed requests</summary>
    <p>{preview.identity.model} · Ollama {preview.identity.version}</p>
    {preview.arms.map(arm => <details className="kb-details" key={arm.name}><summary>{armNames[arm.name]}</summary>
      {arm.state === "ready" ? <pre>{JSON.stringify(arm.payload, null, 2)}</pre> : <p>{arm.reason}</p>}
    </details>)}
  </details>;
}

function AnswerReading({ answers, grades, recipeQuery }: { answers: NonNullable<Observation["answers"]>; grades: Grades; recipeQuery: string }) {
  const [arm, choose] = useState("retrieved");
  const [marker, inspect] = useState<number>();
  const reply = answers.arms?.find(row => row.name === arm);
  const request = answers.preview?.arms.find(row => row.name === arm);
  return <section className="kb-panel kb-stack">
    <h3>Read the actual answer and its evidence</h3>
    <p><strong>Search words used for these saved replies</strong> <q>{recipeQuery}</q>. The wording control switches between saved rank lists.</p>
    <Explained id="knowledge.practice.arm">
      {control => <label className="kb-single-field">Passages given to Qwen
        <select {...control} value={arm} onChange={event => { choose(event.target.value); inspect(undefined); }}>
          {answers.arms?.map(row => <option key={row.name} value={row.name}>{armNames[row.name]}</option>)}
        </select>
      </label>}
    </Explained>
    <p>Try <strong>Fused passages</strong>, then <strong>Reranked passages</strong>. Check whether their sources still answer the same question.</p>
    {request?.source_map?.length ? request.source_map.map(passage => <details className="kb-details" key={passage.id}
      open={passage.marker === (marker ?? 1)} id={`rag-practice-marker-${passage.marker}`}><summary>[{passage.marker}] {passage.title}</summary>
      <p>{passage.text}</p><p>Saved characters {passage.start}–{passage.end}</p>
    </details>) : <p>This answer arm used no passages.</p>}
    {reply?.output && <div className="kb-practice-reply"><strong>Actual reply</strong><blockquote>{reply.output}</blockquote></div>}
    {reply?.state !== "complete" && <p role="status">{reply?.reason ?? reply?.error ?? "No completed reply."}</p>}
    {reply?.done_reason === "length" && <p role="status">The reply reached its output limit.</p>}
    {reply?.assessment ? <p><strong>{verdict[reply.assessment.correctness]}</strong> · {reply.assessment.note}</p>
      : reply?.state === "complete" && <p>Answer quality awaits review against the expected claim.</p>}
    {reply?.markers && <div>
      <p>Marker targets {reply.markers.valid.map(row => `[${row.marker}]`).join(", ") || "none"} ·
        Unknown markers {reply.markers.unknown.join(", ") || "none"}. A valid marker points to text. Check whether it supports the claim.</p>
      {!!reply.markers.valid.length && <div className="kb-actions">
        {reply.markers.valid.map(row => <button type="button" className="button button--small" key={row.marker} data-no-explain="selection"
          onClick={() => {
            inspect(row.marker);
            document.querySelector<HTMLElement>(`#rag-practice-marker-${row.marker} summary`)?.focus();
          }}>Read cited passage [{row.marker}]</button>)}
      </div>}
    </div>}
    <details className="kb-details"><summary>Inspect the rubric and model input</summary>
      <p>{grades.rubric.expected_claim ?? "The fixed notes do not answer this question."}</p>
      {reply?.metrics && <p>Provider-reported input {reply.metrics.prompt_eval_count ?? "unavailable"} tokens ·
        output {reply.metrics.eval_count ?? "unavailable"} tokens · lab wall time {wallDuration(reply.wall_ms)}.
        Exact internal token positions and model memory are unavailable.</p>}
      {request?.payload !== undefined && <pre>{JSON.stringify(request.payload, null, 2)}</pre>}
    </details>
  </section>;
}
