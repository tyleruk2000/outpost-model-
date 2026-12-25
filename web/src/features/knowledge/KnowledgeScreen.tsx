import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Link, Route, Routes, useLocation, useNavigate, useParams, useSearchParams } from "react-router";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { ChangedNoteLesson } from "./changedNote/ChangedNoteLesson";
import { PracticeScreen } from "./practice/PracticeScreen";
import { StepsLesson } from "../thinking/StepsLesson";
import { ThinkingLesson } from "../thinking/ThinkingLesson";
import { LearnLookupLesson } from "../learnLookup/LearnLookupLesson";
import { Answers } from "./Answers";
import { activeJob, catalogueKey, encoderHandoff, evidenceId, evidenceQuery, knowledgePath, promptSearch, workQuery } from "./api";
import { Context } from "./Context";
import { EvidenceActions, History } from "./History";
import { Preparation } from "./Preparation";
import { Retrieval, type SearchSetup } from "./Retrieval";
import { guide, modelTitle, RetrievalTitle, stages, Teaching, type Stage } from "./Teaching";
import type { Collection, Comparison, JobStatus, Level, Model, SearchReceipt } from "./types";
import { useWork, WorkPage, WorkStatus } from "./Work";
import "./knowledge.css";
import { shortId } from "../../components/recordNames";

export function KnowledgeScreen() {
  return <Page title="Knowledge-base lab" lede="Answer a question using your documents. Retrieval-augmented generation (RAG) finds relevant passages and includes them in the model’s input. See what changes when the same model gets those passages."
    actions={<><Link className="button button--small" to="/knowledge/practice">Try RAG patterns</Link><Link className="button button--small" to="/knowledge/changed-note">Change a note experiment</Link><Link className="button button--small" to="/knowledge/thinking">Thinking on and off</Link><Link className="button button--small" to="/knowledge/learn-or-look-up">Learn or look up</Link><Link className="button button--small" to={guide}>Knowledge-base guide</Link></>}>
    <div className="kb-stack kb-workspace">
      <Routes>
        <Route index element={<Workspace keepInAddress />} />
        <Route path="changed-note" element={<ChangedNoteLesson />} />
        <Route path="practice" element={<PracticeScreen />} />
        <Route path="thinking" element={<ThinkingLesson />} />
        <Route path="thinking/steps" element={<StepsLesson />} />
        <Route path="learn-or-look-up" element={<LearnLookupLesson />} />
        <Route path="practice/saved/:id" element={<PracticeScreen />} />
        <Route path="snapshots/:id" element={<Saved collection="snapshots" />} />
        <Route path="searches/:id" element={<Saved collection="searches" />} />
        <Route path="comparisons/:id" element={<Saved collection="comparisons" />} />
        <Route path="work/:id" element={<SavedWork />} />
        <Route path="*" element={<Empty title="Unknown knowledge-base page" action={<Link to="/knowledge">Open knowledge-base lab</Link>} />} />
      </Routes>
    </div>
  </Page>;
}

/** The line saying what a deletion removed; it takes focus when it appears. */
function DeletedLine({ words }: { words: string }) {
  const line = useRef<HTMLParagraphElement>(null);
  useLayoutEffect(() => { line.current?.focus(); }, [words]);
  return <p className="note" role="status" tabIndex={-1} ref={line}>{words}</p>;
}

function SavedWork() {
  const { id = "" } = useParams();
  return <WorkPage key={id} id={id} />;
}

function Saved({ collection }: { collection: Collection }) {
  const { id = "" } = useParams();
  const query = useQuery(evidenceQuery(collection, id));
  const comparison = collection === "comparisons" ? query.data as Comparison | undefined : undefined;
  const search = useQuery(evidenceQuery("searches", comparison?.search_id ?? ""));
  if (!evidenceId(id)) return <Empty title="Unknown saved evidence" action={<Link to="/knowledge">Open knowledge-base lab</Link>} />;
  if (query.isPending) return <Loading label="Opening saved evidence" />;
  if (query.isError) return <div className="kb-stack">
    <ErrorState error={query.error} retry={() => void query.refetch()} />
    <EvidenceActions collection={collection} id={id} privateCopy />
    <Link to="/knowledge">Back to the knowledge-base lab</Link>
  </div>;
  if (comparison && search.isPending) return <Loading label="Opening saved inputs" />;
  const initialSearch = collection === "searches" ? query.data as SearchReceipt : search.data;
  const snapshotId = collection === "snapshots" ? id : initialSearch?.snapshot_id ?? comparison?.snapshot_id;
  return <Workspace key={id} initialSnapshot={snapshotId} initialSearch={initialSearch} initialComparison={comparison}
    initialStage={collection === "comparisons" ? 3 : collection === "searches" ? 1 : 0} keepInAddress />;
}

const initialSetup = (search?: SearchReceipt): SearchSetup => ({
  question: search?.question ?? "", retrieval: search ? promptSearch(search) : { kind: "bm25" },
  topK: String(search?.top_k ?? 3), encoderPrivate: search?.retrieval.kind === "scratch_encoder" && search.retrieval.private,
});
const matchesSearch = (search: SearchReceipt, setup: SearchSetup) => search.question === setup.question &&
  search.top_k === Number(setup.topK) && JSON.stringify(promptSearch(search)) === JSON.stringify(setup.retrieval);

function Workspace({ initialSnapshot, initialSearch, initialComparison, initialStage = 0, keepInAddress = false }: {
  /** The chosen snapshot is kept as `?snapshot=` so a reload or a link reopens it: on the lab's own page always,
   * on a saved-evidence page when it is not the snapshot that evidence was made from. */
  keepInAddress?: boolean;
  initialSnapshot?: string | undefined; initialSearch?: SearchReceipt | undefined;
  initialComparison?: Comparison | undefined; initialStage?: Stage;
}) {
  const navigate = useNavigate();
  const location = useLocation();
  const [params, setParams] = useSearchParams();
  const [handoff] = useState(() => initialSearch ? undefined : encoderHandoff(params));
  // What the last deletion removed: the copy that held the question is gone, so this line
  // says what went and takes focus (also after leaving a deleted copy's own address).
  const [deleted, setDeleted] = useState<string | null>(() => (location.state as { deleted?: string } | null)?.deleted ?? null);
  const [setup, writeSetup] = useState(() => handoff ? { ...initialSetup(), retrieval: null } : initialSetup(initialSearch));
  const client = useQueryClient();
  const [stage, selectStage] = useState<Stage>(initialStage);
  const [visited, setVisited] = useState<Stage[]>([initialStage]);
  const [level, selectLevel] = useState<Level>("Beginner");

  const [model, setModel] = useState<Model | null>(initialComparison?.preview.model ?? null);
  const [snapshotId, setSnapshot] = useState(() =>
    (keepInAddress && evidenceId(params.get("snapshot") ?? "") ? params.get("snapshot")! : initialSnapshot ?? ""));
  const [searchId, setSearch] = useState(initialSearch?.id ?? "");
  const [comparisonId, setComparison] = useState(initialComparison?.id ?? "");
  const [chosen, setChosen] = useState<{ search: string; ids: string[] } | null>(initialComparison?.preview.mode === "with_without" && initialSearch
    ? { search: initialSearch.id, ids: initialComparison.preview.selected_chunk_ids } : null);
  const [inspected, setInspected] = useState("");
  const passageHeading = useRef<HTMLHeadingElement>(null);
  const [focusPassage, setFocusPassage] = useState(false);
  const [revision, setRevision] = useState(0);
  const [answerRevision, setAnswerRevision] = useState(0);
  const submittedRevision = useRef(0);
  const [preparationJob, setPreparationJob] = useState<JobStatus>();
  const [jobId, setJob] = useState("");
  const [jobPending, setPending] = useState(false);
  const finished = useRef("");
  const snapshot = useQuery(evidenceQuery("snapshots", snapshotId));
  const search = useQuery(evidenceQuery("searches", searchId));
  const comparison = useQuery(evidenceQuery("comparisons", comparisonId));
  const searchSnapshot = useQuery(evidenceQuery("snapshots", search.data?.snapshot_id ?? ""));
  const work = useWork(jobId);
  const busy = jobPending || activeJob(work.query.data);
  const preparationTimeInSnapshot = stage === 0 && preparationJob?.id === jobId && preparationJob.result_id === snapshot.data?.id;
  const current = !!search.data && search.data.snapshot_id === snapshotId && matchesSearch(search.data, setup);
  const confirmed = chosen?.search === searchId ? chosen.ids : search.data?.selected_chunk_ids ?? [];
  const invalidate = () => setRevision(value => value + 1);
  const goTo = (next: Stage) => {
    selectStage(next);
    setVisited(old => old.includes(next) ? old : [...old, next]);
  };
  const inspect = (id: string) => { setInspected(id); setFocusPassage(true); goTo(1); };
  const onSetup = (next: SearchSetup) => { writeSetup(next); invalidate(); };
  const onJob = (job: JobStatus) => {
    client.setQueryData(workQuery(job.id).queryKey, job);
    setJob(job.id);
    setPending(true);
    if (job.kind === "compare") { submittedRevision.current = revision; goTo(3); }
  };

  useEffect(() => {
    const job = work.query.data;
    if (!job || activeJob(job) || finished.current === job.id) return;
    finished.current = job.id;
    setPending(false);
    if (!job.result_id) return;
    if (job.kind === "prepare") {
      setPreparationJob(job);
      setSnapshot(job.result_id);
      setRevision(value => value + 1);
    } else if (job.kind === "search") {
      setSearch(job.result_id);
      setInspected("");
      setRevision(value => value + 1);
    } else {
      setComparison(job.result_id);
      setAnswerRevision(submittedRevision.current);
    }
    void client.invalidateQueries({ queryKey: catalogueKey });
    void client.invalidateQueries({ queryKey: ["storage"] });
  }, [client, work.query.data]);

  useEffect(() => {
    // A saved page's own snapshot needs no parameter: its address already names it.
    const wanted = snapshotId === initialSnapshot ? "" : snapshotId;
    if (!keepInAddress || (params.get("snapshot") ?? "") === wanted) return;
    setParams(old => {
      const next = new URLSearchParams(old);
      if (wanted) next.set("snapshot", wanted); else next.delete("snapshot");
      return next;
    }, { replace: true });
  }, [keepInAddress, initialSnapshot, params, setParams, snapshotId]);

  useEffect(() => {
    if (stage === 1 && focusPassage && passageHeading.current) {
      passageHeading.current.focus();
      setFocusPassage(false);
    }
  }, [stage, focusPassage, searchSnapshot.data]);

  const onDeleted = (collection: Collection, id: string, words: string) => {
    if (collection === "snapshots") { setSnapshot(""); setPreparationJob(undefined); setSearch(""); setComparison(""); }
    if (collection === "searches") { setSearch(""); setComparison(""); }
    if (collection === "comparisons") setComparison("");
    invalidate();
    // Leaving the deleted copy's own address opens the lab's page afresh, and that page draws
    // the line from the navigation's state. Drawing it here too would put it on screen twice,
    // one after the other, and the first would lose focus when this page goes.
    if (location.pathname === knowledgePath(collection, id)) navigate("/knowledge", { replace: true, state: { deleted: words } });
    else setDeleted(words);
  };
  const actions = (collection: Collection, item: { id: string; private: boolean }) => <EvidenceActions collection={collection}
    key={item.id} id={item.id} privateCopy={item.private} onDeleted={words => onDeleted(collection, item.id, words)} />;

  return <>
    <nav className="kb-stages" aria-label="Knowledge-base stages">
      {stages.map((item, i) => <button key={item.name} type="button" className="kb-stage" data-no-explain="navigation"
        aria-label={`${item.name} stage`} aria-current={stage === i ? "step" : undefined}
        onClick={() => goTo(i as Stage)}>
        <span className="kb-step" aria-hidden="true">{i + 1}</span><span>{item.name}</span>
      </button>)}
    </nav>
    <dl className="kb-status" aria-label="Current experiment setup">
      <div><dt>Documents</dt><dd>{snapshot.data?.dataset.name ?? "Choose documents"}</dd></div>
      <div><dt>Search</dt><dd>{setup.retrieval ? <RetrievalTitle kind={setup.retrieval.kind} /> : "Choose or pin a method"}</dd></div>
      <div><dt>Answer model</dt><dd>{model ? modelTitle(model) : "Choose a model"}</dd></div>
    </dl>
    {handoff && <p className="note">Opened from Embeddings with encoder run {shortId(handoff.run_id, "run")} at saved step {handoff.step} chosen under Find passages.
      {" "}{snapshot.data ? "Pin the encoder there." : "Prepare a document snapshot first, then pin the encoder there."}</p>}
    {deleted && <DeletedLine words={deleted} />}
    <Teaching stage={stage} level={level} onLevel={selectLevel} />
    {jobId && <WorkStatus work={work} showDuration={!preparationTimeInSnapshot} />}
    {snapshot.isError && <ErrorState error={snapshot.error} retry={() => void snapshot.refetch()} />}
    {search.isError && <ErrorState error={search.error} retry={() => void search.refetch()} />}
    {comparison.isError && <ErrorState error={comparison.error} retry={() => void comparison.refetch()} />}
    {visited.includes(0) && <div hidden={stage !== 0} className="kb-stack">
      <Preparation snapshot={snapshot.data} preparationJob={preparationJob} waiting={snapshot.isLoading} level={level} busy={busy} onJob={onJob} />
      {snapshot.data && <div className="kb-panel">
        <div className="kb-actions"><button type="button" className="button button--primary" data-no-explain="navigation" onClick={() => goTo(1)}>Continue to search</button>
          <Link to={knowledgePath("snapshots", snapshot.data.id)}>Link to this snapshot</Link></div>
        {actions("snapshots", snapshot.data)}
      </div>}
    </div>}
    {visited.includes(1) && <div hidden={stage !== 1} className="kb-stack">
      {searchSnapshot.isError && <ErrorState error={searchSnapshot.error} retry={() => void searchSnapshot.refetch()} />}
      <Retrieval initialEncoder={handoff} snapshot={snapshot.data} evidenceSnapshot={searchSnapshot.data} search={search.data} setup={setup}
        current={current} busy={busy} waiting={search.isLoading || searchSnapshot.isLoading} level={level}
        onSetup={onSetup} chosen={confirmed} inspected={inspected} passageHeading={passageHeading} onInspect={setInspected}
        onChoose={ids => { setChosen({ search: searchId, ids }); invalidate(); }} onJob={onJob} onInput={() => goTo(2)} />
      {search.data && <div className="kb-panel">{actions("searches", search.data)}
        <Link to={knowledgePath("searches", search.data.id)}>Link to this saved search</Link></div>}
    </div>}
    {visited.includes(2) && <div hidden={stage !== 2} className="kb-stack">
      <Context search={search.data} snapshot={snapshot.data} current={current} level={level} chosen={confirmed}
        inspected={inspected} onInspect={inspect} model={model} onModel={setModel} onInputsChanged={invalidate} initial={initialComparison?.preview} busy={busy} onJob={onJob} revision={revision} />
    </div>}
    {visited.includes(3) && <div hidden={stage !== 3} className="kb-stack">
      {comparison.data && (revision !== answerRevision || !current || comparison.data.search_id !== searchId || activeJob(work.query.data) || comparison.data.preview.model.kind !== model?.kind) && <p className="note">This saved answer keeps its original inputs. The current controls may describe another attempt.</p>}
      <Answers comparison={comparison.data} currentSearch={searchId} waiting={comparison.isLoading} level={level} onInspect={inspect}
        actions={comparison.data && <>
          <div className="kb-actions"><button type="button" className="button" data-no-explain="navigation" onClick={() => goTo(2)}>Try another answer model</button>
            <Link to={knowledgePath("comparisons", comparison.data.id)}>Link to this saved attempt</Link></div>
          {actions("comparisons", comparison.data)}
        </>} />
    </div>}
    <History initialComparison={initialComparison?.id} level={level} focusOnOpen={location.hash === "#saved-evidence"} />
  </>;
}
