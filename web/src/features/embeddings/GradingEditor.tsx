import { useQuery, useQueryClient } from "@tanstack/react-query";
import { type KeyboardEvent, useCallback, useContext, useEffect, useId, useRef, useState, useLayoutEffect } from "react";
import { ApiError } from "../../api/client";
import { Link, UNSAFE_DataRouterContext, useBlocker } from "react-router";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { formatTime } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import {
  corpusApi, volatileReads, type Detail, type DraftQuestion, type Grade, type GradingCheck, type GradingDraft,
  type GradingPassage, type GradingSaved, type GradingWorkspace, type Split,
} from "./api";
import { trainEncoderPath } from "./evidenceLinks";
import { passageTitle, splitNames } from "./Passages";

/** Each grade's visible name; the same words as the read-only grades view and the corpus guide. */
export const gradeChoices = [
  [0, "0 · Irrelevant"], [1, "1 · Related"], [2, "2 · Part of an answer"], [3, "3 · Direct answer"],
] as const;
const AUTOSAVE_MS = 600;
const lesson = "/guides/embedding-training#5-give-the-model-a-training-question-with-useful-alternatives";
const lossLesson = "/guides/embedding-training#6-turn-scores-into-a-penalty-then-change-the-weights";

type Undo = { kind: "grade"; question: string; passage: string; before: Grade | undefined } | { kind: "add"; question: string };
type SaveState = "saved" | "pending" | "saving" | "error";

export function GradingEditor({ bundle }: { bundle: Detail }) {
  const [acknowledged, setAcknowledged] = useState(!bundle.private);
  const heading = useRef<HTMLHeadingElement>(null);
  const workspace = useQuery({
    ...volatileReads, queryKey: ["embedding-grading", bundle.bundle_id],
    queryFn: ({ signal }) => corpusApi.grading(bundle.bundle_id, bundle.private, signal),
    enabled: acknowledged,
  });
  return <section className="corpus-panel corpus-stack grading" aria-labelledby="grading-heading">
    <h2 id="grading-heading" ref={heading} tabIndex={-1}>Grade passages in the browser</h2>
    <p>A <GlossaryTerm term="relevance grade">relevance judgement</GlossaryTerm> is your grade for one question and one passage: does this passage help answer it? Grades on a scale like 0 to 3 are called <GlossaryTerm term="Graded relevance">graded relevance</GlossaryTerm>, and search evaluations keep them in a file of <GlossaryTerm term="Qrels">qrels</GlossaryTerm>. An embedding model for search learns from them: the passages you call answers become the scores it should raise for that question, and the passages you call unrelated become the scores it should lower.</p>
    {!acknowledged && <Explained id="embeddings.grading.private_ack">{control => <label className="corpus-check">
      <input {...control} type="checkbox" checked={acknowledged} onChange={event => { setAcknowledged(event.target.checked); heading.current?.focus(); }} />
      Show my private passages in full on this screen.
    </label>}</Explained>}
    {acknowledged && workspace.isPending && <Loading label="Opening the passages and grades" />}
    {acknowledged && workspace.isError && <ErrorState error={workspace.error} retry={() => void workspace.refetch()} />}
    {workspace.isSuccess && (workspace.data.passages.length
      ? <Workspace key={workspace.dataUpdatedAt} data={workspace.data} />
      : <Empty title="This corpus has no passages to grade" hint="Prepare a corpus from Markdown or text files first." />)}
  </section>;
}

function newId() {
  return `draft-${Date.now().toString(36)}-${Math.floor(Math.random() * 1e6).toString(36)}`;
}

function Workspace({ data }: { data: GradingWorkspace }) {
  const client = useQueryClient();
  const [draft, setDraft] = useState<GradingDraft>(data.draft);
  const [check, setCheck] = useState<GradingCheck>(data);
  const [savedAt, setSavedAt] = useState<string | null>(data.saved_at);
  const [state, setState] = useState<SaveState>("saved");
  const [saveError, setSaveError] = useState<unknown>(null);
  const [history, setHistory] = useState<Undo[]>([]);
  const [current, setCurrentIndex] = useState(0);
  const [moved, setMoved] = useState(false);
  // A question chosen by the person brings its passages into view with the focus on one.
  const setCurrent = (index: number) => { setMoved(true); setCurrentIndex(index); };
  const [published, setPublished] = useState<GradingSaved | null>(null);
  const [publishError, setPublishError] = useState<unknown>(null);
  const [publishing, setPublishing] = useState(false);
  const [asking, setAsking] = useState(false);
  const version = useRef(0);
  const latest = useRef(draft);
  latest.current = draft;
  // One draft request at a time, each naming the revision the last one returned, so the
  // server can refuse a write from a tab that has not seen newer work.
  const revision = useRef(data.revision);
  const inFlight = useRef(false);

  const bundleId = data.bundle_id;
  const persist = useCallback((value: GradingDraft, at: number) => {
    if (inFlight.current) return; // The reply sends the newest draft.
    inFlight.current = true;
    setState("saving");
    corpusApi.saveDraft(bundleId, value, revision.current).then(reply => {
      inFlight.current = false;
      revision.current = reply.revision;
      setCheck(reply);
      setSavedAt(reply.saved_at);
      setSaveError(null);
      if (at === version.current) setState("saved");
      else persist(latest.current, version.current);
    }, error => {
      inFlight.current = false;
      setSaveError(error);
      setState("error");
    });
  }, [bundleId]);

  useEffect(() => {
    if (state !== "pending") return;
    const at = version.current;
    const timer = window.setTimeout(() => persist(draft, at), AUTOSAVE_MS);
    return () => window.clearTimeout(timer);
  }, [draft, state, persist]);

  const unsaved = state !== "saved";
  useEffect(() => {
    if (!unsaved) return;
    const warn = (event: BeforeUnloadEvent) => { event.preventDefault(); };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [unsaved]);

  function change(next: GradingDraft, undo: Undo) {
    version.current += 1;
    setDraft(next);
    setHistory(items => [...items.slice(-499), undo]);
    setPublished(null);
    setPublishError(null);
    setState("pending");
  }

  function setGrade(question: string, passage: string, grade: Grade | undefined) {
    const item = draft.questions.find(q => q.id === question);
    if (!item || item.grades[passage] === grade) return;
    const grades = { ...item.grades };
    if (grade === undefined) delete grades[passage];
    else grades[passage] = grade;
    change({ ...draft, questions: draft.questions.map(q => q.id === question ? { ...q, grades } : q) },
      { kind: "grade", question, passage, before: item.grades[passage] });
  }

  const [focusPassage, setFocusPassage] = useState<string | null>(null);
  function undo() {
    const last = history.at(-1);
    if (!last) return;
    version.current += 1;
    setHistory(history.slice(0, -1));
    setState("pending");
    if (last.kind === "add") {
      const questions = draft.questions.filter(q => q.id !== last.question);
      setDraft({ ...draft, questions });
      setCurrentIndex(Math.max(0, Math.min(current, questions.length - 1)));
      return;
    }
    setDraft({ ...draft, questions: draft.questions.map(q => {
      if (q.id !== last.question) return q;
      const grades = { ...q.grades };
      if (last.before === undefined) delete grades[last.passage];
      else grades[last.passage] = last.before;
      return { ...q, grades };
    }) });
    setCurrent(Math.max(0, draft.questions.findIndex(q => q.id === last.question)));
    setFocusPassage(last.passage);
  }

  function addQuestion(text: string, family: string) {
    const id = newId();
    change({ ...draft, questions: [...draft.questions, { id, text, family_id: family, grades: {} }] }, { kind: "add", question: id });
    setCurrent(draft.questions.length);
  }

  function saveVersion() {
    setPublishing(true);
    setPublishError(null);
    corpusApi.saveVersion(bundleId, draft).then(reply => {
      revision.current = reply.revision;
      setPublished(reply);
      setHistory([]);
      void client.invalidateQueries({ queryKey: ["embedding-catalogue"] });
    }, setPublishError).finally(() => setPublishing(false));
  }

  function discardDraft() {
    void corpusApi.discardDraft(bundleId, revision.current).then(() => client.invalidateQueries({ queryKey: ["embedding-grading", bundleId] }),
      setPublishError);
  }

  const question = draft.questions[current];
  const ready = check.readiness.trainer;
  const changed = check.changes.added.length + check.changes.changed.length;
  const saveHelp = useExplained("embeddings.grading.save", "action");

  const dataRouter = useContext(UNSAFE_DataRouterContext);
  return <div className="corpus-stack">
    {dataRouter && <LeaveGuard when={unsaved} />}
    <div className="grading-status corpus-stack" aria-live="polite">
      <p role="status">{state === "saved" ? (savedAt ? `Draft saved on this computer at ${formatTime(savedAt)}.` : "No changes yet. Every grade you set is kept as a draft on this computer.")
        : state === "error" ? "Your last change is not saved yet." : "Saving your draft…"}</p>
      {state === "error" && <ErrorState error={saveError} retry={changedElsewhere(saveError)
        ? () => void client.invalidateQueries({ queryKey: ["embedding-grading", bundleId] })
        : () => persist(draft, version.current)} />}
    </div>

    <div className="grading-layout">
      <div className="grading-main corpus-stack">
    <AddQuestion families={data.families} add={addQuestion} />

    {!draft.questions.length
      ? <Empty title="No questions yet" hint="Add a question above, then grade the passages for it." />
      : question && <QuestionView key={question.id} question={question} index={current} count={draft.questions.length}
        questions={draft.questions} move={setCurrent} data={data} check={check}
        setGrade={(passage, grade) => setGrade(question.id, passage, grade)} undo={undo} canUndo={history.length > 0}
        focusPassage={focusPassage} focused={() => setFocusPassage(null)} autoFocus={moved} />}

      </div>
      <aside className="grading-side corpus-stack" aria-label="Progress and saving">
    <Summary check={check} questions={draft.questions} jump={id => setCurrent(draft.questions.findIndex(q => q.id === id))} />

    <div className="corpus-eligibility corpus-stack">
      <h3>What the trainer would get</h3>
      <p>{ready.ready_questions} of {ready.training_questions} training {ready.training_questions === 1 ? "question is" : "questions are"} usable: {ready.positives} known {ready.positives === 1 ? "answer" : "answers"} and {ready.negatives} unrelated {ready.negatives === 1 ? "passage" : "passages"}, so {ready.pairs} question–passage {ready.pairs === 1 ? "pair" : "pairs"}.</p>
      <p className="corpus-muted">Counted by the lab's server with the trainer's own rule (<code>corpus.py _eligible</code>), on the draft as last saved.</p>
      <details>
        <summary>Which grades count</summary>
        <p className="corpus-muted">The lab's server counted these with the same rule the trainer uses (<code>corpus.py _eligible</code>), on the draft as last saved. A training question needs at least one answer from its own family and at least one passage graded 0 from another Train family. A grade 0 does not count when its family holds a passage you graded 2 or 3, when the two families are flagged as near matches, or when its text nearly copies an answer.</p>
      <p className="corpus-muted">A passage that shares words with the question but does not answer it is called a <GlossaryTerm term="Hard negative">hard negative</GlossaryTerm>; the Dense Passage Retrieval study found that adding such passages improved its search results. Grading them 0 here gives the trainer that kind of comparison.</p>
      <p className="corpus-muted">The lab has not measured how many grades are enough. Training needs at least one usable question; each held-back question is one more check, and a check on a handful of questions says little.</p>
      </details>
    </div>

    <div className="corpus-stack grading-save">
      <h3>Save as a new version</h3>
      <p>Saving checks every question and grade with the corpus's own rules and writes a new version. The version you started from stays exactly as it is, so a model already trained on it still points at the grades it learned from.</p>
      {published ? <Published result={published} /> : <>
      <ChangeList changes={check.changes} />
      {check.problem && <p role="alert"><strong>{check.problem.message}</strong> {check.problem.hint}</p>}
      <div className="corpus-actions">
        <button type="button" className="button button--primary" data-action="embeddings.grading.save" aria-describedby={saveHelp.control["aria-describedby"]}
          disabled={publishing || unsaved || !changed || !!check.problem} onClick={saveVersion}>{publishing ? "Saving…" : "Save as a new version"}</button>
        {data.has_draft || history.length ? <button type="button" className="button" data-no-explain="disclosure" aria-expanded={asking} onClick={() => setAsking(!asking)}>Discard draft</button> : null}
      </div>
      <ControlHelp {...saveHelp.help} />
      {asking && <div className="corpus-stack corpus-export-consent">
        <p>Discarding removes the draft and returns to the grades saved in this version.</p>
        <Explained action="embeddings.grading.discard">{control => <button {...control} type="button" className="button" onClick={discardDraft}>Discard the draft</button>}</Explained>
      </div>}
      {publishError !== null && <ErrorState error={publishError} />}
      </>}
    </div>
      </aside>
    </div>
  </div>;
}

/** Another tab saved newer work: retrying would be refused again, so the retry reloads. */
function changedElsewhere(error: unknown) {
  return error instanceof ApiError && error.code === "grading_draft_changed";
}

function LeaveGuard({ when }: { when: boolean }) {
  const blocker = useBlocker(when);
  const stay = useRef<HTMLButtonElement>(null);
  useLayoutEffect(() => { if (blocker.state === "blocked") stay.current?.focus(); }, [blocker.state]);
  if (blocker.state !== "blocked") return null;
  // Staying only closes this question and keeps the page; nothing is saved or removed.
  const stayHere = () => blocker.reset();
  return <div role="alertdialog" aria-labelledby="grading-leave" className="corpus-panel corpus-stack grading-leave">
    <p id="grading-leave"><strong>Your last change is not saved yet.</strong> Stay a moment while the draft is saved, or leave and lose that change.</p>
    <div className="corpus-actions">
      <button ref={stay} type="button" className="button button--primary" data-no-explain="navigation" onClick={stayHere}>Stay</button>
      <button type="button" className="button" data-no-explain="navigation" onClick={() => blocker.proceed()}>Leave anyway</button>
    </div>
  </div>;
}

const splitOrder: Split[] = ["train", "validation", "final"];
const parts = ["3", "2", "1", "0", "ungraded"] as const;
const partNames = { "3": "3 · Direct answer", "2": "2 · Part of an answer", "1": "1 · Related", "0": "0 · Irrelevant", ungraded: "Ungraded" };

function Summary({ check, questions, jump }: { check: GradingCheck; questions: DraftQuestion[]; jump: (id: string) => void }) {
  const rows = splitOrder.filter(split => check.summary.splits[split].questions > 0);
  const caption = useId();
  const missing = questions.filter(q => check.summary.without_positive.includes(q.id));
  if (!rows.length) return null;
  const width = 300;
  return <figure className="corpus-stack grading-summary" aria-labelledby={caption}>
    <figcaption id={caption}><strong>Your grades so far</strong>, per split. Each bar holds every question–passage pair of that split's questions; the grey part is what you have not graded yet. Counts come from the draft the server last saved.</figcaption>
    <svg viewBox={`0 0 ${width} ${rows.length * 28}`} role="img" aria-label="Grades per split, as in the table below" className="grading-bars">
      {rows.map((split, row) => {
        const counts = check.summary.splits[split];
        const total = parts.reduce((sum, part) => sum + counts[part], 0) || 1;
        let x = 0;
        return <g key={split} transform={`translate(0 ${row * 28})`}>
          {parts.map(part => {
            const w = (counts[part] / total) * width;
            const rect = <rect key={part} x={x} y={4} width={w} height={18} data-part={part} />;
            x += w;
            return rect;
          })}
        </g>;
      })}
    </svg>
    <div className="grading-table-wrap">
      <table className="data-table grading-table">
        <thead><tr><th scope="col">Grade</th>{rows.map(split => <th key={split} scope="col">{splitNames[split]}</th>)}</tr></thead>
        <tbody>
          <tr><th scope="row">Questions</th>{rows.map(split => <td key={split}>{check.summary.splits[split].questions}</td>)}</tr>
          {parts.map(part => <tr key={part}><th scope="row"><span className="grading-key" data-part={part} aria-hidden="true" /> {partNames[part]}</th>
            {rows.map(split => <td key={split}>{check.summary.splits[split][part]}</td>)}</tr>)}
        </tbody>
      </table>
    </div>
    {missing.length > 0 && <div className="corpus-stack">
      <p>{missing.length} {missing.length === 1 ? "question has" : "questions have"} no passage graded 2 or 3 yet:</p>
      <ul className="corpus-list grading-missing">{missing.map(q => <li key={q.id}>
        <button type="button" className="corpus-title-button" data-no-explain="navigation" onClick={() => jump(q.id)}>{q.text}</button>
      </li>)}</ul>
    </div>}
  </figure>;
}

function AddQuestion({ families, add }: { families: GradingWorkspace["families"]; add: (text: string, family: string) => void }) {
  const [text, setText] = useState("");
  const [family, setFamily] = useState(families.find(f => f.split === "train")?.id ?? families[0]?.id ?? "");
  const split = families.find(f => f.id === family)?.split;
  const addHelp = useExplained("embeddings.grading.add", "action");
  return <details className="corpus-stack grading-add">
    <summary>Add a question</summary>
    <p>Write a question someone would really ask of these documents. Its family decides its split: a Train question can teach the model; a Validation or Final question is <GlossaryTerm term="Held-back question">held back</GlossaryTerm>, graded only against passages of its own split and never used in training, so a later check is not marked on questions the model practised on.</p>
    <form className="corpus-stack" onSubmit={event => {
      event.preventDefault();
      if (text.trim() && family) { add(text.trim(), family); setText(""); }
    }}>
      <Explained id="embeddings.grading.new_text">{control => <label>New question
        <textarea {...control} value={text} rows={2} onChange={event => setText(event.target.value)} />
      </label>}</Explained>
      <Explained id="embeddings.grading.new_family">{control => <label>Family
        <select {...control} value={family} onChange={event => setFamily(event.target.value)}>
          {families.map(f => <option key={f.id} value={f.id}>{f.id} · {splitNames[f.split]}</option>)}
        </select>
      </label>}</Explained>
      {split && <p className="corpus-muted">{split === "train" ? "A training example." : `Held back: graded against ${splitNames[split]} passages only.`}</p>}
      <div>
        <button type="submit" className="button" data-action="embeddings.grading.add" aria-describedby={addHelp.control["aria-describedby"]} disabled={!text.trim()}>Add question</button>
        <ControlHelp {...addHelp.help} />
      </div>
    </form>
  </details>;
}

function roleFor(grade: Grade | undefined, id: string, row: GradingCheck["readiness"]["questions"][number] | undefined, heldBack: boolean) {
  if (heldBack) return "Not used in training: this question is held back to check the model later.";
  if (row?.positive_ids.includes(id)) return "In training: a known answer. Its share of the score is raised, which pulls this passage and the question closer together.";
  if (row?.negative_ids.includes(id)) return "In training: an unrelated passage. Its share of the score is lowered, which pushes it and the question apart.";
  if (row?.zero_not_usable_ids.includes(id)) return "Not used: graded 0, but its family holds an answer or is flagged as a near match, or its text nearly copies an answer.";
  if (grade === 3 || grade === 2) return "Not used as a known answer: answers must come from the question's own family. Its family can then supply no unrelated passages for this question.";
  if (grade === 1) return "Not used: a related passage is neither an answer nor unrelated.";
  return "Not used: an ungraded passage is unknown, never assumed unrelated.";
}

function QuestionView({ question, index, count, questions, move, data, check, setGrade, undo, canUndo, focusPassage, focused, autoFocus }: {
  question: DraftQuestion; index: number; count: number; questions: DraftQuestion[]; move: (index: number) => void;
  data: GradingWorkspace; check: GradingCheck; setGrade: (passage: string, grade: Grade | undefined) => void;
  undo: () => void; canUndo: boolean; focusPassage: string | null; focused: () => void; autoFocus: boolean;
}) {
  const family = data.families.find(f => f.id === question.family_id);
  const split = family?.split ?? "train";
  const saved = data.saved_questions.find(q => q.id === question.id);
  const inventory = saved?.inventory ?? "split";
  const candidates = data.passages.filter(p => inventory === "all" || p.split === split);
  // The question's own family first: the only place its known answers can come from.
  const ordered = [...candidates.filter(p => p.family_id === question.family_id), ...candidates.filter(p => p.family_id !== question.family_id)];
  const serverId = check.id_map[question.id] ?? question.id;
  const row = check.readiness.questions.find(r => r.id === serverId);
  const heldBack = split !== "train";
  const graded = ordered.filter(p => question.grades[p.id] !== undefined).length;
  const [active, setActive] = useState(() => Math.max(0, ordered.findIndex(p => question.grades[p.id] === undefined)));
  const cards = useRef<(HTMLLIElement | null)[]>([]);
  const gradeHelp = useExplained("embeddings.grading.grade");
  const undoHelp = useExplained("embeddings.grading.undo", "action");
  const heading = useId();

  function focusAt(at: number) {
    const next = Math.max(0, Math.min(ordered.length - 1, at));
    setActive(next);
    const card = cards.current[next];
    card?.focus({ preventScroll: true });
    card?.scrollIntoView?.({ block: "nearest" });
  }
  useLayoutEffect(() => {
    if (autoFocus) focusAt(active);
    // Only when this question opens.
  }, []);
  useLayoutEffect(() => {
    if (!focusPassage) return;
    const at = ordered.findIndex(p => p.id === focusPassage);
    if (at >= 0) focusAt(at);
    focused();
  });

  function onKey(event: KeyboardEvent<HTMLUListElement>) {
    const target = event.target as HTMLElement;
    if (target.closest("input, textarea, select")) return;
    const key = event.key;
    const passage = ordered[active];
    if ((event.metaKey || event.ctrlKey) && key.toLowerCase() === "z") { event.preventDefault(); undo(); return; }
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    if (key === "ArrowDown" || key === "j") { event.preventDefault(); focusAt(active + 1); }
    else if (key === "ArrowUp" || key === "k") { event.preventDefault(); focusAt(active - 1); }
    else if (key === "Home") { event.preventDefault(); focusAt(0); }
    else if (key === "End") { event.preventDefault(); focusAt(ordered.length - 1); }
    else if (/^[0-3]$/.test(key) && passage) {
      event.preventDefault();
      setGrade(passage.id, Number(key) as Grade);
      focusAt(active + 1);
    } else if ((key === "Backspace" || key === "Delete") && passage) { event.preventDefault(); setGrade(passage.id, undefined); }
    else if (key === "u") { event.preventDefault(); undo(); }
    else if (key === "]") { event.preventDefault(); move(Math.min(count - 1, index + 1)); }
    else if (key === "[") { event.preventDefault(); move(Math.max(0, index - 1)); }
  }

  const status = row?.status;
  return <section className="corpus-question corpus-stack" aria-labelledby={heading}>
    <Explained id="embeddings.grading.question">{control => <label className="grading-question-select">Question
      <select {...control} value={question.id} onChange={event => move(questions.findIndex(q => q.id === event.target.value))}>
        {questions.map((q, at) => <option key={q.id} value={q.id}>{at + 1}. {q.text}</option>)}
      </select>
    </label>}</Explained>
    <div className="corpus-actions">
      <button type="button" className="button" data-no-explain="navigation" disabled={index === 0} onClick={() => move(index - 1)}>Previous question</button>
      <button type="button" className="button" data-no-explain="navigation" disabled={index >= count - 1} onClick={() => move(index + 1)}>Next question</button>
      <button type="button" className="button" data-action="embeddings.grading.undo" aria-describedby={undoHelp.control["aria-describedby"]} disabled={!canUndo} onClick={undo}>Undo</button>
    </div>
    <ControlHelp {...undoHelp.help} />
    <h3 id={heading}>{question.text}</h3>
    <p className="corpus-muted">Question {index + 1} of {count} · {question.family_id} · {splitNames[split]} · {heldBack ? "Held back for evaluation" : "Training example"} · {graded} of {ordered.length} passages graded, {ordered.length - graded} to go</p>
    <p role="status" className="grading-question-status">{status === "ready" ? `Ready for training: ${row!.positive_ids.length} known ${row!.positive_ids.length === 1 ? "answer" : "answers"} and ${row!.negative_ids.length} unrelated ${row!.negative_ids.length === 1 ? "passage" : "passages"}.`
      : status === "needs_answer" ? "Not ready for training yet: grade a passage from this question's own family 2 or 3."
      : status === "needs_unrelated" ? "Not ready for training yet: grade 0 a passage from another Train family that holds no answer."
      : status === "held_back" ? "Held back: these grades will measure search later and never change the model's weights."
      : status === "not_training" ? "Kept as an evaluation question; training does not use it." : "Waiting for the server to check this question."}</p>
    <div className="corpus-stack grading-teach">
      <p><strong>What your grade does in training.</strong> The lab's trainer compares the question with its known answers and its unrelated passages at once. Its <GlossaryTerm term="Contrastive loss">contrastive loss</GlossaryTerm> is small when the answers take most of the score. Each update moves the weights so answers score higher (pulled closer) and unrelated passages lower (pushed apart). Related and ungraded passages take no part. <Link to={lesson}>See how a question's choices are built</Link> and <Link to={lossLesson}>how the penalty is calculated</Link>.</p>
      <p className="corpus-muted">Keys: Up and Down (or J and K) move between passages, 0 to 3 grade and move on, Backspace clears, U or Ctrl+Z undoes, [ and ] change question. Tab reaches the buttons.</p>
    </div>
    <ul className="grading-legend corpus-list" aria-label="What each grade means">
      <li><strong>3 · Direct answer</strong>: answers the question on its own.</li>
      <li><strong>2 · Part of an answer</strong>: supplies some of what is needed.</li>
      <li><strong>1 · Related</strong>: on the topic, but does not answer this question.</li>
      <li><strong>0 · Irrelevant</strong>: you have checked it and it does not help.</li>
    </ul>
    <ControlHelp {...gradeHelp.help} />
    {!ordered.length ? <Empty title="No passages for this question" hint={`This corpus has no ${splitNames[split]} passages.`} /> :
      <ul className="corpus-list grading-passages" aria-label="Passages to grade" onKeyDown={onKey}>
        {ordered.map((passage, at) => <PassageGrade key={passage.id} passage={passage} grade={question.grades[passage.id]}
          own={passage.family_id === question.family_id} active={at === active}
          role={roleFor(question.grades[passage.id], passage.id, row, heldBack)}
          describedBy={gradeHelp.help.describedId} cardRef={node => { cards.current[at] = node; }}
          select={() => setActive(at)} setGrade={grade => setGrade(passage.id, grade)} />)}
      </ul>}
  </section>;
}

function PassageGrade({ passage, grade, own, active, role, describedBy, cardRef, select, setGrade }: {
  passage: GradingPassage; grade: Grade | undefined; own: boolean; active: boolean; role: string;
  describedBy: string; cardRef: (node: HTMLLIElement | null) => void;
  select: () => void; setGrade: (grade: Grade | undefined) => void;
}) {
  const title = useId();
  return <li ref={cardRef} className="corpus-card grading-card" tabIndex={active ? 0 : -1} aria-labelledby={title}
    data-active={active || undefined} data-grade={grade ?? "ungraded"} onFocus={select}>
    <div className="corpus-actions">
      <span className="corpus-grade" data-grade={grade ?? "ungraded"}>{grade === undefined ? "Ungraded" : gradeChoices[grade][1]}</span>
      {own ? <span className="corpus-tag">Question's family</span> : <span className="corpus-tag">Other family · {passage.family_id}</span>}
    </div>
    <p id={title} className="corpus-title-text"><strong>{passageTitle(passage)}</strong></p>
    <p className="corpus-muted">{passage.source_path} · {splitNames[passage.split]}</p>
    <p className="corpus-copied">{passage.text}</p>
    <div className="grading-buttons" role="group" aria-label="Grade">
      {gradeChoices.map(([value, label]) => <button key={value} type="button" className="button" data-explain="embeddings.grading.grade" aria-describedby={describedBy}
        aria-pressed={grade === value} aria-keyshortcuts={String(value)} tabIndex={active ? 0 : -1}
        onClick={() => setGrade(value)}>{label}</button>)}
      <button type="button" className="button" data-explain="embeddings.grading.grade" aria-describedby={describedBy} aria-pressed={grade === undefined}
        aria-keyshortcuts="Backspace" tabIndex={active ? 0 : -1} onClick={() => setGrade(undefined)}>Ungraded</button>
    </div>
    <p className="grading-role">{role}</p>
  </li>;
}

function ChangeList({ changes }: { changes: GradingCheck["changes"] }) {
  const count = (items: string[]) => items.length;
  if (!changes.added.length && !changes.changed.length) return <p className="corpus-muted">No changes from this version yet.</p>;
  return <ul className="corpus-list grading-changes" aria-label="Changes from the version you started from">
    {changes.added.map(item => <li key={item.id}>New question: “{item.text}” with {count(item.added)} {count(item.added) === 1 ? "grade" : "grades"}.</li>)}
    {changes.changed.map(item => <li key={item.id}>“{item.text}” becomes question version {item.version_to} (was {item.version_from}): {count(item.added)} added, {count(item.changed)} changed, {count(item.removed)} cleared.</li>)}
    {changes.unchanged > 0 && <li>{changes.unchanged} {changes.unchanged === 1 ? "question keeps" : "questions keep"} its saved grades exactly.</li>}
  </ul>;
}

function Published({ result }: { result: GradingSaved }) {
  const heading = useRef<HTMLParagraphElement>(null);
  useLayoutEffect(() => heading.current?.focus(), []);
  const eligible = result.saved.counts.eligible_training_queries;
  return <div className="corpus-stack corpus-comparison" role="status">
    <p ref={heading} tabIndex={-1}><strong>Saved as a new version.</strong> The version you started from is unchanged and still open here.</p>
    <p className="corpus-muted">New version <code>{result.saved.bundle_id.slice(0, 17)}…</code> · {result.saved.counts.queries} {result.saved.counts.queries === 1 ? "question" : "questions"} · {result.saved.counts.judgements} {result.saved.counts.judgements === 1 ? "grade" : "grades"} · {eligible} ready for training · kept private, as an import of grades is.</p>
    <div className="corpus-actions">
      <Link className="button button--primary" to={`/embeddings/${encodeURIComponent(result.saved.bundle_id)}?view=grade`}>Open the new version</Link>
      {eligible > 0 && <Link className="button" to={trainEncoderPath(result.saved.bundle_id)}>Train an embedding model on it</Link>}
    </div>
  </div>;
}
