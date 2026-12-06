import { GlossaryTerm } from "../../components/GlossaryTerm";
import { useInfiniteQuery, useQuery } from "@tanstack/react-query";
import { Explained } from "../../components/ControlHelp";
import { useId, useState } from "react";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { corpusApi, volatileReads, type Detail, type Evidence, type Grade, type QuestionDetail, type Split } from "./api";
import { HeadingLabels, passageTitle, SavedPassage, splitNames, SplitSelect } from "./Passages";

const gradeNames = { 0: "Irrelevant", 1: "Related", 2: "Part of an answer", 3: "Direct answer" } as const;
const coverages = { complete: "Complete coverage", partial: "Partial coverage", unknown: "Coverage unknown" } as const;
const answerNames = { known_answer: "Known answer", declared_no_answer: "Declared no answer", undetermined: "Answer not determined" } as const;
const evidenceNames = {
  authored_teaching: "Authored teaching",
  weak_heading: "Weak labels from headings",
  reviewed: "Reviewed labels",
  independent_human: "Author-supplied independent human label",
} as const;

export function EvidenceText({ evidence }: { evidence: Evidence }) {
  return <>{evidenceNames[evidence.kind]} · {evidence.label}{evidence.note ? ` · ${evidence.note}` : ""}</>;
}

export function GradeLabel({ grade }: { grade?: Grade }) {
  return <span className="corpus-grade" data-grade={grade ?? "ungraded"}>
    {grade === undefined ? "Ungraded" : `${grade} · ${gradeNames[grade]}`}
  </span>;
}

export function Grades({ bundle, compare, initialQuestion = "", initialPassage = "" }: {
  bundle: Detail; compare: (text: string) => void; initialQuestion?: string; initialPassage?: string;
}) {
  const [split, setSplit] = useState<"" | Split>("");
  const [question, setQuestion] = useState(initialQuestion);
  const list = useInfiniteQuery({
    ...volatileReads, queryKey: ["embedding-questions", bundle.bundle_id, split],
    queryFn: ({ signal, pageParam }) => corpusApi.questions(bundle.bundle_id, split, pageParam, signal),
    initialPageParam: null as string | null, getNextPageParam: last => last.next_after,
    enabled: bundle.counts.queries > 0,
  });
  const rows = list.data?.pages.flatMap(page => page.items) ?? [];

  return <section className="corpus-panel" aria-labelledby="corpus-grades">
    <h2 id="corpus-grades">Questions and grades</h2>
    <p>A <b>query</b> is a question or search text. A <GlossaryTerm term="relevance grade" /> records how much a passage helps answer it, from 0 (irrelevant) to 3 (a direct answer).</p>
    <p><b>Why record grades?</b> Later, we can check whether a search finds the passages that help and count more than one correct answer.</p>
    {!bundle.counts.queries ? <Empty title="No saved questions or grades" hint="These passages are ready to inspect. To add questions and grades, choose Grade in the browser, or import a JSONL file that names this corpus ID." /> : <>
      <p className="corpus-muted">{bundle.counts.queries} saved {bundle.counts.queries === 1 ? "question" : "questions"} · {bundle.counts.judgements} {bundle.counts.judgements === 1 ? "judgement" : "judgements"} · {bundle.counts.eligible_training_queries} ready for training</p>
      {Object.entries(bundle.judgement_provenance).map(([kind, count]) =>
        <p key={kind} className="corpus-muted">{evidenceNames[kind as keyof typeof evidenceNames]} · {count} {count === 1 ? "judgement" : "judgements"}</p>)}
      {bundle.selection_policy.weak_signal && <HeadingLabels />}
      {bundle.private && <p className="corpus-muted">Imported files declare who supplied their labels. The lab keeps that declaration as submitted.</p>}
      <div className="corpus-fields">
        <SplitSelect value={split} onChange={value => { setSplit(value); setQuestion(""); }} />
        <Explained id="embeddings.grades.question">{control => <label>Saved question
          <select {...control} value={question} disabled={!rows.length && !question} onChange={event => setQuestion(event.target.value)}>
            <option value="">Choose a question</option>
            {question && !rows.some(row => row.id === question) && <option value={question}>Linked question · {question}</option>}
            {rows.map(row => <option key={row.id} value={row.id}>{row.text}</option>)}
          </select>
        </label>}</Explained>
      </div>
      {list.isPending && <Loading label="Loading questions" />}
      {list.isError && <ErrorState error={list.error} retry={() => void (list.isFetchNextPageError ? list.fetchNextPage() : list.refetch())} />}
      {list.isSuccess && !rows.length && <Empty title="No questions in this split" hint="Choose another split." />}
      {list.hasNextPage && !list.isFetchNextPageError && <button type="button" className="button" data-no-explain="paging" disabled={list.isFetchingNextPage} onClick={() => void list.fetchNextPage()}>
        {list.isFetchingNextPage ? "Loading questions…" : "Load more questions"}
      </button>}
      {question && <SelectedQuestion key={question} id={question} bundleId={bundle.bundle_id} compare={compare}
        initialPassage={question === initialQuestion ? initialPassage : ""}
        authored={bundle.source_kind === "authored" && bundle.origin.revision === "authored-1"} />}
    </>}
  </section>;
}

function SelectedQuestion({ id, bundleId, compare, authored, initialPassage }: {
  id: string;
  bundleId: string;
  compare: (text: string) => void;
  authored: boolean;
  initialPassage: string;
}) {
  const question = useQuery({
    ...volatileReads, queryKey: ["embedding-question", bundleId, id],
    queryFn: ({ signal }) => corpusApi.question(bundleId, id, signal),
  });
  if (question.isPending) return <Loading label="Opening the question and its grades" />;
  if (question.isError) return <ErrorState error={question.error} retry={() => void question.refetch()} />;
  return <QuestionGrades question={question.data} bundleId={bundleId} compare={compare} initialPassage={initialPassage}
    jamExample={authored && id === "chart-jam-warning"} />;
}

function QuestionGrades({ question, bundleId, compare, jamExample, initialPassage }: {
  question: QuestionDetail;
  bundleId: string;
  compare: (text: string) => void;
  jamExample: boolean;
  initialPassage: string;
}) {
  const [limit, setLimit] = useState(10);
  const label = useId();
  const [selected, setSelected] = useState(initialPassage);
  const judged = new Map(question.judgements.map(item => [item.passage_id, item]));
  const positive = new Set(question.eligible_positive_ids);
  const negative = new Set(question.eligible_negative_ids);
  const priority = (id: string) => {
    const grade = judged.get(id)?.grade ?? -1;
    if (grade >= 2) return 8 + grade;
    if (grade === 1) return 8;
    if (negative.has(id)) return 7;
    return grade;
  };
  const ranked = [...question.inventory_passages].sort((a, b) => priority(b.id) - priority(a.id));
  return <section className="corpus-question corpus-stack" aria-labelledby={label}>
    <h3 id={label}>{question.text}</h3>
    <p className="corpus-muted">{splitNames[question.split]} · {question.family_id} · {question.inventory === "all" ? "All corpus passages considered" : `${splitNames[question.split]} passages considered`} · {question.use === "train_example" ? "Training example" : "Evaluation question"}</p>
    <dl className="corpus-facts">
      <div><dt>Grading</dt><dd>{question.judged_count} of {question.inventory_count} passages judged</dd><dd>{coverages[question.coverage]}</dd></div>
      <div><dt>Recorded answer status</dt><dd><strong>{answerNames[question.answer_status]}</strong></dd></div>
    </dl>
    {question.answer_source && <p>Declaration source <EvidenceText evidence={question.answer_source} /></p>}
    <div className="corpus-actions">
      <button type="button" className="button" data-no-explain="selection" onClick={() => compare(question.text)}>Put this question in exact lookup</button>
      {jamExample && <button type="button" className="button" data-no-explain="selection" onClick={() => compare("CHART-116")}>Put CHART-116 in exact lookup</button>}
    </div>
    {jamExample && <p>Look up the exact chart code to find chart slips. Then check the passages for the warning lamp the question asks about.</p>}
    <div className="corpus-eligibility">
      <strong>Which passages can training use?</strong>
      <p>A training question needs at least one grade 2 or 3 from its own Train family and an explicitly unrelated grade 0 from another Train family. The lab checks the source of the grade and overlap between families.</p>
      <p className="corpus-muted">{positive.size} usable {positive.size === 1 ? "answer" : "answers"} · {negative.size} usable unrelated {negative.size === 1 ? "passage" : "passages"}</p>
    </div>
    <ul className="corpus-legend corpus-list" aria-label="Grade legend">
      {([3, 2, 1, 0, undefined] as const).map(grade => <li key={grade ?? "ungraded"}><GradeLabel grade={grade} /></li>)}
    </ul>
    {!ranked.length && <Empty title="No passages considered for this question" />}
    {!!ranked.length && <div className={selected ? "corpus-pair" : undefined}>
      <ul className="corpus-list corpus-grade-rows" aria-label="Passage grades">
        {ranked.slice(0, limit).map(row => {
          const judgement = judged.get(row.id);
          return <li key={row.id} className="corpus-card">
            <div className="corpus-actions">
              <GradeLabel grade={judgement?.grade} />
              {positive.has(row.id) && <span className="corpus-tag">Usable answer</span>}
              {negative.has(row.id) && <span className="corpus-tag">Usable unrelated passage</span>}
              {row.split !== "train" && <span className="corpus-tag">Held back · {splitNames[row.split]}</span>}
            </div>
            <div className="corpus-stack corpus-grade-row__body">
              <button type="button" className="corpus-title-button" data-no-explain="selection" aria-pressed={selected === row.id} onClick={() => setSelected(row.id)}>
                {passageTitle(row)}
              </button>
              <p className="corpus-muted">{splitNames[row.split]} · {row.family_id}</p>
              <p className="corpus-copied">{row.preview}</p>
              {judgement && <p className="corpus-muted"><EvidenceText evidence={judgement.source} /></p>}
            </div>
          </li>;
        })}
      </ul>
      {selected && <SavedPassage bundleId={bundleId} selected={selected} />}
    </div>}
    {ranked.length > limit && <button className="button" type="button" data-no-explain="paging" onClick={() => setLimit(limit + 10)}>Show more passage grades</button>}
  </section>;
}
