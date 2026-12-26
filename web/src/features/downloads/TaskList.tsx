import { useId } from "react";
import { Link } from "react-router";
import type { BackgroundTask } from "../../api/types";
import { ContextHelp } from "../../components/ContextHelp";
import { formatCount } from "../../components/format";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { guideHref } from "../../content/guideSlugs";
import { stateLabel, timeLeft } from "./format";
import { useTasks } from "./queries";

function taskLink({ kind, subject, stage }: BackgroundTask) {
  if (kind === "knowledge") return subject.knowledge_work_id ?
    `/knowledge/work/${encodeURIComponent(subject.knowledge_work_id)}` : "/knowledge";
  if (kind === "recorder") {
    if (!subject.session_id || stage === "start") return "/recorder";
    const selection = new URLSearchParams({ session: subject.session_id });
    if (subject.turn_id) selection.set("turn", subject.turn_id);
    return `/recorder?${selection}`;
  }
  if (subject.run_id) return `/runs/${encodeURIComponent(subject.run_id)}`;
  if (subject.tokeniser_id) return `/tokenisers/${encodeURIComponent(subject.tokeniser_id)}`;
  if (subject.dataset_id) return `/datasets/${encodeURIComponent(subject.dataset_id)}`;
}

const stages: Record<string, string> = {
  read: "Reading files", decode: "Decoding text", rows: "Reading rows", download: "Fetching a source",
  convert: "Converting documents", train: "Training", encode: "Encoding", merges: "Learning merges",
  generating_answers: "Generating answers", scoring_words: "Scoring words",
  encoding_query: "Encoding question", encoding_chunks: "Encoding passages",
  model_assets: "Preparing model files", preparing: "Preparing text", scanning: "Scanning windows",
  // The recorder's operations (server/modellab/recorder/service.py task).
  prepare: "Building Docker images", start: "Starting the isolated Outpost", check: "Checking isolation",
  turn: "Recording a reply", import: "Importing text", stop: "Stopping the isolated Outpost",
};

function TaskRow({ task }: { task: BackgroundTask }) {
  const progressHelp = useId();
  const link = taskLink(task);
  const localSpark = task.kind === "dataset_build" && task.stage === "spark";
  const stageDetails = localSpark ? (task.label ?? "Preparing text with local Spark") :
    [task.stage && (stages[task.stage] ?? task.stage), task.label].filter(Boolean).join(" · ");
  return <li>
    <h3>{link ? <Link to={link}>{task.title}</Link> : task.title}</h3>
    <p className="dl-meta">
      {task.state === "queued" ? `Queued${task.queue_position ? ` · position ${task.queue_position}` : ""}`
        : task.state === "waiting" ? "Waiting" : "Running"}
      {stageDetails && ` · ${stageDetails}`}
    </p>
    {task.waiting_for && <p>Waiting for <Link to={`/downloads/${encodeURIComponent(task.waiting_for.download_id)}`}>the download</Link>
      {" "}({stateLabel(task.waiting_for.state).toLowerCase()}).</p>}
    {!localSpark && task.done !== null && <p className="dl-values">
      {task.total !== null && task.total > 0 && <><progress aria-label={`Progress of ${task.title}`} aria-describedby={progressHelp} value={task.done} max={task.total} />
        <span id={progressHelp} className="visually-hidden">Counts {task.unit ?? "units of work"} completed in this stage. The task can have further stages.</span></>}
      {formatCount(task.done)}{task.total !== null && ` of ${formatCount(task.total)}`}{task.unit && ` ${task.unit}`}
    </p>}
    {!localSpark && (task.rate_per_second !== null || task.eta_seconds !== null) && <p className="dl-meta num">
      {[task.rate_per_second === null ? null : `${task.rate_per_second.toLocaleString("en-GB", { maximumFractionDigits: 3 })} ${task.unit ?? "units"}/s`,
        task.eta_seconds === null ? null : `about ${timeLeft(task.eta_seconds)} left`].filter(Boolean).join(" · ")}
    </p>}
  </li>;
}

export function TaskList() {
  const query = useTasks();
  return <section className="dl-section" aria-labelledby="background-tasks">
    <div className="context-help-row">
      <h2 id="background-tasks">Tasks</h2>
      <ContextHelp term="downloads and tasks">
        <p>A download waits for its turn, receives bytes and completes its file checks. The task that needed the file may still be building the dataset after the download finishes. Follow the dataset link to check whether it is ready.</p>
        <Link to={guideHref("docs/downloads-and-tasks.md", "read-the-download-queue-from-a-terminal")}>Read the download queue from a terminal</Link>
      </ContextHelp>
    </div>
    {query.isPending && <Loading label="Loading tasks" />}
    {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
    {query.data && (query.data.tasks.length > 0 ? <><p className="dl-meta">Each row follows a lab operation. A bar counts completed units out of the total for its current stage, such as training steps or passages. The next stage can count something different.</p><ul className="dl-rows">
      {query.data.tasks.map((task) => <TaskRow key={task.id} task={task} />)}
    </ul></> : <Empty title="No tasks under way" hint="Dataset builds, tokeniser training, encoding, neuron indexing, training runs and the recorder’s work appear here while they run or wait." />)}
  </section>;
}
