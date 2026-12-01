import { Link } from "react-router";
import type { BackgroundTask } from "../../api/types";
import { formatCount } from "../../components/format";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { stateLabel, timeLeft } from "./format";
import { useTasks } from "./queries";

function taskLink({ kind, subject, stage }: BackgroundTask) {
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
  model_assets: "Preparing model files", preparing: "Preparing text", scanning: "Scanning windows",
};

function TaskRow({ task }: { task: BackgroundTask }) {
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
      {task.total !== null && task.total > 0 && <progress aria-label={`Progress of ${task.title}`} value={task.done} max={task.total} />}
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
    <h2 id="background-tasks">Tasks</h2>
    {query.isPending && <Loading label="Loading tasks" />}
    {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
    {query.data && (query.data.tasks.length > 0 ? <ul className="dl-rows">
      {query.data.tasks.map((task) => <TaskRow key={task.id} task={task} />)}
    </ul> : <Empty title="No tasks under way" hint="Dataset builds, tokeniser training, encoding, neuron indexing and training runs appear here while they run or wait." />)}
  </section>;
}
