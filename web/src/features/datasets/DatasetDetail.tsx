/** A dataset's build, source record, statistics, storage pipeline and portable export. */
import { useQuery } from "@tanstack/react-query";
import { Link, useParams, useSearchParams } from "react-router";
import type { DatasetInfo } from "../../api/types";
import { RunTrainingByHand } from "../../components/RunTrainingByHand";
import { ExplainPanel } from "../../components/ExplainPanel";
import { charCount, formatCount, formatDate } from "../../components/format";
import { Page } from "../../components/Page";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { BuildProgress, DatasetActions } from "./DatasetBuild";
import { BuildReport } from "./BuildReport";
import { DataViewer } from "./DataViewer";
import { DatasetExport } from "./DatasetExport";
import { DatasetSplitNote, importedSplitHistory } from "./DatasetSplitNote";
import { DatasetStory } from "./DatasetStory";
import { DatasetSplitHelp, splitMeaning } from "./DatasetTeaching";
import { DatasetOrigins } from "./DatasetOrigins";
import { Pipeline } from "./Pipeline";
import { datasetIsReady, datasetIsUsable, datasetQuery, datasetStateClass, datasetStateLabel, receivedFrom } from "../../api/datasetQueries";
import { Stats } from "./Stats";

function SplitEvidence({ train, val, worked }: { train: number; val: number; worked?: ReturnType<typeof splitArithmetic> }) {
  const total = train + val;
  const percent = (count: number) => total > 0 ? Math.round(count / total * 100) : 0;
  return <div className="split">
    {total > 0 ? <p className="section__note">The bar represents {formatCount(total)} saved characters. Its two colours match the training and validation rows below. The length of each part is its share of the saved text, with the percentage rounded in the table.</p>
      : <p className="section__note">Both saved splits are empty. There is no share to calculate.</p>}
    {total > 0 && <div className="split__bar" aria-hidden="true">
      {train > 0 && <span className="split__train" style={{ flexGrow: train }} />}
      {val > 0 && <span className="split__val" style={{ flexGrow: val }} />}
    </div>}
    {worked && <div aria-hidden="true">
      <div className="split__ticks">
        <span className="split__tick" style={{ flexGrow: train }}>characters 1–{formatCount(train)} ▏</span>
        <span style={{ flexGrow: val }} />
      </div>
      <div className="split__ticks split__ticks--end">▕ {formatCount(train + 1)}–{formatCount(worked.total)}</div>
    </div>}
    <TableScroll label="Saved text split">
      <table className="data-table">
        <caption className="visually-hidden">Saved text split</caption>
        <thead><tr><th scope="col">Split</th><th scope="col">Amount</th><th scope="col">Job</th></tr></thead>
        <tbody>{([
          ["train", "Training", train], ["val", "Validation", val],
        ] as const).map(([key, label, count]) => <tr key={key}>
          <th scope="row"><span className={`split__key split__key--${key}`}>{label}</span></th>
          <td><span className="num">{formatCount(count)}</span> characters{total > 0 && ` (${percent(count)}%)`}</td>
          <td>{splitMeaning[key]}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    {worked && <p className="section__note"><strong>Worked by hand.</strong> This dataset is one document of {formatCount(worked.total)} characters.
      {" "}{formatCount(worked.total)} × {worked.fraction} = {formatCount(worked.total * worked.fraction)}, rounded down to {formatCount(worked.held)} whole characters held back.
      {" "}So characters 1–{formatCount(train)} are training text and {formatCount(train + 1)}–{formatCount(worked.total)} are validation text.</p>}
  </div>;
}

/**
 * The split worked by hand, only when the record shows it was one document cut by
 * `store.split_texts`: Python, not converted or imported, one file, and totals that
 * match `cut = length - int(length * fraction)`. Otherwise nothing is claimed.
 */
export function splitArithmetic(dataset: DatasetInfo): { total: number; held: number; fraction: number } | null {
  const fraction = dataset.split_rule?.validation_fraction;
  if (!fraction || dataset.split_rule?.stored_split_rows || dataset.split_rule?.hub_unit || dataset.processor === "spark" || dataset.converted) return null;
  if (importedSplitHistory(dataset) !== null || dataset.files.length !== 1) return null;
  const total = dataset.files[0]!.chars;
  const held = Math.floor(total * fraction);
  if (dataset.train_chars + dataset.val_chars !== total || dataset.val_chars !== held || held === 0) return null;
  return { total, held, fraction };
}

function Overview({ dataset }: { dataset: DatasetInfo }) {
  return <>
    <DatasetStory dataset={dataset} />
    <DatasetOrigins dataset={dataset} />
    <section className="section" aria-labelledby="split-title">
      <div className="context-help-row">
        <h2 className="section__title" id="split-title">Training and validation</h2>
        <DatasetSplitHelp term="Training and validation" />
      </div>
      <SplitEvidence train={dataset.train_chars} val={dataset.val_chars} worked={splitArithmetic(dataset)} />
      <DatasetSplitNote dataset={dataset} />
    </section>
    <section className="section" aria-labelledby="preview-title">
      <h2 className="section__title" id="preview-title">The start of the text</h2>
      {dataset.preview ? <>
        <p className="section__note">The first {formatCount(charCount(dataset.preview))} characters recorded in the preview.</p>
        <pre className="preview" tabIndex={0}>{dataset.preview}</pre>
      </> : <p className="section__note">No text preview was recorded.</p>}
    </section>
  </>;
}

const views = ["Overview", "View data", "Statistics", "Build report", "Pipeline", "Export"] as const;
const viewKey = (name: typeof views[number]) => name === "View data" ? "data" : name === "Build report" ? "report" : name.toLowerCase();

function DetailBody({ info }: { info: DatasetInfo }) {
  const [params] = useSearchParams();
  const view = views.find((name) => viewKey(name) === params.get("view")) ?? "Overview";
  return <>
    <p className="dataset-meta">
      <span className={`status status--${datasetStateClass(info)}`}>{datasetStateLabel(info)}</span>
      {info.private && <span className="dataset-private">Private</span>}
      {info.received_from && <span className="dataset-received">{receivedFrom(info.received_from)}</span>}
      <span>Made {formatDate(info.created_at)}</span>
    </p>
    {info.source_availability?.connected === false && <p role="status" className="note">
      <strong>Source unavailable.</strong> {info.source_availability.message} {info.source_availability.hint}
    </p>}
    {datasetIsReady(info) ? <>
      <nav aria-label="Dataset views" className="dataset-views">
        {views.map((name) => <Link key={name} aria-current={name === view ? "page" : undefined}
          to={name === "Overview" ? { search: "" } : { search: `?view=${viewKey(name)}` }}>{name}</Link>)}
      </nav>
      {view === "Overview" && <Overview dataset={info} />}
      {view === "View data" && <DataViewer datasetId={info.id} dataset={info} />}
      {view === "Statistics" && <Stats dataset={info} />}
      {view === "Build report" && <BuildReport dataset={info} />}
      {view === "Pipeline" && <Pipeline dataset={info} />}
      {view === "Export" && <DatasetExport dataset={info} />}
    </> : info.status === "building" ? <BuildProgress id={info.id} /> :
      <div className="state state--error" role="alert">
        <h2 className="state__title">The dataset build failed</h2>
        {info.error && <>
          <p>{info.error.message}</p>
          {info.error.hint && <p>{info.error.hint}</p>}
          <code>{info.error.code}</code>
          {info.error.code === "upload_not_found" && <p>
            Retrying cannot restore a missing temporary file. Keep this build record for reference and
            start a new dataset with the original files. <Link to="/datasets?new=upload">Re-import source files</Link>
          </p>}
        </>}
      </div>}
    <DatasetActions dataset={info} />
    {!datasetIsReady(info) && <BuildReport dataset={info} />}
    {datasetIsReady(info) && view !== "Pipeline" && view !== "Export" && view !== "Build report" && <RunTrainingByHand stage="data" />}
  </>;
}

export function DatasetDetail() {
  const { id = "" } = useParams();
  const dataset = useQuery(datasetQuery(id));
  const info = dataset.data;
  return <Page title={info?.name ?? "Dataset"}
    lede={<><Link to="/datasets">All datasets</Link>{info && <> · <span className="num">{info.id}</span></>}</>}
    actions={info && datasetIsUsable(info) && <Link className="button" to={`/tokenisers?dataset=${encodeURIComponent(info.id)}`}>Make a tokeniser from it</Link>}>
    {dataset.isPending ? <Loading label="Loading the dataset" />
      : dataset.isError ? <ErrorState error={dataset.error} retry={() => void dataset.refetch()} />
      : <DetailBody key={id} info={dataset.data} />}
    {/* It explains the training text and the part held back; a failed build split nothing. */}
    {info?.status !== "failed" && <ExplainPanel topic="datasets" />}
  </Page>;
}
