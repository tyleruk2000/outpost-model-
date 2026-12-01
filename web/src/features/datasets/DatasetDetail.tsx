/** A dataset's build, source record, statistics, storage pipeline and portable export. */
import { useQuery } from "@tanstack/react-query";
import { Link, useParams, useSearchParams } from "react-router";
import type { DatasetInfo } from "../../api/types";
import { RunTrainingByHand } from "../../components/RunTrainingByHand";
import { ExplainPanel } from "../../components/ExplainPanel";
import { charCount, formatCount, formatDate } from "../../components/format";
import { Page } from "../../components/Page";
import { ErrorState, Loading } from "../../components/StateViews";
import { BuildProgress, DatasetActions } from "./DatasetBuild";
import { DataViewer } from "./DataViewer";
import { DatasetExport } from "./DatasetExport";
import { DatasetSplitNote } from "./DatasetSplitNote";
import { DatasetStory } from "./DatasetStory";
import { DatasetOrigins } from "./DatasetOrigins";
import { Pipeline } from "./Pipeline";
import { datasetIsReady, datasetIsUsable, datasetQuery, datasetStateLabel } from "./queries";
import { Stats } from "./Stats";

function SplitBar({ train, val }: { train: number; val: number }) {
  const total = train + val;
  const percent = (count: number) => total > 0 ? Math.round(count / total * 100) : 0;
  return <figure className="split">
    {total > 0 && <div className="split__bar" aria-hidden="true">
      <span className="split__train" style={{ flexGrow: train }} />
      <span className="split__val" style={{ flexGrow: val }} />
    </div>}
    <figcaption className="split__legend">
      <span className="split__key split__key--train">
        Training <span className="num">{formatCount(train)}</span> characters ({percent(train)}%)
      </span>
      <span className="split__key split__key--val">
        Validation <span className="num">{formatCount(val)}</span> characters ({percent(val)}%)
      </span>
    </figcaption>
  </figure>;
}

function Overview({ dataset }: { dataset: DatasetInfo }) {
  return <>
    <DatasetStory dataset={dataset} />
    <DatasetOrigins dataset={dataset} />
    <section className="section" aria-labelledby="split-title">
      <h2 className="section__title" id="split-title">Training and validation</h2>
      <SplitBar train={dataset.train_chars} val={dataset.val_chars} />
      <p className="section__note"><strong>Training</strong> is the text used to adjust the model’s internal numbers as it practises predicting the next token. <strong>Validation</strong> is held-back text used to check its predictions without adjusting those numbers. Lower prediction error on validation can show patterns carrying over to held-back text; it does not establish factual understanding.</p>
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

const views = ["Overview", "View data", "Statistics", "Pipeline", "Export"] as const;
const viewKey = (name: typeof views[number]) => name === "View data" ? "data" : name.toLowerCase();

function DetailBody({ info }: { info: DatasetInfo }) {
  const [params] = useSearchParams();
  const view = views.find((name) => viewKey(name) === params.get("view")) ?? "Overview";
  return <>
    <p className="dataset-meta">
      <span className={`status status--${info.status ?? "ready"}`}>{datasetStateLabel(info)}</span>
      {info.private && <span className="dataset-private">Private</span>}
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
      {view === "View data" && <DataViewer datasetId={info.id} />}
      {view === "Statistics" && <Stats dataset={info} />}
      {view === "Pipeline" && <Pipeline dataset={info} />}
      {view === "Export" && <DatasetExport dataset={info} />}
    </> : info.status === "building" ? <BuildProgress id={info.id} /> :
      <div className="state state--error" role="alert">
        <h2 className="state__title">The dataset build failed</h2>
        {info.error && <>
          <p>{info.error.message}</p>
          {info.error.hint && <p>{info.error.hint}</p>}
          <code>{info.error.code}</code>
        </>}
      </div>}
    <DatasetActions dataset={info} />
    {datasetIsReady(info) && view !== "Pipeline" && view !== "Export" && <RunTrainingByHand stage="data" />}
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
    <ExplainPanel topic="datasets" />
  </Page>;
}
