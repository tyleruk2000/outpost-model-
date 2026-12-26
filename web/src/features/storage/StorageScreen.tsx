import { useQuery } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { Link } from "react-router";
import { runsQuery } from "../../api/queries";
import { ContextHelp } from "../../components/ContextHelp";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatBytes } from "../../components/format";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { guideHref } from "../../content/guideSlugs";
import { LocationsPanel } from "./LocationsPanel";
import { ArchiveSetting } from "./ArchiveSetting";
import { useStorage } from "./queries";
import { StorageItemRow } from "./StorageItemRow";
import { SavedRecords } from "./SavedRecords";
import { SpacePicture } from "./SpacePicture";
import { TemporaryUploads } from "../datasets/TemporaryUploads";
import "./storage.css";

export function StorageScreen() {
  const storage = useStorage();
  const data = storage.data;
  const hasRuns = data?.items.some((item) => item.type === "run") ?? false;
  const runs = useQuery({ ...runsQuery, enabled: hasRuns });
  const [deleted, setDeleted] = useState("");
  const notice = useRef<HTMLParagraphElement>(null);

  return <Page guide="storage" title="Storage" lede="See where the lab keeps its files and move a run’s saved steps to an archive.">
    {storage.isPending && <Loading label="Measuring storage" />}
    {storage.isError && <ErrorState error={storage.error} retry={() => void storage.refetch()} />}
    {data && <>
      <section className="section storage-card" aria-labelledby="storage-space">
        <div className="storage-item__head">
          <h2 className="section__title" id="storage-space">Local disk</h2>
          <button className="button button--small" type="button" data-no-explain="view" aria-disabled={storage.isFetching || undefined}
            onClick={() => {
              if (storage.isFetching) return;
              void storage.refetch();
              if (hasRuns) void runs.refetch();
            }}>Refresh storage</button>
        </div>
        <code>{data.data_dir}</code>
        <p className="section__note">These figures cover the entire disk that holds the lab’s catalogue, including files belonging to other programs.</p>
        <div className="context-help-row">
          <p><strong className="num">{formatBytes(data.free_bytes)} free</strong> of <span className="num">{formatBytes(data.total_bytes)}</span> on this disk.</p>
          <ContextHelp term="local disk">
            <p>These figures cover the disk that holds the lab’s catalogue. Under Storage locations, look up the folder you chose for large files such as training tokens or saved weights. For working memory during a run, open Hardware in Runs.</p>
            <Link to={guideHref("docs/storage-and-timing.md", "read-storage-figures-from-a-terminal")}>Read storage figures from a terminal</Link>
          </ContextHelp>
        </div>
      </section>
      <SpacePicture items={data.items} runs={runs.data} rest={data.rest} />
      <LocationsPanel />
      <ArchiveSetting archive={data.archive} />
      <section className="section storage-card" aria-labelledby="storage-items">
        <h2 className="section__title" id="storage-items">Stored items</h2>
        <TemporaryUploads />
        {data.items.length > 0 && <p className="section__note">Each row names a saved item and its recorded size. Stored item sizes can include weights on another drive. Use the location and archive notes to see where those bytes belong.</p>}
        {runs.isError && <ErrorState error={runs.error} retry={() => void runs.refetch()} />}
        {hasRuns && runs.isPending && <Loading label="Checking which runs are in use" />}
        <p ref={notice} className={deleted ? "note" : "visually-hidden"} role="status" tabIndex={-1}>{deleted}</p>
        {data.items.length === 0 ? <Empty title="No stored items" hint="Datasets, tokenisers, uploads and runs appear here as you make them." /> :
          <ul className="storage-items">{data.items.map((item) => <StorageItemRow key={item.type + ":" + item.id} item={item}
            run={item.type === "run" ? runs.data?.find((run) => run.id === item.id) : undefined}
            reading={item.type === "run" ? data.transfers.find((entry) => entry.run_id === item.id) : undefined}
            connected={data.archive?.connected === true}
            onDeleted={(name) => { setDeleted("Deleted " + name + "."); notice.current?.focus(); }} />)}</ul>}
      </section>
      <SavedRecords />
    </>}
    <ExplainPanel topic="storage" />
  </Page>;
}
