import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { Link } from "react-router";
import { api } from "../../api/client";
import { BarList } from "../../components/BarList";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatBytes } from "../../components/format";
import { LearningFlow } from "../../components/LearningFlow";
import { Explained } from "../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { locationsQuery, type LocationInfo } from "../../api/locationQueries";
import { OwnedFolder } from "./OwnedFolder";

const numbers = new Intl.NumberFormat("en-GB", { maximumSignificantDigits: 3 });

function Measurements({ locations }: { locations: LocationInfo[] }) {
  const rows = locations.flatMap(location => location.benchmark ? [{ ...location, benchmark: location.benchmark }] : []);
  const first = rows[0]?.benchmark;
  if (!first) return <Empty title="No speed measurements yet" hint="Start with the lab data folder. Once you have added another folder, test it too and compare the bars." />;
  const transfers = rows.flatMap(({ name, benchmark }) => [
    { label: `${name} read`, rate: benchmark.read_mb_s }, { label: `${name} write`, rate: benchmark.write_mb_s },
  ]);
  const highest = Math.max(...transfers.map(transfer => transfer.rate));
  const fastestTransfers = transfers.filter(transfer => transfer.rate === highest).map(transfer => transfer.label);
  const shortest = Math.min(...rows.map(({ benchmark }) => benchmark.random_read_ms));
  const quickestLocations = rows.filter(({ benchmark }) => benchmark.random_read_ms === shortest).map(({ name }) => name);
  const sameSequential = rows.every(({ benchmark }) => benchmark.bytes === first.bytes);
  const sameSmallReads = rows.every(({ benchmark }) => benchmark.random_bytes === first.random_bytes && benchmark.random_reads === first.random_reads);
  return <div className="storage-card">
    <h3>Reading and writing one file in order</h3>
    <p>Each row is a folder’s latest saved test. The thick bar is the read and the thin bar is the write, in megabytes per second. Full width is the largest displayed rate. Reading and saving model files can involve long stretches like these.</p>
    <p>{sameSequential
      ? `${fastestTransfers.join(", ")} ${fastestTransfers.length === 1 ? "has the highest saved rate" : "tie for the highest saved rate"}, ${numbers.format(highest)} MB/s, using ${formatBytes(first.bytes)} per test.`
      : "The saved transfer tests used different file sizes. Check the test sizes before comparing the rates."}</p>
    <BarList label="Sequential transfer speeds" valueName="Read" compareName="Write"
      items={rows.map(({id, name, benchmark}) => ({key: id, label: name, value: benchmark.read_mb_s, compare: benchmark.write_mb_s}))}
      format={(value) => numbers.format(value) + " MB/s"} />
    <h3>Fetching small pieces from different positions</h3>
    <p>Each row shows average read time in milliseconds. This chart has its own scale, with full width at the longest average wait. Training can ask for windows of tokens far apart in a file.</p>
    <p>{sameSmallReads
      ? `${quickestLocations.join(", ")} ${quickestLocations.length === 1 ? "has the shortest saved average" : "tie for the shortest saved average"}, ${numbers.format(shortest)} ms, across ${first.random_reads} reads of ${formatBytes(first.random_bytes)} each.`
      : "The saved small-read tests used different workloads. Check the read sizes and counts before comparing the waits."}</p>
    <BarList label="Average small read time" items={rows.map(({id, name, benchmark}) => ({key: id, label: name, value: benchmark.random_read_ms}))}
      format={(value) => numbers.format(value) + " ms"} />
    {rows.some(location => !location.connected) && <p>A disconnected folder’s bar shows its last saved test. It gives no current reading for that folder.</p>}
    <p>Recently used bytes may already be in the computer’s memory. These measurements include that cache. To see how much of a training run was spent getting batches, turn on phase timing on Train and follow its Where the time goes link under Stored items.</p>
  </div>;
}

type Action = { action: "add"; name: string; path: string } | {action: "measure" | "forget"; location: LocationInfo};

export function LocationsPanel() {
  const client = useQueryClient();
  const query = useQuery(locationsQuery);
  const [name, setName] = useState("");
  const [path, setPath] = useState("");
  const [notice, setNotice] = useState("");
  const firstInput = useRef<HTMLInputElement>(null);
  const change = useMutation({
    mutationFn: async (request: Action) => {
      if (request.action === "add") return api.post("/api/storage/locations", {name: request.name, path: request.path});
      const endpoint = "/api/storage/locations/" + encodeURIComponent(request.location.id);
      return request.action === "measure" ? api.post(endpoint + "/benchmark") : api.delete(endpoint);
    },
    onSuccess: async (_, request) => {
      if (request.action === "add") {
        setName("");
        setPath("");
        setNotice(request.name + " added. You can now choose this folder when you add data or set up a run.");
      } else if (request.action === "forget") {
        firstInput.current?.focus();
        setNotice(request.location.name + " removed from the list. Its files are kept.");
      } else {
        setNotice("Speed test requested for " + request.location.name + ".");
      }
      await Promise.all([client.invalidateQueries({queryKey: locationsQuery.queryKey}),
        client.invalidateQueries({queryKey:["train", "experiments", "catalogue"]})]);
    },
  });
  const data = query.data?.locations;
  return <section className="section storage-card" aria-labelledby="locations-heading">
    <h2 className="section__title" id="locations-heading">Storage locations</h2>
    <p>A location is a folder on the computer running Model lab. It can also be a shared drive mounted on that computer, such as network-attached storage (NAS). Find the folder path on the computer running the server.</p>
    <LearningFlow label="Where the files go during training" steps={[
      {label: "Source text", detail: "Your original documents. Read them in place or keep a separate copy when you add a dataset.",
        why: "Reading in place saves space. A copy on another drive keeps the text available if you unplug the original." },
      {label: "Token file", detail: "A tokeniser turns text into numbered tokens. On Train, choose where to keep the file of numbers that supplies each batch.",
        why: "Training reads these numbers many times, so it can reuse the same file for each batch." },
      {label: "Saved weights", detail: "After updates, a run saves what it has learnt as checkpoints or snapshots. Choose their folder independently on Train.",
        why: "Each saved step lets you reopen the model as it was then and compare its predictions across training." },
    ]} />
    {query.isPending && <Loading label="Checking storage locations" />}
    {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
    {data && <>
      <form className="storage-form" onSubmit={(event) => {
        event.preventDefault();
        if (name.trim() && path.trim() && !change.isPending) change.mutate({action:"add", name:name.trim(), path:path.trim()});
      }}>
        <Explained id="storage.locations.name">
          {control => <label className="field"><span className="field__label">Location name</span>
            <input {...control} ref={firstInput} className="field__input" required maxLength={100} value={name} onChange={(event) => setName(event.target.value)} /></label>}
        </Explained>
        <Explained id="storage.locations.path">
          {control => <label className="field"><span className="field__label">Folder on the server</span>
            <input {...control} className="field__input field__input--mono" required value={path} onChange={(event) => setPath(event.target.value)} /></label>}
        </Explained>
        <div className="storage-actions"><Explained action="storage.locations.add">
          {control => <button type="submit" className="button" {...control} aria-disabled={change.isPending || undefined}>Add location</button>}
        </Explained></div>
      </form>
      <p>Adding a folder records its identity in the lab’s local settings. Reading source documents leaves that folder untouched. Choosing it for output lets the lab create its own folder there. Testing speed writes one temporary 256 MB file there, flushes it, reads it back and removes it. Allow enough free space for that file.</p>
      <ul className="storage-items">{data.map((location) => <li className="storage-item" key={location.id}>
        <h3>{location.name}</h3><code>{location.path}</code>
        <p>{location.connected && location.free_bytes !== null && location.total_bytes !== null ?
          <><span className="num">{formatBytes(location.free_bytes)}</span> free of <span className="num">{formatBytes(location.total_bytes)}</span>.</> :
          "Disconnected. Reconnect the original folder and refresh. Its saved records are kept."}</p>
        {location.benchmark && <p>Last test <time dateTime={location.benchmark.measured_at}>{new Date(location.benchmark.measured_at).toLocaleString("en-GB")}</time> · {formatBytes(location.benchmark.bytes)} sequentially · {location.benchmark.random_reads} reads of {formatBytes(location.benchmark.random_bytes)} each.</p>}
        <div className="storage-actions">
          <Explained action="storage.locations.test_speed">
            {control => <button type="button" className="button button--small" {...control} disabled={!location.connected} aria-disabled={change.isPending || location.measuring || undefined}
              onClick={() => { if (!location.measuring && !change.isPending) change.mutate({action:"measure",location}); }}>{`Test speed of ${location.name}`}</button>}
          </Explained>
          {location.id !== "local" && <Explained action="storage.locations.forget">
            {control => <button className="button button--small" type="button" {...control} aria-disabled={location.measuring || change.isPending || undefined}
              onClick={() => { if (!location.measuring && !change.isPending) change.mutate({action:"forget",location}); }}>{`Forget ${location.name}`}</button>}
          </Explained>}
        </div>
        {location.id !== "local" && <OwnedFolder location={location} />}
        {location.measuring && <p role="status">Measuring {location.name}…</p>}
        {location.error && <p role="alert">{location.error} Check the location before trying again.</p>}
      </li>)}</ul>
      <div className="storage-actions"><button type="button" className="button button--small" data-no-explain="view" onClick={() => void query.refetch()}>Refresh locations</button></div>
      <p role="status">{change.isPending
        ? (change.variables.action === "add" ? "Adding location…" : change.variables.action === "forget" ? "Forgetting location…" : "Starting the speed test…")
        : notice}</p>
      {change.isError && <ErrorState error={change.error} />}
      <Measurements locations={data} />
      <p><Link to="/train">Open Train</Link> to choose a folder for the token file and another for saved weights.</p>
    </>}
    <ExplainPanel topic="storage_speed" />
  </section>;
}
