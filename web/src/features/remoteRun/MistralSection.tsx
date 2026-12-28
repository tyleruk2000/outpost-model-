/**
 * Train → Run elsewhere: Mistral 7B on this computer (lab-4gh.10, phase 4). The pinned
 * download's plan and the Download button, the commands that probe and train an adapter
 * on the downloaded files, and the saved runs. Only Download connects out, to
 * huggingface.co, when it is pressed; it sends no token and no account.
 * Written from `server/modellab/remote_run/mistral_assets.py`, `mistral_runs.py` and
 * `examples/standard_tools/mistral_lora/run.py`.
 */

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router";
import { Explained } from "../../components/ControlHelp";
import { formatBytes, formatCount, formatNumber } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { GUIDE, type MistralRun, type RemoteRunMistral, remoteRunMistralQuery, startMistralDownload } from "./api";

const GIB = 1024 ** 3;

function gib(bytes: number): string {
  return `${formatNumber(bytes / GIB, { digits: 1 })} GiB`;
}

function DownloadState({ data }: { data: RemoteRunMistral }) {
  const client = useQueryClient();
  const start = useMutation({
    mutationFn: startMistralDownload,
    onSettled: () => void client.invalidateQueries({ queryKey: remoteRunMistralQuery.queryKey }),
  });
  const { progress } = data;
  const label = `Download Mistral 7B (${formatBytes(data.total_bytes)})`;
  const disabled = start.isPending || !data.room;
  const button = (retry: boolean) => retry
    ? <Explained action="remoteRun.mistral.retry">
        {(control) => <button type="button" className="button" {...control} disabled={disabled} onClick={() => start.mutate()}>Try again</button>}
      </Explained>
    : <Explained action="remoteRun.mistral.download">
        {(control) => <button type="button" className="button button--primary" {...control} disabled={disabled} onClick={() => start.mutate()}>{label}</button>}
      </Explained>;
  let body;
  if (progress.state === "downloading") body = <>
    <p className="run-elsewhere__state" role="status">Downloading</p>
    <p>Pause or cancel it in <Link to="/downloads">Downloads and tasks</Link>, which shows each file's progress.</p>
  </>;
  else if (progress.state === "verifying") body = <p className="run-elsewhere__state" role="status">
    Every file has arrived; the lab is checking each one's SHA-256 against the recorded one.</p>;
  else if (data.files_state === "ready") body = <>
    <p className="run-elsewhere__state" data-state="ready">Downloaded and checked</p>
    <p>In <code>{data.folder}</code>. Delete them in <Link to="/storage">Storage</Link>, under Other saved records, to free {formatBytes(data.total_bytes)}.</p>
  </>;
  else if (data.files_state === "changed") body = <>
    <p className="run-elsewhere__state" data-state="problem">A file changed after it was checked</p>
    <p>The lab does not use files that differ from the ones it checked. Delete them in <Link to="/storage">Storage</Link>, then download again.</p>
  </>;
  else body = <>
    {progress.state === "failed" ? <>
      <p className="run-elsewhere__state" data-state="problem">The download did not finish</p>
      <p role="alert">{progress.error ?? "A download needs attention."} <Link to="/downloads">Downloads and tasks</Link> says more.</p>
    </> : <p className="run-elsewhere__state">Not downloaded</p>}
    {!data.room ? <p className="run-elsewhere__band" role="note">
      There is not room: this download must leave at least {gib(data.keep_free_bytes)} free, and it would leave {gib(data.free_after_bytes)}. Free some space first.
    </p> : null}
    {button(progress.state === "failed")}
  </>;
  return <div className="run-elsewhere__download">
    {body}
    {start.isError ? <ErrorState error={start.error} /> : null}
  </div>;
}

function Files({ data }: { data: RemoteRunMistral }) {
  const label = "The pinned Mistral files";
  return <details>
    <summary>The {data.files.length} files, each with its size and SHA-256</summary>
    <TableScroll label={label}>
      <table className="data-table">
        <caption className="visually-hidden">{label}</caption>
        <thead><tr><th scope="col">File</th><th scope="col">Size</th><th scope="col">SHA-256</th></tr></thead>
        <tbody>
          {data.files.map(file => <tr key={file.name}>
            <th scope="row"><code>{file.name}</code></th>
            <td className="num">{formatCount(file.bytes)} bytes</td>
            <td><code>{file.sha256}</code></td>
          </tr>)}
        </tbody>
      </table>
    </TableScroll>
    <p>{data.not_downloaded}</p>
  </details>;
}

function loss(value: number | null): string {
  return value === null ? "not measured" : formatNumber(value, { digits: 3 });
}

/** "28 December 2026 at 10:00 UTC" from the run's ISO time; the text as it came when it is not a time. */
function started(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  const day = date.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
  const time = date.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", timeZone: "UTC" });
  return `${day} at ${time} UTC`;
}

function Run({ run }: { run: MistralRun }) {
  return <li>
    <code>{run.id}</code>{run.started_at ? `, started ${started(run.started_at)}` : ""} · saved steps {run.steps.join(", ")}
    {" "}· held-back loss {loss(run.held_back_loss_before)} before, {loss(run.held_back_loss_after)} after
    {run.seconds !== null ? <> · <span className="num">{formatNumber(run.seconds, { digits: 0 })}</span> s in all</> : null}
  </li>;
}

export function MistralSection() {
  const query = useQuery({
    ...remoteRunMistralQuery,
    refetchInterval: (current) => (["downloading", "verifying"].includes(current.state.data?.progress.state ?? "") ? 2000 : false),
  });
  let body;
  if (query.isPending) body = <Loading label="Reading Mistral's download" />;
  else if (query.isError) body = <ErrorState error={query.error} retry={() => void query.refetch()} />;
  else {
    const data = query.data;
    const { recipe } = data.commands;
    body = <>
      <p>
        The smallest real path needs the base's own weights here: {data.files.length} files of <code>{data.model}</code>,
        {" "}{formatBytes(data.total_bytes)}, from {data.host} at <GlossaryTerm term="Revision">revision</GlossaryTerm> <code>{data.revision.slice(0, 8)}</code>, under the licence {data.licence}.
        {" "}The lab checks each file's size and <GlossaryTerm term="Checksum (SHA-256)">SHA-256</GlossaryTerm> before it uses it.
        {" "}Each file is asked for at its pinned address, with no <GlossaryTerm term="Hub token">token</GlossaryTerm> and no account;
        {" "}huggingface.co may pass the request on to another address, its file storage for the large files, which the lab
        {" "}follows only to a public https address.
      </p>
      <p>
        Disk: <span className="num">{gib(data.free_bytes)}</span> free now.
        {data.files_state === "ready"
          ? <> The downloaded files take <span className="num">{gib(data.total_bytes)}</span> ({formatBytes(data.total_bytes)}).</>
          : <> The download takes <span className="num">{gib(data.total_bytes)}</span> ({formatBytes(data.total_bytes)}) and would
            leave <span className="num">{gib(data.free_after_bytes)}</span>; it must leave at least {gib(data.keep_free_bytes)} free.</>}
      </p>
      <DownloadState data={data} />
      <Files data={data} />
      <h3>Train an adapter on it</h3>
      <p>
        The lab does not start this training itself yet: run these commands in a terminal once the files are downloaded and
        checked. The first loads the model and makes one update, and reports its time and the peak memory; the second
        makes {recipe.updates} updates on the lab's authored support-desk examples, a rank-{recipe.adapter.r} adapter on
        {" "}{recipe.adapter.target_modules.join(" and ")} with the weights frozen in {recipe.dtype} on the GPU (<GlossaryTerm term="MPS">MPS</GlossaryTerm>),
        and saves it at steps {recipe.save_steps.join(", ")}. Each stops by itself if the computer runs short of memory. The one probe
        {" "}tried, on the owner's Mac on 28 December 2026 while it was busy with other work, was stopped by that check while the
        {" "}model was loading, with 14.5 GB of the GPU's memory in use; on Apple silicon that is the computer's own
        {" "}<GlossaryTerm term="Unified memory">memory</GlossaryTerm>. So no Mistral update's time, <GlossaryTerm term="Loss">loss</GlossaryTerm> or memory has been measured.
      </p>
      <pre className="run-elsewhere__command"><code>{data.commands.probe}</code></pre>
      <pre className="run-elsewhere__command"><code>{data.commands.train}</code></pre>
      <h3>Saved Mistral runs</h3>
      {data.runs.runs.length === 0
        ? <Empty title="No Mistral runs yet" hint="A run appears here, and under Your saved adapters, once the training command has finished." />
        : <>
          <ul className="run-elsewhere__saved">{data.runs.runs.map(run => <Run key={run.id} run={run} />)}</ul>
          <p>Each saved step can be exported under Export (local), below. <Link to={GUIDE}>The guide to running an adapter elsewhere</Link> follows
            {" "}one step from here to Workers AI.</p>
        </>}
      {data.runs.unreadable ? <p className="section__note">
        <span className="num">{formatCount(data.runs.unreadable)}</span> run {data.runs.unreadable === 1 ? "folder is" : "folders are"} not
        listed: unfinished, or not of this recipe.
      </p> : null}
    </>;
  }
  return <section className="run-elsewhere__section" aria-labelledby="run-elsewhere-mistral">
    <h2 id="run-elsewhere-mistral">Mistral 7B on this computer</h2>
    {body}
  </section>;
}
