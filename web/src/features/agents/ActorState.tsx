/**
 * The agent's state folder, always shown for the chosen agent: whether a process holds it
 * now, every file with its size and SHA-256 read from disk, and each file's content on
 * request (GET .../files/<file>, which reads the file and sends nothing to Ollama).
 */
import { useLayoutEffect, useRef, useState } from "react";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { formatBytes, formatCount, formatNumber, formatTime } from "../../components/format";
import { shortId } from "../../components/recordNames";
import { type ActorFile, type ActorView, actorFilePath, useActorFile } from "./actorApi";

/** The sentence the design promises and the server's tests check: asleep, the server holds nothing but the files. */
export const KEEPS_NOTHING = "The lab’s server keeps nothing of this agent between wakes; the next wake reads these files.";

const awakeFor = (view: ActorView) => view.held ? Math.max(0, (Date.parse(view.now) - Date.parse(view.held.started_at)) / 1000) : 0;

/** "Held by a process: none", or the wake's process and how long it has been awake, in plain words for each state. */
export function ProcessLine({ view }: { view: ActorView }) {
  if (view.state === "awake" && view.held) return <p className="ag-actor__process">
    <strong>Held by a process: {view.held.pid ? `process ${view.held.pid}` : "a process that is starting"}, awake for{" "}
      {formatNumber(awakeFor(view), { digits: 1, minDigits: 1 })} s</strong> (wake {view.held.wake}, measured on the lab’s clock).
    {" "}It reads the files, writes each change back as it goes, and exits when the mailbox is empty or it has handled 4 messages.</p>;
  if (view.state === "locked") return <p className="ag-actor__process"><strong>Held by another process
    {view.lock.pid ? ` (process ${view.lock.pid})` : ""}.</strong> It holds this agent’s <code>.lock</code> file, so the lab starts no wake of it.
    A wake started by a lab that stopped checks every 50 ms for that lab and ends itself once it is gone; wait for it, then wake the agent.</p>;
  return <p className="ag-actor__process"><strong>Held by a process: none.</strong>{" "}
    {view.state === "damaged" ? "No process exists for this agent, and a wake is refused until the damaged file is dealt with."
      : <>The agent is <GlossaryTerm term="Hibernation">asleep</GlossaryTerm>: no process exists for it, and the lab’s server holds nothing of it beyond its files.</>}</p>;
}

function FileContent({ name, file, onClose }: { name: string; file: ActorFile; onClose: () => void }) {
  const content = useActorFile(name, file.file, file.sha256 ?? "none");
  const heading = useRef<HTMLHeadingElement>(null);
  useLayoutEffect(() => { heading.current?.focus(); }, [file.file]);
  return <section className="ag-block" aria-labelledby="ag-actor-file">
    <h3 id="ag-actor-file" ref={heading} tabIndex={-1}>{file.name}, read from disk</h3>
    <p className="ag-note">Read with <code>GET {actorFilePath(name, file.file)}</code>: the file’s bytes as they are now{content.dataUpdatedAt
      ? `, at ${formatTime(new Date(content.dataUpdatedAt).toISOString())}` : ""}. Reading sends nothing to Ollama.</p>
    {content.isPending ? <Loading label={`Reading ${file.name}`} />
      : content.isError ? <ErrorState error={content.error} retry={() => void content.refetch()} />
        : !content.data ? <Empty title="This file is empty" />
          : <pre className="ag-pre" tabIndex={0} aria-label={`The content of ${file.name}`}>{content.data}</pre>}
    <button type="button" className="button button--small" data-no-explain="view" onClick={onClose}>Hide the file</button>
  </section>;
}

/** The folder: the process line, every file, and the sentence about what the server keeps. */
export function ActorState({ view }: { view: ActorView }) {
  const name = view.actor?.name ?? "";
  const [open, setOpen] = useState<string | null>(null);
  const opened = view.files.find(f => f.file === open && f.bytes != null);
  const back = useRef<string | null>(null);
  const close = () => {
    const was = back.current;
    setOpen(null);
    // Give focus back to the button that opened the file, found by its file, so a re-render after a poll cannot lose it.
    requestAnimationFrame(() => document.querySelector<HTMLButtonElement>(`[data-actor-file="${was}"]`)?.focus());
  };
  return <div className="ag-stack">
    <ProcessLine view={view} />
    {view.damaged.length > 0 && <p className="ag-verdict ag-verdict--danger" role="note">Damaged: {view.damaged.join(", ")}. The lab could not read
      {view.damaged.length === 1 ? " this file" : " these files"} as an agent’s state (not valid, too large, or a link), so a wake is refused before
      any call. You can read {view.damaged.length === 1 ? "it" : "them"} below or delete the agent.</p>}
    <TableScroll label="The agent’s files">
      <table className="data-table teaching-table ag-table">
        <caption>The agent’s files on disk: sizes and SHA-256 measured now ({formatBytes(view.sizes.total ?? 0)} in all)</caption>
        <thead><tr><th scope="col">File</th><th scope="col">Bytes</th><th scope="col"><GlossaryTerm term="Checksum">SHA-256</GlossaryTerm> (first 12)</th>
          <th scope="col">Content</th></tr></thead>
        <tbody>{view.files.map(f => <tr key={f.name} aria-selected={f.file === open ? true : undefined}>
          <th scope="row"><code>{f.path ?? f.name}</code>{f.damaged ? " (damaged)" : ""}{f.file === "journal" ? " (the unfinished turn’s journal)" : ""}</th>
          <td className="data-table__num">{f.bytes == null ? "Not written yet" : formatCount(f.bytes)}</td>
          <td><code>{f.sha256 ? shortId(f.sha256, "digest") : "—"}</code></td>
          <td>{f.bytes == null ? "—" : <button type="button" className="button button--small" data-no-explain="view" data-actor-file={f.file}
            aria-pressed={f.file === open} aria-label={`Show the content of ${f.path ?? f.name}`}
            onClick={() => { back.current = f.file; setOpen(f.file === open ? null : f.file); }}>Show</button>}</td></tr>)}</tbody>
      </table>
    </TableScroll>
    <p>{KEEPS_NOTHING}</p>
    {opened && <FileContent name={name} file={opened} onClose={close} />}
  </div>;
}
