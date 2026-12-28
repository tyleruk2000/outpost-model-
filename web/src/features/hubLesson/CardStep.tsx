/**
 * Step 1, read the card: the facts a model card gives, side by side for CLIPSeg (the
 * model this lesson runs) and SAM 3 (the gated model it explains), each with where it is
 * on the Hub page and why it matters; Check the Hub now; and CLIPSeg's files and the
 * example picture, each fetched only when the person presses its button. Everything in
 * the table is the manifest's record (`server/modellab/hub_lesson/manifest.json`).
 */
import type { ReactNode } from "react";
import { Link } from "react-router";
import { ApiError } from "../../api/client";
import { Explained } from "../../components/ControlHelp";
import { formatBytes, formatTime } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { modelSize, recordedDate, shortRevision } from "./format";
import { weightsNote } from "./measured";
import { useCheckHub, useLessonTransfer, useModelCard, useStartDownload } from "./queries";
import { CLIPSEG, SAM3, type FilesState, type HubCheck, type HubLessonStatus, type ModelFacts } from "../../api/types/hubLesson";

function gatedText(gated: ModelFacts["gated"]): string {
  if (gated === "manual") return "Yes: its owners approve each person’s request by hand";
  if (gated === "auto") return "Yes: access is granted once you sign in and agree";
  return "No";
}

function Licence({ facts }: { facts: ModelFacts }) {
  return <a href={facts.licence_url}>{facts.licence}</a>;
}

interface Row {
  fact: string;
  clipseg: ReactNode;
  sam3: ReactNode;
  where: string;
  why: string;
}

function factRows(clipseg: ModelFacts, sam3: ModelFacts): Row[] {
  const weights = clipseg.files.find((file) => file.name === "model.safetensors");
  return [
    { fact: "Repository", clipseg: <code>{clipseg.repository}</code>, sam3: <code>{sam3.repository}</code>,
      where: "The name at the top of the page: the owner, a slash, the model.",
      why: "The name the Python code passes to from_pretrained to load the model." },
    { fact: "Task", clipseg: <code>{clipseg.task_tag}</code>, sam3: <code>{sam3.task_tag}</code>,
      where: "A tag under the name.",
      why: "The kind of job: what goes in and what comes out." },
    { fact: "Library", clipseg: <code>{clipseg.library}</code>, sam3: <code>{sam3.library}</code>,
      where: "A tag under the name.",
      why: "The Python package whose classes load and run the model." },
    { fact: "Library version", clipseg: `${clipseg.minimum_transformers} or later`, sam3: `${sam3.minimum_transformers} or later`,
      where: "Not on the page: the first transformers release whose source has the model’s code.",
      why: "An older version cannot load the model. The lab’s environments use transformers 4.57.6." },
    { fact: "Gated", clipseg: gatedText(clipseg.gated), sam3: gatedText(sam3.gated),
      where: "A box at the top of the page asks you to sign in and agree before the files open.",
      why: "A gated model needs an account and approval before any file downloads." },
    { fact: "Licence", clipseg: <Licence facts={clipseg} />, sam3: <Licence facts={sam3} />,
      where: "A tag under the name.",
      why: "The terms on which you may use, change and share the model." },
    { fact: "Size",
      clipseg: <>{modelSize(clipseg.total_bytes)} in the {clipseg.files.length} files the lab downloads{weights ? <>; the weights, <code>{weights.name}</code>, are {modelSize(weights.bytes)}. {weightsNote()}</> : null}</>,
      sam3: <>{modelSize(sam3.total_bytes)}: its weights, <code>model.safetensors</code></>,
      where: "The Files and versions tab.",
      why: "What a download costs in disk space and time. The weights are almost all of it." },
    { fact: "Revision", clipseg: <code>{shortRevision(clipseg.revision)}</code>, sam3: <code>{shortRevision(sam3.revision)}</code>,
      where: "The Files and versions tab names the latest commit; its history lists the earlier ones.",
      why: "One exact set of files. The lab downloads CLIPSeg at this revision and checks every file against it." },
    { fact: "In this lab",
      clipseg: clipseg.runs_in_lab ? "Runs on step 3, Run it here" : `Not run in the lab: ${clipseg.reason_not_run ?? ""}`,
      sam3: sam3.runs_in_lab ? "Runs on step 3, Run it here" : <><strong>Not run in the lab.</strong> {sam3.reason_not_run}</>,
      where: "Not on the Hub page: the lab’s own record.",
      why: "Step 2 explains SAM 3’s example code beside CLIPSeg’s without running it." },
  ];
}

function FactsTable({ status }: { status: HubLessonStatus }) {
  const clipseg = status.models[CLIPSEG]!;
  const sam3 = status.models[SAM3]!;
  const caption = `What the two cards say. Recorded from the Hub on ${recordedDate(status.recorded_on)}.`;
  return <TableScroll label="What the two cards say">
    <table className="data-table hub-facts">
      <caption>{caption}</caption>
      <thead>
        <tr><th scope="col">Fact</th><th scope="col">CLIPSeg</th><th scope="col">SAM 3</th><th scope="col">Where it is on the Hub page</th><th scope="col">Why it matters</th></tr>
      </thead>
      <tbody>
        {factRows(clipseg, sam3).map((row) => <tr key={row.fact}>
          <th scope="row">{row.fact}</th><td>{row.clipseg}</td><td>{row.sam3}</td>
          <td className="hub-facts__where">{row.where}</td><td className="hub-facts__why">{row.why}</td>
        </tr>)}
      </tbody>
    </table>
  </TableScroll>;
}

const factValue = (value: unknown) => value === null || value === undefined ? "not given" : typeof value === "string" ? value : JSON.stringify(value);

function CheckResult({ result, status }: { result: HubCheck; status: HubLessonStatus }) {
  return <div className="hub-check__result" role="status">
    <p>Asked the Hub at {formatTime(result.checked_at)}.</p>
    {[CLIPSEG, SAM3].map((repository) => {
      const model = result.models[repository];
      const pinned = status.models[repository];
      if (!model || !pinned) return null;
      const name = repository === CLIPSEG ? "CLIPSeg" : "SAM 3";
      if (!model.reachable) return <div key={repository}>
        <h4>{name}</h4>
        <p>The Hub did not answer for this model. Its recorded facts still stand.</p>
      </div>;
      const moved = model.main_revision !== null && model.main_revision !== pinned.revision;
      const gatingChanged = model.facts.some((fact) => fact.name === "Gated" && !fact.same);
      return <div key={repository}>
        <h4>{name}</h4>
        <TableScroll label={`${name}: recorded and now`}>
          <table className="data-table">
            <caption>{name}: what the lab recorded and what the Hub says now</caption>
            <thead><tr><th scope="col">Fact</th><th scope="col">Recorded</th><th scope="col">Now</th><th scope="col">Result</th></tr></thead>
            <tbody>
              {model.facts.map((fact) => <tr key={fact.name}>
                <th scope="row">{fact.name}</th><td><code>{factValue(fact.recorded)}</code></td><td><code>{factValue(fact.now)}</code></td>
                <td>{fact.same ? "Unchanged" : <strong>Changed</strong>}</td>
              </tr>)}
            </tbody>
          </table>
        </TableScroll>
        {moved && <p>The Hub’s main branch is now at <code>{shortRevision(model.main_revision!)}</code>. The lab stays on the revision it checked, <code>{shortRevision(pinned.revision)}</code>.</p>}
        {repository === SAM3 && gatingChanged && <p>Running SAM 3 in the lab is still not built.</p>}
      </div>;
    })}
  </div>;
}

function CheckHub({ status }: { status: HubLessonStatus }) {
  const check = useCheckHub();
  return <section className="hub-panel" aria-labelledby="hub-check-title">
    <h3 id="hub-check-title">Is this still what the Hub says?</h3>
    <p>The table was read from the Hub on {recordedDate(status.recorded_on)}. A model’s page can change after that: a new <GlossaryTerm term="Revision">revision</GlossaryTerm>, another licence, gating added or removed.</p>
    <Explained action="hubLesson.card.check">
      {(control) => <button type="button" className="button" {...control} disabled={check.isPending} onClick={() => check.mutate()}>Check the Hub now</button>}
    </Explained>
    {check.isPending && <Loading label="Asking the Hub" />}
    {check.isError && <>
      <ErrorState error={check.error} />
      <p>The facts recorded on {recordedDate(status.recorded_on)} still stand.</p>
    </>}
    {check.isSuccess && <CheckResult result={check.data} status={status} />}
  </section>;
}

function Progress({ state, belongs, label, queued }: { state: FilesState; belongs: (key: string) => boolean; label: string; queued: string }) {
  const transfer = useLessonTransfer(state, belongs);
  if (!transfer || transfer.total === 0) return <p role="status">{queued}</p>;
  return <p className="hub-progress" role="status">
    <progress value={transfer.received} max={transfer.total} aria-label={label} />
    <span>{formatBytes(transfer.received)} of {formatBytes(transfer.total)}</span>
  </p>;
}

/** Why a download failed: Downloads' own error for a file that needs attention there, else
 * the lesson's (`file_downloads[kind].error`: a cancelled file, a copy that did not match,
 * no room to keep the files). */
function FailedTransfer({ state, belongs, lessonError }: { state: FilesState; belongs: (key: string) => boolean; lessonError: string | null }) {
  const transfer = useLessonTransfer(state, belongs);
  const error = transfer?.attention?.error ?? null;
  if (!error && lessonError) return <p>{lessonError}</p>;
  if (!error) return <p>Downloads gave up on a file. <Link to="/downloads">Downloads and tasks</Link> says why.</p>;
  const checksum = error.code === "checksum_mismatch" || error.code === "size_mismatch";
  return <>
    {checksum && <p><strong>Its SHA-256 did not match the recorded one, so Downloads deleted it.</strong> Remove and download again: press Try again.</p>}
    <p>{error.message}</p>
    {error.hint ? <p className="hub-quiet">{error.hint}</p> : null}
  </>;
}

/** A refusal from the download routes: not enough disk names its own title, as the design asks. */
function Refusal({ error }: { error: unknown }) {
  const disk = error instanceof ApiError && error.code === "disk_low";
  return <>{disk && <p className="hub-refusal-title"><strong>Not enough free disk</strong></p>}<ErrorState error={error} /></>;
}

/** In the lab's Docker container the server refuses both downloads (`downloads_off`). */
function TurnedOff({ size }: { size: string }) {
  return <p className="hub-off" role="note"><strong>Download turned off in the lab’s Docker container.</strong> The container has no <code>sandbox-exec</code>, the macOS tool that keeps the model’s process offline, and no <code>uv</code> for the script in step 4, so nothing here could use the files. Nothing is fetched ({size}). The facts and the code work as usual.</p>;
}

/** Without `sandbox-exec` (Linux) the files still serve the card and step 4's script. */
function NoSandbox() {
  return <p className="hub-off" role="note">This computer has no <code>sandbox-exec</code>, so step 3 cannot run CLIPSeg here. Once downloaded, the files still let this step show the card’s text, and step 4’s commands can run CLIPSeg on them from Terminal.</p>;
}

function ModelCardText() {
  const card = useModelCard(true);
  if (card.isPending) return <Loading label="Reading the card" />;
  if (card.isError) return <ErrorState error={card.error} retry={() => void card.refetch()} />;
  return <div className="hub-card">
    <p>The card itself, the file <code>README.md</code> ({formatBytes(new TextEncoder().encode(card.data.text).byteLength)}), shown as plain text: its links are shown, not opened.</p>
    <pre className="hub-card__text">{card.data.text}</pre>
    <p>This card is short. It points to the library’s documentation, where the example code is. Many cards are like this; the next step reads that code.</p>
  </div>;
}

function ModelFiles({ status }: { status: HubLessonStatus }) {
  const clipseg = status.models[CLIPSEG]!;
  const names = new Set(clipseg.files.map((file) => file.name));
  const belongs = (key: string) => names.has(key);
  const start = useStartDownload("download");
  const size = modelSize(clipseg.total_bytes);
  const state = status.model_files;
  const label = `Download CLIPSeg (${size})`;
  return <section className="hub-panel" aria-labelledby="hub-files-title">
    <h3 id="hub-files-title">CLIPSeg’s files</h3>
    {state === "absent" && <>
      <p className="hub-state">Not downloaded</p>
      <p>{clipseg.files.length} files, {size}, from huggingface.co at revision <code>{shortRevision(clipseg.revision)}</code>, under the licence <Licence facts={clipseg} />. The lab checks each file’s size and <GlossaryTerm term="Checksum (SHA-256)">SHA-256</GlossaryTerm> before it uses it; it downloads <code>model.safetensors</code>, not <code>pytorch_model.bin</code>. CLIPSeg needs no sign-in, so the lab sends no account details with the requests.</p>
      {status.downloads_off ? <TurnedOff size={size} /> : <>
        {!status.sandbox && <NoSandbox />}
        <Explained action="hubLesson.card.download">
          {(control) => <button type="button" className="button button--primary" {...control} disabled={start.isPending} onClick={() => start.mutate()}>{label}</button>}
        </Explained>
      </>}
    </>}
    {state === "downloading" && <>
      <p className="hub-state">Downloading</p>
      <Progress state={state} belongs={belongs} label="CLIPSeg’s files received" queued="Downloads has the files queued; progress appears here as they arrive." />
      <p>Pause or cancel it in <Link to="/downloads">Downloads and tasks</Link>.</p>
    </>}
    {state === "verifying" && <>
      <p className="hub-state">Checking</p>
      <p role="status">Every file has arrived; the lab is checking each one’s SHA-256 against the recorded one.</p>
    </>}
    {state === "ready" && <>
      <p className="hub-state hub-state--ready">Downloaded and checked</p>
      <ModelCardText />
    </>}
    {state === "failed" && <>
      <p className="hub-state hub-state--problem">The download did not finish</p>
      <FailedTransfer state={state} belongs={belongs} lessonError={status.file_downloads.model.error} />
      {!status.downloads_off && <Explained action="hubLesson.card.retry">
        {(control) => <button type="button" className="button" {...control} disabled={start.isPending} onClick={() => start.mutate()}>Try again</button>}
      </Explained>}
    </>}
    {state === "changed" && <>
      <p className="hub-state hub-state--problem">A file changed after it was checked</p>
      <p>The lab does not run files that differ from the ones it checked. Remove and download again: remove CLIPSeg’s folder in <Link to="/storage">Storage</Link>, then come back to this step and download it.</p>
    </>}
    {start.isError && <Refusal error={start.error} />}
  </section>;
}

function ExamplePicture({ status }: { status: HubLessonStatus }) {
  const picture = status.example_picture;
  const start = useStartDownload("picture");
  const state = status.picture;
  // The lesson's Downloads entries that are not one of the model's files (plan task 2 keys each by its file name).
  const belongs = (key: string) => !status.models[CLIPSEG]!.files.some((file) => file.name === key);
  return <section className="hub-panel" aria-labelledby="hub-picture-title">
    <h3 id="hub-picture-title">The example picture</h3>
    <p>The library’s example runs on one picture, and so does this lesson until you choose your own: “<a href={picture.source_page}>{picture.title}</a>” by {picture.author}, licensed <a href={picture.licence_url}>{picture.licence}</a>. The lab does not ship it.</p>
    <p className="hub-quiet">Its address: <code className="hub-address">{picture.url}</code> ({formatBytes(picture.bytes)}).</p>
    {state === "absent" && <>
      <p className="hub-state">Not fetched</p>
      {status.downloads_off ? <TurnedOff size={formatBytes(picture.bytes)} /> : <Explained action="hubLesson.card.fetch_picture">
        {(control) => <button type="button" className="button" {...control} disabled={start.isPending} onClick={() => start.mutate()}>Fetch the example picture</button>}
      </Explained>}
    </>}
    {state === "downloading" && <>
      <p className="hub-state">Fetching</p>
      <Progress state={state} belongs={belongs} label="The example picture received" queued="Downloads has the picture queued; its progress appears here as it arrives." />
    </>}
    {state === "verifying" && <><p className="hub-state">Checking</p><p role="status">The lab is checking the picture’s SHA-256 against the recorded one.</p></>}
    {state === "ready" && <p className="hub-state hub-state--ready">Fetched and checked. Step 3 can use it.</p>}
    {state === "failed" && <>
      <p className="hub-state hub-state--problem">The picture did not arrive</p>
      <FailedTransfer state={state} belongs={belongs} lessonError={status.file_downloads.picture.error} />
      {!status.downloads_off && <Explained action="hubLesson.card.retry_picture">
        {(control) => <button type="button" className="button" {...control} disabled={start.isPending} onClick={() => start.mutate()}>Try again</button>}
      </Explained>}
    </>}
    {state === "changed" && <>
      <p className="hub-state hub-state--problem">The picture changed after it was checked</p>
      <p>Remove and download again: remove it in <Link to="/storage">Storage</Link>, then fetch it again here.</p>
    </>}
    {start.isError && <Refusal error={start.error} />}
  </section>;
}

export function CardStep({ status }: { status: HubLessonStatus }) {
  return <div className="hub-card-step">
    <p className="hub-prose">A model’s page on the <GlossaryTerm term="Hugging Face Hub" /> opens on its <GlossaryTerm term="Model card">model card</GlossaryTerm>: a description its publisher writes, with tags above it that say what it does, which library loads it and under what licence. Below are the facts a card gives, for CLIPSeg, the model this lesson runs, beside SAM 3, the <GlossaryTerm term="Gated model">gated</GlossaryTerm> model it explains.</p>
    <FactsTable status={status} />
    <CheckHub status={status} />
    <ModelFiles status={status} />
    <ExamplePicture status={status} />
  </div>;
}
