import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { api, ApiError } from "../../api/client";
import { Explained } from "../../components/ControlHelp";
import { ErrorState } from "../../components/StateViews";
import { focusIsLost } from "../../components/focusKeeper";
import { describedBy } from "../../components/GenerationSettings";
import { TableScroll } from "../../components/TableScroll";
import { guideHref } from "../../content/guideSlugs";
import { runPath } from "../../api/runQueries";
import {
  count, decision, ENROL_COMMAND, fileName, inStepOrder, kindName, removals, sameFiles, size, stepOrder,
  type Applied, type Checked, type FinishedRecords, type Policy, type Preview, type Proposal, type SavedFile, type Settled,
} from "./retention";
import { LimitMeter, SavedStepsPicture } from "./SavedStepsPicture";

const pageSize = 25;
export const retentionGuide = guideHref("docs/saved-file-limits.md");

const placementText = {
  settled: "Storage was settled when checked.",
  offline: "This location is disconnected.",
  archived: "These saves are in the archive.",
  moving: "A storage or save operation is unfinished.",
  unresolved: "Some files differ from the recorded inventory.",
};

function SavedFileTable({ entries, policy, finished }: { entries: SavedFile[]; policy: Policy; finished: boolean }) {
  const [shown, setShown] = useState(pageSize);
  if (!entries.length) return <p>This run has no saved files yet. Saves appear here once training writes them.</p>;
  const rows = inStepOrder(entries);
  return <>
    <TableScroll label="Saved files">
      <table className="data-table retention-table">
        <caption className="visually-hidden">Saved files, in step order</caption>
        <thead><tr><th scope="col">Step</th><th scope="col">Kind</th><th scope="col">Would be</th>
          <th scope="col" className="data-table__num">Size</th><th scope="col">Size is</th><th scope="col">Why</th></tr></thead>
        <tbody>
          {rows.slice(0, shown).map(file => {
            const { word, why } = decision(file, policy, finished);
            // Each cell names its column (`data-label`): on a phone a row becomes one block and the header is hidden.
            return <tr key={`${file.format}-${file.step}`}>
              <td className="data-table__num" data-label="Step">{count(file.step)}</td>
              <td data-label="Kind">{kindName(file.format)}</td>
              <td className="retention-table__word" data-label="Would be">{word === "Remove" ? <strong>Removed</strong> : "Kept"}</td>
              <td className="data-table__num" data-label="Size">{file.bytes == null ? "Unknown" : size(file.bytes)}</td>
              <td data-label="Size is">{file.byte_source === "measured" ? "Measured now" : file.byte_source === "recorded" ? "Last recorded" : "Unknown"}</td>
              <td data-label="Why">{why}</td>
            </tr>;
          })}
        </tbody>
      </table>
    </TableScroll>
    {rows.length > shown && <button className="button button--small" type="button" data-no-explain="paging" onClick={() => setShown(shown + pageSize)}>
      Show more saved files
    </button>}
  </>;
}

/** The list a confirmation names: each file, its size and the total. */
function FileList({ files }: { files: { format: SavedFile["format"]; step: number; bytes?: number | null }[] }) {
  return <ul className="retention-files">
    {files.map(file => <li key={`${file.format}-${file.step}`}>
      {fileName(file)}{file.bytes != null && <> · <span className="num">{size(file.bytes)}</span></>}
    </li>)}
  </ul>;
}

type Pending = { proposal: Proposal; turningOff: boolean; changed: boolean };

export function RetentionPreview({ runId, placementVersion, runStatus }: { runId: string; placementVersion: string; runStatus?: string }) {
  const id = useId();
  const opener = useRef<HTMLButtonElement>(null);
  const reviewButton = useRef<HTMLButtonElement>(null);
  const checkButton = useRef<HTMLButtonElement>(null);
  const checkAgainButton = useRef<HTMLButtonElement>(null);
  const checkedNote = useRef<HTMLParagraphElement>(null);
  // The check's button and its result replace each other; the focus follows when it was on the one that left.
  const followCheck = useRef<"note" | "button" | null>(null);
  const backToReview = useRef(false);
  const question = useRef<HTMLHeadingElement>(null);
  const outcome = useRef<HTMLHeadingElement>(null);
  const inFlight = useRef<AbortController | null>(null);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>();
  const [observation, setObservation] = useState<{ preview: Preview; placementVersion: string }>();
  const stale = observation != null && observation.placementVersion !== placementVersion;
  const preview = stale ? undefined : observation?.preview;
  const [target, setTarget] = useState("");
  const [final, setFinal] = useState(true);
  const [checked, setChecked] = useState<Checked>();
  const [privateRefused, setPrivateRefused] = useState(false);
  const [pending, setPending] = useState<Pending>();
  const [applied, setApplied] = useState<Applied>();
  const [settled, setSettled] = useState<Settled>();
  const [records, setRecords] = useState<FinishedRecords>();
  const [actionError, setActionError] = useState<unknown>();
  const proposed = Number(target);
  const validTarget = /^[1-9][0-9]*$/.test(target) && Number.isSafeInteger(proposed);
  // An empty field is not a mistake yet; anything else that cannot be a limit says why, read with the field.
  const targetProblem = target === "" || validTarget ? undefined : /^[1-9][0-9]*$/.test(target)
    ? `That is more than this screen can count exactly: type at most ${size(Number.MAX_SAFE_INTEGER)}, in digits only.`
    : "Type a whole number of bytes above zero, in digits only and not starting with 0: for example 1000000, not 1,000,000 or 1e6.";
  const submittedLimit = preview?.preview_policy.mode === "limit_bytes" ? preview.preview_policy : undefined;
  const held = preview?.totals.held;
  const removable = preview?.totals.removable.exact_bytes;
  const retained = preview?.totals.retained.exact_bytes;
  const enrolled = preview?.enrolled === true;
  const canLimit = preview != null && preview.supports_policy && preview.policy_status !== "suspended";
  const finished = runStatus === "finished";
  const formPolicy: Policy | undefined = validTarget
    // The starting save is always kept (the planner ignores keep_initial), so the screen always asks to keep it.
    ? { version: 1, mode: "limit_bytes", limit_bytes: proposed, keep_initial: true, keep_final: final } : undefined;
  useEffect(() => () => inFlight.current?.abort(), []);
  // A check is held by the server for its own lifetime only; forget it here when it lapses.
  useEffect(() => {
    if (!checked) return;
    const timer = window.setTimeout(() => {
      if (document.activeElement === checkedNote.current) followCheck.current = "button";
      setChecked(undefined);
    }, checked.expires_in_seconds * 1000);
    return () => window.clearTimeout(timer);
  }, [checked]);
  useLayoutEffect(() => {
    const target = followCheck.current === "note" ? checkedNote.current : followCheck.current === "button" ? checkButton.current : null;
    followCheck.current = null;
    target?.focus();
  }, [checked]);
  useEffect(() => {
    if (pending) question.current?.focus();
    else if (backToReview.current) { backToReview.current = false; reviewButton.current?.focus(); }
  }, [pending]);
  // The outcome takes the focus before paint, so nothing can move it in between.
  useLayoutEffect(() => { if (applied || settled || records) outcome.current?.focus(); }, [applied, settled, records]);

  async function request<T>(address: string, body: object, done: (value: T) => void, failed: (error: unknown) => void) {
    if (inFlight.current) return;
    const controller = new AbortController();
    inFlight.current = controller;
    setLoading(true);
    try {
      const result = await api.post<T>(`${runPath(runId)}/retention/${address}`, body, { signal: controller.signal });
      if (inFlight.current === controller) done(result);
    } catch (problem) {
      if (inFlight.current === controller) failed(problem);
    } finally {
      if (inFlight.current === controller) { inFlight.current = null; setLoading(false); }
    }
  }
  const withCheck = (body: object) => checked ? { ...body, check: checked.check } : body;

  function look(policy?: Policy) {
    setOpen(true);
    setError(undefined);
    void request<Preview>("preview", withCheck(policy ? { policy } : {}), result => {
      setObservation({ preview: result, placementVersion });
      const recorded = result.recorded_policy;
      if (!policy && recorded?.mode === "limit_bytes" && target === "") {
        setTarget(String(recorded.limit_bytes));
        setFinal(recorded.keep_final);
      }
    }, problem => { setObservation(undefined); setError(problem); });
  }
  function checkContinuation(confirmPrivate: boolean) {
    setActionError(undefined);
    void request<Checked>("check", { confirm_private: confirmPrivate }, result => {
      // The pressed button is about to go: its result takes the focus, unless the person moved it elsewhere.
      const away = document.activeElement;
      if (focusIsLost() || away === checkButton.current || away === checkAgainButton.current) {
        followCheck.current = "note";
      }
      setPrivateRefused(false);
      setChecked(result);
    }, problem => {
      setPrivateRefused(problem instanceof ApiError && problem.status === 403);
      setActionError(problem);
    });
  }
  function review(policy: Policy, turningOff: boolean) {
    setActionError(undefined);
    setApplied(undefined);
    setSettled(undefined);
    const shown = preview ? removals(preview) : [];
    void request<Proposal>("propose", withCheck({ policy }), result => {
      setObservation({ preview: result.preview, placementVersion });
      setPending({ proposal: result, turningOff, changed: !turningOff && !sameFiles(shown, removals(result.preview)) });
    }, setActionError);
  }
  function confirmApply() {
    if (!pending) return;
    setActionError(undefined);
    void request<Applied>("apply", { token: pending.proposal.token }, result => {
      setPending(undefined);
      setApplied(result);
      // Read the files again once this request has finished, to show what is left.
      queueMicrotask(() => look());
    }, problem => { setPending(undefined); setActionError(problem); });
  }
  function finishInterrupted() {
    setActionError(undefined);
    void request<Settled>("settle", withCheck({}), result => {
      setSettled(result);
      queueMicrotask(() => look());
    }, setActionError);
  }
  function finishRecords() {
    setActionError(undefined);
    setRecords(undefined);
    void request<FinishedRecords>("finish-records", {}, result => {
      setRecords(result);
      queueMicrotask(() => look());
    }, setActionError);
  }
  function keepFiles() {
    setPending(undefined);
    backToReview.current = true;
  }
  function close() {
    inFlight.current?.abort();
    inFlight.current = null;
    setOpen(false);
    setLoading(false);
    setError(undefined);
    setObservation(undefined);
    setPending(undefined);
    setApplied(undefined);
    setSettled(undefined);
    setRecords(undefined);
    setActionError(undefined);
    // The opener remains mounted even when the panel is open.
    opener.current?.focus();
  }

  const toRemove = pending ? removals(pending.proposal.preview) : [];
  const removeBytes = toRemove.reduce((sum, file) => sum + (file.bytes ?? 0), 0);
  const pendingPolicy = pending?.proposal.preview.preview_policy;

  return <div className="retention-preview">
    <button ref={opener} className="button button--small" type="button" aria-expanded={open} data-no-explain="view"
      onClick={() => { if (open) close(); else look(); }}>Preview saved files</button>
    {open && <section className="storage-card" aria-labelledby={id} onKeyDown={event => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      if (pending) keepFiles(); else close();
    }}>
      <h4 id={id}>Saved files and their limit</h4>
      <p className="retention-lead">While a run trains, the lab writes the model to disk at chosen steps. A <strong>full checkpoint</strong> holds
        everything needed to carry on training: the weights, the optimiser’s running averages and where the random batches had
        got to. A <strong>snapshot</strong> holds the weights alone: enough to look inside the model at that step, not to carry
        on. A limit removes older saves you no longer need, but only the files you preview and then confirm. Nothing is ever
        removed on its own. <Link to={retentionGuide}>Read how saved-file limits work</Link></p>
      {loading && <p role="status">Working on this run’s saved files…</p>}
      {error != null && <ErrorState error={error} />}
      {stale && !loading && <p role="status">This run or its location changed. Check the current files again.</p>}

      {applied && <div className="retention-result" role="group" aria-labelledby={id + "-result"}>
        <h5 ref={outcome} tabIndex={-1} id={id + "-result"}>{applied.removed.length
          ? `Removed ${count(applied.removed.length)} ${applied.removed.length === 1 ? "file" : "files"}, ${size(applied.removed_bytes)}`
          : "No files removed"}</h5>
        {applied.removed.length > 0 && <FileList files={stepOrder(applied.removed)} />}
        <p>{applied.policy.mode === "limit_bytes"
          ? `This run’s recorded limit is now ${size(applied.policy.limit_bytes)}. It is used only when you press Review removal again; nothing is removed on its own.`
          : "This run now keeps every saved file."}{applied.removed.length > 0 && " Each size is the file’s length measured just before it was removed."}</p>
        {applied.stopped && <>
          <ErrorState error={new ApiError({ status: 0, ...applied.stopped })} />
          {applied.not_removed.length > 0 && <><p>The removal stopped there, so these confirmed files were kept:</p><FileList files={stepOrder(applied.not_removed)} /></>}
        </>}
      </div>}
      {settled && <div className="retention-result" role="group" aria-labelledby={id + "-settled"}>
        <h5 ref={outcome} tabIndex={-1} id={id + "-settled"}>{settled.restored ? "The file was put back" : "The interrupted removal is finished"}</h5>
        <p>{settled.restored
          ? "The removal had not got far enough to need finishing, so the file is back under its own name and nothing was removed."
          : "The one file it had started to remove is gone. No other file was touched."}</p>
      </div>}

      {records && <div className="retention-result" role="group" aria-labelledby={id + "-records"}>
        <h5 ref={outcome} tabIndex={-1} id={id + "-records"}>{records.left.length ? "Some records were left as they were" : "The save records are finished"}</h5>
        {records.finished.length > 0 && <><p>Finished, because each save is still exactly the file its record describes:</p><FileList files={records.finished} /></>}
        {records.left.length > 0 && <><p>Left with their unfinished marker, because the save or its record no longer matches. The lab does not guess; the files stay as they are:</p><FileList files={records.left} /></>}
      </div>}

      {preview && <>
        <p><strong>{applied?.removed.length ? "Showing the files now." : "No files deleted by this preview."}</strong> {placementText[preview.placement]}</p>
        {!enrolled && <div className="note retention-enrol">
          <p><strong>Removing files is switched off for this lab’s data folder.</strong> This panel can still read and preview,
            and deletes nothing. Switching it on is called <em>enrolling</em> the data folder: a one-time record the lab keeps at
            the top of the folder that lets this lab, and only this lab, remove saved files you confirm. Only the owner can do
            it, by hand, with the lab stopped. Nothing in the lab or the browser can. From the lab’s folder in a Terminal:</p>
          <pre className="retention-command"><code>{ENROL_COMMAND}</code></pre>
          <p>There is no way to undo it from the browser. <Link to={retentionGuide + "#switch-it-on"}>Read what enrolment does first</Link></p>
        </div>}
        {preview.interrupted_removal && <div className="note retention-interrupted" role="group" aria-labelledby={id + "-interrupted"}>
          <h5 id={id + "-interrupted"}>A removal was interrupted</h5>
          <p>{preview.interrupted_removal === "snapshot"
            ? "A removal of a snapshot of this run did not finish, and the lab could not finish it on its own, because something about the file or its record had changed. The lab keeps the record and does not guess."
            : "A removal of a full checkpoint of this run did not finish. The lab never finishes it on its own: first Check continued training, then Finish the interrupted removal."}
            {" "}Until it is finished, no other removal can start.</p>
          {enrolled && <div className="storage-actions">
            <Explained action="storage.retention.settle">
              {control => <button className="button button--small" type="button" {...control} disabled={loading}
                onClick={finishInterrupted}>Finish the interrupted removal</button>}
            </Explained>
          </div>}
        </div>}

        {(preview.unfinished_records?.length ?? 0) > 0 && <div className="note retention-interrupted" role="group" aria-labelledby={id + "-unfinished"}>
          <h5 id={id + "-unfinished"}>A save&apos;s record was left unfinished</h5>
          <p>When the lab saves a file it also writes a small record saying the lab wrote it, then removes a marker that says the record is being written.
            The lab stopped between the two for:</p>
          <FileList files={preview.unfinished_records ?? []} />
          <p>The saved files themselves are complete and the run opens and continues as before. While a marker is there the lab treats this run&apos;s
            storage as unfinished, so it previews no removals for it. Finishing checks that each save is still exactly the file its record describes,
            then writes its record again in full and removes the marker. No saved file is removed, moved or changed.</p>
          {enrolled && <div className="storage-actions">
            <Explained action="storage.retention.finish_records">
              {control => <button className="button button--small" type="button" {...control} disabled={loading}
                onClick={finishRecords}>Finish the save records</button>}
            </Explained>
          </div>}
        </div>}

        <SavedStepsPicture preview={preview} />
        <LimitMeter preview={preview} />
        <ul className="retention-preview-summary">
          {held && <li>{held.exact_bytes === null && "Current total unavailable. "}
            {size(held.measured_bytes)} measured in {count(preview.entries.length)} saved {preview.entries.length === 1 ? "file" : "files"}.
            {held.recorded_files > 0 && ` ${size(held.recorded_bytes)} last recorded for ${count(held.recorded_files)} files.`}
            {held.unknown_files > 0 && ` ${count(held.unknown_files)} files have unknown sizes.`}</li>}
          {submittedLimit && <>
            <li>Previewed limit {size(submittedLimit.limit_bytes)}.</li>
            <li>{retained == null ? "A kept total could not be determined." : `${size(retained)} would be kept.`}</li>
            <li>{removable == null ? "A removable total could not be determined."
              : `${size(removable)} could be removed under this preview.`}</li>
            {preview.protected_excess_bytes != null && preview.protected_excess_bytes > 0 &&
              <li>{size(preview.protected_excess_bytes)} above the limit must be kept anyway.</li>}
          </>}
          {preview.policy_status === "suspended" && <li>The recorded policy cannot be read. The preview keeps all saved files.</li>}
          {preview.policy_status !== "suspended" && !preview.supports_policy && <li>A byte limit is unavailable for this run or location.</li>}
          {preview.policy_status === "keep_all_default" && preview.supports_policy && <li>This run keeps every saved file: no limit is recorded.</li>}
          {preview.recorded_policy?.mode === "limit_bytes" && <li>Recorded limit {size(preview.recorded_policy.limit_bytes)}.</li>}
          {preview.recorded_policy?.mode === "limit_bytes" && !preview.recorded_policy.keep_initial &&
            <li>This run’s recorded limit asks to remove the starting save. The lab keeps it anyway: the starting save is always kept.</li>}
          {preview.continuation === "verified" && <li>Continued training is checked, so an older full checkpoint can be offered for removal.</li>}
        </ul>
        {preview.estimate && <details>
          <summary>Estimated sizes for future saves</summary>
          <dl>
            <dt>Starting checkpoint</dt><dd>{size(preview.estimate.initial_bytes)}</dd>
            <dt>Later checkpoint</dt><dd>{size(preview.estimate.checkpoint_bytes)}</dd>
            <dt>Snapshot</dt><dd>{size(preview.estimate.snapshot_bytes)}</dd>
          </dl>
        </details>}
        <SavedFileTable entries={preview.entries} policy={preview.preview_policy} finished={finished} />

        {canLimit && <form className="storage-form" onSubmit={event => {
          event.preventDefault();
          if (formPolicy && !loading) look(formPolicy);
        }}>
          <Explained id="storage.retention.limit" live={held ? <p>{size(held.measured_bytes)} measured in this run’s saved files when last checked.</p> : undefined}>
            {control => <>{/* The problem sits outside the label, so the field keeps its name and reads the problem as its description. */}
            <label className="field">Proposed limit in bytes
              <input {...control} type="text" inputMode="numeric" autoComplete="off" value={target} maxLength={16}
                aria-invalid={targetProblem ? true : undefined} aria-describedby={describedBy(control, targetProblem && id + "-limit-problem")}
                onChange={event => setTarget(event.target.value)} />
            </label>
            {targetProblem && <p className="field__help retention-limit-problem" id={id + "-limit-problem"}>{targetProblem}</p>}</>}
          </Explained>
          <p>The starting save (step 0, the model before its first training update) is always kept. Lessons read it: the
            first-batch lesson takes the first update again from it, and before-and-after comparisons score it against a later step.</p>
          <Explained id="storage.retention.keep_final">
            {control => <label className="retention-preview-option"><input {...control} type="checkbox" checked={final} onChange={event => setFinal(event.target.checked)} /> Keep the final full checkpoint</label>}
          </Explained>
          <div className="storage-actions">
            <Explained action="storage.retention.preview">
              {control => <button className="button button--small" {...control} disabled={!validTarget || loading} type="submit">Preview this limit</button>}
            </Explained>
          </div>
        </form>}

        {canLimit && enrolled && <div className="retention-step">
          <h5>Older full checkpoints</h5>
          {finished
            ? <p>This run is finished, so all of its full checkpoints are kept. Only its snapshots can be removed.</p>
            : <>
              <p>A full checkpoint is what training continues from. The lab keeps every one of them until it has checked, in a
                fresh process on the CPU, that the newest full checkpoint holds everything needed to carry on and that the next
                training update made from it gives finite numbers.
                The lab holds a passed check for 60 seconds. A run that trains on a graphics
                processor (MPS or CUDA) keeps all of its full checkpoints, because the check runs on the CPU only.</p>
              {checked
                ? <p ref={checkedNote} tabIndex={-1} role="status">Checked: the full checkpoint at step {count(checked.step)} passed. Held for {count(checked.expires_in_seconds)} seconds from when it passed: preview the limit again to see what it allows.</p>
                : <div className="storage-actions">
                  <Explained action="storage.retention.check">
                    {control => <button ref={checkButton} className="button button--small" type="button" {...control} disabled={loading}
                      onClick={() => checkContinuation(false)}>Check continued training</button>}
                  </Explained>
                  {privateRefused && <Explained action="storage.retention.check_private">
                    {control => <button ref={checkAgainButton} className="button button--small" type="button" {...control} disabled={loading}
                      onClick={() => checkContinuation(true)}>Check again, reading private text</button>}
                  </Explained>}
                </div>}
            </>}
        </div>}

        {canLimit && enrolled && !pending && <div className="retention-step">
          <h5>Apply</h5>
          <p>Review removal asks the lab for a fresh preview of the limit above and holds exactly its list for you to confirm.
            Nothing is removed until you confirm.</p>
          <div className="storage-actions">
            <Explained action="storage.retention.propose">
              {control => <button ref={reviewButton} className="button button--small" type="button" {...control} disabled={!formPolicy || loading}
                onClick={() => { if (formPolicy) review(formPolicy, false); }}>Review removal</button>}
            </Explained>
            {preview.recorded_policy?.mode === "limit_bytes" && <Explained action="storage.retention.turn_off">
              {control => <button className="button button--small" type="button" {...control} disabled={loading}
                onClick={() => review({ version: 1, mode: "keep_all" }, true)}>Turn the limit off</button>}
            </Explained>}
          </div>
        </div>}
      </>}

      {pending && <div className={toRemove.length ? "storage-confirm confirm-block" : "storage-confirm confirm-block confirm-block--keeps"} role="group" aria-labelledby={id + "-question"}>
        <h5 className="confirm-block__title" ref={question} id={id + "-question"} tabIndex={-1}>{pending.turningOff
          ? "Turn the limit off and keep every saved file?"
          : toRemove.length
            ? `Remove ${count(toRemove.length)} ${toRemove.length === 1 ? "file" : "files"}, ${size(removeBytes)}?`
            : "Record this limit? No file would be removed."}</h5>
        {pending.changed && <p><strong>The files changed since your last preview.</strong> This is the current list, and the only one that can be removed.</p>}
        {toRemove.length > 0 && <FileList files={toRemove} />}
        <p>{pending.turningOff || pendingPolicy?.mode !== "limit_bytes"
          ? "Keep all is recorded for this run and nothing is removed."
          : !toRemove.length
            ? <>The limit {size(pendingPolicy.limit_bytes)} is recorded for this run and no file is removed. A later review
              under it can still offer removals; each needs your confirmation.</>
            : <>Exactly these files are removed, one at a time, each checked again just before. The limit {size(pendingPolicy.limit_bytes)} is recorded
            for this run. A removed file cannot be brought back. If anything about a file changed, the removal stops there and the rest are kept.</>}
          {" "}This confirmation lasts {count(pending.proposal.expires_in_seconds)} seconds; after that, review again.</p>
        <div className="storage-actions">
          <Explained action="storage.retention.apply">
            {control => <button className="button button--small button--primary" type="button" {...control} disabled={loading}
              onClick={confirmApply}>Confirm and apply</button>}
          </Explained>
          <button className="button button--small" type="button" data-no-explain="disclosure" disabled={loading} onClick={keepFiles}>Keep the files</button>
        </div>
      </div>}
      {actionError != null && <ErrorState error={actionError} />}
      <div className="storage-actions">
        <button className="button button--small" type="button" data-no-explain="view" disabled={loading} onClick={() => look()}>Check current files again</button>
        <button className="button button--small" type="button" data-no-explain="disclosure" onClick={close}>Close saved-file preview</button>
      </div>
    </section>}
  </div>;
}
