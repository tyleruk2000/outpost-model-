import { useEffect, useId, useRef, useState } from "react";
import { api } from "../../api/client";
import { Explained } from "../../components/ControlHelp";
import { ErrorState } from "../../components/StateViews";
import { runPath } from "../runs/queries";

type Limit = { version: 1; mode: "limit_bytes"; limit_bytes: number; keep_initial: boolean; keep_final: boolean };
type Policy = Limit | { version: 1; mode: "keep_all" };
type Totals = { measured_bytes: number; recorded_bytes: number; recorded_files: number; unknown_files: number; exact_bytes: number | null };
type SavedFile = {
  format: "checkpoint" | "snapshot";
  step: number;
  bytes: number | null;
  byte_source: "measured" | "recorded" | "unknown";
  eligible: boolean;
  protected: string[];
  would_remove: boolean;
};
type Preview = {
  placement: "settled" | "offline" | "archived" | "moving" | "unresolved";
  supports_policy: boolean;
  policy_status: "keep_all_default" | "recorded" | "suspended";
  recorded_policy: Policy | null;
  preview_policy: Policy;
  entries: SavedFile[];
  totals: { held: Totals; retained: Totals; removable: Totals };
  protected_excess_bytes: number | null;
  estimate: { initial_bytes: number; checkpoint_bytes: number; snapshot_bytes: number } | null;
};

const pageSize = 25;
const numbers = new Intl.NumberFormat("en-GB");
const size = (value: number) => Number.isSafeInteger(value)
  ? `${numbers.format(value)} ${value === 1 ? "byte" : "bytes"}` : "Size exceeds this view’s precision";

const placementText = {
  settled: "Storage was settled when checked.",
  offline: "This location is disconnected.",
  archived: "These saves are in the archive.",
  moving: "A storage or save operation is unfinished.",
  unresolved: "Some files differ from the recorded inventory.",
};
const protectionText: Record<string, string> = {
  unregistered: "Ownership is unavailable",
  unknown_owner: "Ownership is unknown",
  offline: "Location is disconnected",
  unresolved: "Saved file is unresolved",
  unverifiable: "Saved file could not be checked",
  unsupported: "Outside retention scope",
  placement_unsettled: "Storage is unsettled or archived",
  inventory_unmeasured: "Inventory has unmeasured files",
  publication_unsettled: "Latest save is unsettled",
  published: "Current publication",
  latest_full: "Newest full checkpoint",
  usable_full: "Verified continuation checkpoint",
  continuation_unverified: "Continuation still needs verification",
  initial: "Starting checkpoint or snapshot",
  final: "Finished run’s final checkpoint",
  operation: "In use by a lab operation",
  browser: "Protected by a browser tab",
};

function SavedFileList({ entries }: { entries: SavedFile[] }) {
  const [shown, setShown] = useState(pageSize);
  if (!entries.length) return <p>No saved files are listed.</p>;
  return <details>
    <summary>Saved files ({numbers.format(entries.length)})</summary>
    <ul className="retention-preview-files">
      {entries.slice(0, shown).map(file => <li key={`${file.format}-${file.step}`}>
        <span>{file.format === "checkpoint" ? "Checkpoint" : "Snapshot"} at step {numbers.format(file.step)} · {file.bytes === null
          ? "Size unknown" : `${size(file.bytes)} (${file.byte_source === "recorded" ? "last recorded" : "measured"})`}</span>
        {file.would_remove && <strong>Proposed for removal</strong>}
        {file.protected.length > 0 && <span>{file.protected.map(reason => protectionText[reason] ?? "Protection applies").join(" · ")}</span>}
      </li>)}
    </ul>
    {entries.length > shown && <button className="button button--small" type="button" data-no-explain="paging" onClick={() => setShown(shown + pageSize)}>
      Show more saved files
    </button>}
  </details>;
}

export function RetentionPreview({ runId, placementVersion }: { runId: string; placementVersion: string }) {
  const id = useId();
  const opener = useRef<HTMLButtonElement>(null);
  const inFlight = useRef<AbortController | null>(null);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>();
  const [observation, setObservation] = useState<{ preview: Preview; placementVersion: string }>();
  const stale = observation != null && observation.placementVersion !== placementVersion;
  const preview = stale ? undefined : observation?.preview;
  const [target, setTarget] = useState("");
  const [initial, setInitial] = useState(true);
  const [final, setFinal] = useState(true);
  const proposed = Number(target);
  const validTarget = /^[1-9][0-9]*$/.test(target) && Number.isSafeInteger(proposed);
  const submittedLimit = preview?.preview_policy.mode === "limit_bytes" ? preview.preview_policy : undefined;
  const held = preview?.totals.held;
  const removable = preview?.totals.removable.exact_bytes;
  const retained = preview?.totals.retained.exact_bytes;
  useEffect(() => () => inFlight.current?.abort(), []);

  async function check(policy?: Policy) {
    if (inFlight.current) return;
    const controller = new AbortController();
    inFlight.current = controller;
    setOpen(true);
    setLoading(true);
    setError(undefined);
    try {
      const result = await api.post<Preview>(`${runPath(runId)}/retention/preview`, policy ? { policy } : {},
        { signal: controller.signal });
      if (inFlight.current === controller) setObservation({ preview: result, placementVersion });
    } catch (error) {
      if (inFlight.current === controller) { setObservation(undefined); setError(error); }
    } finally {
      if (inFlight.current === controller) { inFlight.current = null; setLoading(false); }
    }
  }
  function close() {
    inFlight.current?.abort();
    inFlight.current = null;
    setOpen(false);
    setLoading(false);
    setError(undefined);
    setObservation(undefined);
    // The opener remains mounted even when the panel is open.
    opener.current?.focus();
  }

  return <div className="retention-preview">
    <button ref={opener} className="button button--small" type="button" aria-expanded={open} data-no-explain="view"
      onClick={() => { if (open) close(); else void check(); }}>Preview saved files</button>
    {open && <section className="storage-card" aria-labelledby={id} onKeyDown={event => {
      if (event.key === "Escape") { event.preventDefault(); close(); }
    }}>
      <h4 id={id}>Saved-file preview</h4>
      {loading && <p role="status">Checking saved files…</p>}
      {error != null && <ErrorState error={error} />}
      {stale && !loading && <p role="status">This run or its location changed. Check the current files again.</p>}
      {preview && <>
        <p><strong>No files deleted.</strong> {placementText[preview.placement]}</p>
        <ul className="retention-preview-summary">
          {held && <li>{held.exact_bytes === null && "Current total unavailable. "}
            {size(held.measured_bytes)} measured.
            {held.recorded_files > 0 && ` ${size(held.recorded_bytes)} last recorded for ${numbers.format(held.recorded_files)} files.`}
            {held.unknown_files > 0 && ` ${numbers.format(held.unknown_files)} files have unknown sizes.`}</li>}
          {submittedLimit && <>
            <li>Preview target {size(submittedLimit.limit_bytes)}.</li>
            <li>{retained == null ? "A retained total could not be determined." : `${size(retained)} would be kept.`}</li>
            <li>{removable == null ? "A removable total could not be determined."
              : `${size(removable)} could be removed under this preview.`}</li>
            {preview.protected_excess_bytes != null && preview.protected_excess_bytes > 0 &&
              <li>{size(preview.protected_excess_bytes)} above the proposed limit are protected.</li>}
          </>}
          {preview.policy_status === "suspended" && <li>The recorded policy cannot be read. The preview keeps all saved files.</li>}
          {preview.policy_status !== "suspended" && !preview.supports_policy && <li>A byte limit is unavailable for this run or location.</li>}
          {preview.policy_status === "keep_all_default" && preview.supports_policy && <li>The run’s default is to keep all saved files.</li>}
          {preview.recorded_policy?.mode === "limit_bytes" && <li>Recorded byte limit {size(preview.recorded_policy.limit_bytes)}.</li>}
        </ul>
        {preview.estimate && <details>
          <summary>Estimated sizes for future saves</summary>
          <dl>
            <dt>Starting checkpoint</dt><dd>{size(preview.estimate.initial_bytes)}</dd>
            <dt>Later checkpoint</dt><dd>{size(preview.estimate.checkpoint_bytes)}</dd>
            <dt>Snapshot</dt><dd>{size(preview.estimate.snapshot_bytes)}</dd>
          </dl>
        </details>}
        <SavedFileList entries={preview.entries} />
        {preview.supports_policy && preview.policy_status !== "suspended" &&
          <form className="storage-form" onSubmit={event => {
            event.preventDefault();
            if (validTarget && !loading) void check({ version: 1, mode: "limit_bytes", limit_bytes: proposed,
              keep_initial: initial, keep_final: final });
          }}>
            <Explained id="storage.retention.limit" live={held ? <p>{size(held.measured_bytes)} measured in this run’s saved files when last checked.</p> : undefined}>
              {control => <label className="field">Proposed limit in bytes
                <input {...control} type="text" inputMode="numeric" autoComplete="off" value={target} maxLength={16}
                  onChange={event => setTarget(event.target.value)} />
              </label>}
            </Explained>
            <Explained id="storage.retention.keep_initial">
              {control => <label className="retention-preview-option"><input {...control} type="checkbox" checked={initial} onChange={event => setInitial(event.target.checked)} /> Keep the starting save</label>}
            </Explained>
            <Explained id="storage.retention.keep_final">
              {control => <label className="retention-preview-option"><input {...control} type="checkbox" checked={final} onChange={event => setFinal(event.target.checked)} /> Keep the final full checkpoint</label>}
            </Explained>
            <div className="storage-actions">
              <Explained action="storage.retention.preview">
                {control => <button className="button button--small" {...control} disabled={!validTarget || loading} type="submit">Preview this limit</button>}
              </Explained>
            </div>
          </form>}
      </>}
      <div className="storage-actions">
        <button className="button button--small" type="button" data-no-explain="view" disabled={loading} onClick={() => void check()}>Check current files again</button>
        <button className="button button--small" type="button" data-no-explain="disclosure" onClick={close}>Close saved-file preview</button>
      </div>
    </section>}
  </div>;
}
