import { useMutation, useQueryClient } from "@tanstack/react-query";
import { type ReactNode, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { api, ApiError } from "../../api/client";
import { reloadAfterReset } from "../../api/resetNavigation";
import { Explained } from "../../components/ControlHelp";
import { ErrorState, Loading } from "../../components/StateViews";
import { guideForSettings } from "../../content/guideSlugs";
import { RESET_IN_CONTAINER_COMMAND } from "./resetCommand";

type Preview = { token: string; data_dir: string; entries: { path: string; label: string; count?: number }[]; confirmation: string };

/**
 * The refusal's hint with the command it names set as code a person can select and copy (a lab in a
 * container names the command that deletes lab data from inside it); otherwise the hint as sent.
 */
function hintWithCommand(error: unknown): ReactNode | undefined {
  const hint = error instanceof ApiError ? error.hint : null;
  const at = hint ? hint.indexOf(RESET_IN_CONTAINER_COMMAND) : -1;
  if (!hint || at < 0) return undefined;
  return <>{hint.slice(0, at)}<code>{RESET_IN_CONTAINER_COMMAND}</code>{hint.slice(at + RESET_IN_CONTAINER_COMMAND.length)}</>;
}

/** Preview is fetched only on request, and a failed deletion always needs a new one. */
export function ResetData() {
  const client = useQueryClient();
  const [plan, setPlan] = useState<Preview | null>(null);
  const [confirmation, setConfirmation] = useState("");
  const sending = useRef(false);
  const previewButton = useRef<HTMLButtonElement>(null);
  const restorePreviewFocus = useRef(false);
  function closePreview() {
    restorePreviewFocus.current = true;
    setPlan(null);
    setConfirmation("");
  }
  const preview = useMutation({
    networkMode: "always", retry: false,
    mutationFn: () => api.get<Preview>("/api/settings/reset-preview"),
    onSuccess: saved => {
      setConfirmation(""); setPlan(saved);
    },
  });
  const remove = useMutation({
    networkMode: "always", retry: false,
    mutationFn: (body: { token: string; confirmation: string }) => api.post("/api/settings/reset", body),
    onSuccess: async () => {
      await client.cancelQueries();
      client.clear();
      // Drop selections, chat text and models kept in this page's memory as well.
      reloadAfterReset();
    },
    onError: closePreview,
    onSettled: () => { sending.current = false; },
  });
  // Refused because this page is on another computer (the reset deletes the gateway's records, which
  // answer this computer only): asking again from here would be refused again, so the button stays off.
  const elsewhere = [preview.error, remove.error].some(e => e instanceof ApiError && e.code === "reset_this_computer_only");
  const previewDisabled = preview.isPending || remove.isPending || remove.isSuccess || elsewhere;
  useLayoutEffect(() => {
    // After a refusal, the button can return before the deletion request settles.
    if (plan || previewDisabled || !restorePreviewFocus.current) return;
    previewButton.current?.focus();
    restorePreviewFocus.current = false;
  }, [plan, previewDisabled]);
  return <section className="section settings-card" aria-labelledby="settings-reset">
    <h2 className="section__title" id="settings-reset">Delete lab data</h2>
    <p>Permanently delete the lab’s datasets, tokenisers, runs, uploaded copies, downloads, recorder evidence and saved settings. This cannot be undone.</p>
    <p>Original source files, Outpost, external archives, the app’s code and unrecognised files in the data folder are kept. Your browser’s colour theme is kept. Files on named storage locations are kept too, including downloaded files, encoded tokens and saved weights. Reset removes their local catalogue entries and folder connections. Back up the local catalogue if you need to use these runs again.</p>
    <p><Link to={guideForSettings.reset}>Read what deleting lab data removes</Link></p>
    <p><Link to={guideForSettings.storage}>Read how to archive and restore saved steps</Link></p>
    {!plan && <Explained action="settings.reset.preview">
      {control => <div><button ref={previewButton} type="button" className="button" {...control} disabled={previewDisabled}
        onClick={() => { remove.reset(); preview.mutate(); }}>Preview deletion</button></div>}
    </Explained>}
    {preview.isPending && <Loading label="Reading the deletion preview" />}
    {preview.isError && <ErrorState error={preview.error} hint={hintWithCommand(preview.error)} />}
    {remove.isError && <ErrorState error={remove.error} hint={hintWithCommand(remove.error)} />}
    {plan && <>
      <p>Only these entries inside <code>{plan.data_dir}</code> will be removed:</p>
      {plan.entries.length > 0 && <p className="section__note">Each entry is a folder or file the server recognised in this preview. Where a session count is shown, it belongs to that entry.</p>}
      {plan.entries.length ? <ul>{plan.entries.map(entry => <li key={entry.path}>{entry.label} (<code>{entry.path}</code>)
        {entry.path === "captures" && entry.count !== undefined && <span> · {entry.count} saved recorder {entry.count === 1 ? "session" : "sessions"}</span>}</li>)}</ul>
        : <p>There is no saved lab data to delete.</p>}
      <p>Stop the recorder setup, stop training and cancel dataset jobs and downloads first. The server refuses deletion while work is running. If data changes after this preview, you must preview it again.</p>
      <Explained id="settings.reset.confirmation">
        {control => <label className="field">
          <span className="field__label">{`Type ${plan.confirmation} to confirm`}</span>
          <input {...control} className="field__input" value={confirmation} autoFocus autoComplete="off" spellCheck={false} disabled={remove.isPending}
            onChange={event => setConfirmation(event.target.value)} />
        </label>}
      </Explained>
      <Explained action="settings.reset.delete">
        {control => <div className="settings-reset-actions">
          <button type="button" className="button" data-no-explain="disclosure" disabled={remove.isPending} onClick={closePreview}>Keep my data</button>
          <button type="button" className="button button--danger" {...control} disabled={remove.isPending || remove.isSuccess || !plan.entries.length || confirmation !== plan.confirmation}
            onClick={() => {
              if (sending.current || confirmation !== plan.confirmation) return;
              sending.current = true;
              remove.mutate({ token: plan.token, confirmation });
            }}>Permanently delete lab data</button>
        </div>}
      </Explained>
    </>}
    {remove.isPending && <Loading label="Deleting local lab data" />}
    {remove.isSuccess && <p role="status">Lab data deleted. Reloading Settings…</p>}
  </section>;
}
