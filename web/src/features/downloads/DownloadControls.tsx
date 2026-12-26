import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useId, useRef, useState } from "react";
import { api } from "../../api/client";
import type { Download, DownloadState } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { ErrorState } from "../../components/StateViews";
import "./download-controls.css";

type Action = "pause" | "resume" | "retry" | "cancel" | "remove";
type Confirmation = "cancel" | "remove";

const mainAction: Partial<Record<DownloadState, Action>> = {
  queued: "pause",
  running: "pause",
  verifying: "pause",
  paused: "resume",
  needs_attention: "retry",
};

/** The buttons that ask first: named apart from the confirming buttons, which do the work. */
const asks: Record<Confirmation, string> = {
  cancel: "Cancel download…",
  remove: "Remove from history…",
};

const questions: Record<Confirmation, string> = {
  cancel: "Cancel this download?",
  remove: "Remove this download from history?",
};

interface ControlProps {
  download: Download;
  onRemoved?: () => void;
  onLeaveGroup?: () => void;
}

export function DownloadControls({ download, onRemoved, onLeaveGroup }: ControlProps) {
  const client = useQueryClient();
  const [confirming, setConfirming] = useState<Confirmation | null>(null);
  const opener = useRef<HTMLButtonElement>(null);
  const question = useRef<HTMLHeadingElement>(null);
  const questionId = useId();
  const path = `/api/downloads/${encodeURIComponent(download.id)}`;
  const mutation = useMutation({
    mutationFn: (action: Action) => action === "remove" ? api.delete(path) : api.post(`${path}/${action}`),
    onSuccess: async (_answer, action) => {
      setConfirming(null);
      if (action === "remove") onRemoved?.();
      if (action === "remove" || action === "cancel" || action === "retry") onLeaveGroup?.();
      await client.invalidateQueries({ queryKey: ["downloads"] });
    },
  });

  useEffect(() => {
    if (confirming) question.current?.focus();
  }, [confirming]);

  useEffect(() => {
    if (!onLeaveGroup && mutation.isSuccess && mutation.variables === "cancel") opener.current?.focus();
  }, [onLeaveGroup, mutation.isSuccess, mutation.variables]);

  const dismiss = () => {
    setConfirming(null);
    mutation.reset();
    opener.current?.focus();
  };

  const primary = download.damaged ? undefined : mainAction[download.state];
  const finished = download.state === "completed" || download.state === "cancelled";
  const destructive = finished ? "remove" : "cancel";
  const busy = mutation.isPending;

  return (
    <div className="download-controls">
      <div className="download-controls__buttons">
        {primary === "pause" && <Explained action="downloads.item.pause">
          {control => <button type="button" className="button button--small" {...control} disabled={busy || confirming !== null} onClick={() => mutation.mutate("pause")}>Pause</button>}
        </Explained>}
        {primary === "resume" && <Explained action="downloads.item.resume">
          {control => <button type="button" className="button button--small" {...control} disabled={busy || confirming !== null} onClick={() => mutation.mutate("resume")}>Resume</button>}
        </Explained>}
        {primary === "retry" && <Explained action="downloads.item.retry">
          {control => <button type="button" className="button button--small" {...control} disabled={busy || confirming !== null} onClick={() => mutation.mutate("retry")}>Retry</button>}
        </Explained>}
        {destructive === "cancel" ? <Explained action="downloads.item.ask_cancel">
          {control => <button
            ref={opener}
            type="button"
            className="button button--small"
            {...control}
            disabled={busy}
            aria-expanded={confirming !== null}
            onClick={() => {
              mutation.reset();
              setConfirming(destructive);
              question.current?.focus();
            }}
          >
            {asks[destructive]}
          </button>}
        </Explained> : <Explained action="downloads.item.ask_remove">
          {control => <button
            ref={opener}
            type="button"
            className="button button--small"
            {...control}
            disabled={busy}
            aria-expanded={confirming !== null}
            onClick={() => {
              mutation.reset();
              setConfirming(destructive);
              question.current?.focus();
            }}
          >
            {asks[destructive]}
          </button>}
        </Explained>}
      </div>
      {confirming ? (
        <div className="download-controls__confirm confirm-block" role="group" aria-labelledby={questionId} onKeyDown={(event) => {
          if (event.key === "Escape" && !busy) {
            event.preventDefault();
            dismiss();
          }
        }}>
          <h3 className="confirm-block__title" id={questionId} ref={question} tabIndex={-1}>{questions[confirming]}</h3>
          <p>
            {confirming === "cancel" ? "Cancelling removes the part already downloaded, if there is one."
              : "Removing this entry deletes the file if it is still in the downloads folder."}
          </p>
          <div className="download-controls__buttons">
            {confirming === "cancel" ? <Explained action="downloads.item.cancel">
              {control => <button type="button" className="button button--small download-controls__destructive" {...control} disabled={busy} onClick={() => mutation.mutate("cancel")}>Cancel download</button>}
            </Explained> : <Explained action="downloads.item.remove">
              {control => <button type="button" className="button button--small download-controls__destructive" {...control} disabled={busy} onClick={() => mutation.mutate("remove")}>Remove from history</button>}
            </Explained>}
            <button type="button" className="button button--small" data-no-explain="disclosure" disabled={busy} onClick={dismiss}>Keep this download</button>
          </div>
          {busy ? <p role="status">{confirming === "cancel" ? "Cancelling…" : "Removing…"}</p> : null}
        </div>
      ) : null}
      {mutation.isError ? <ErrorState error={mutation.error} /> : null}
    </div>
  );
}
