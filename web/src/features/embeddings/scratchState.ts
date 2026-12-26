import { useIsMutating } from "@tanstack/react-query";
import { useCallback, useLayoutEffect, useRef, useState } from "react";
import { useLiveEvents } from "../../api/events";
import type { RunInfo } from "../../api/types";
import { runActionKey } from "../../api/runQueries";
import { archiveOffline } from "../../components/ArchiveNotice";

export function settledEncoder(run: RunInfo) {
  return run.status === "finished" || run.status === "stopped";
}

export function fullStep(value: string | null): number | null {
  if (value === null || !/^(0|[1-9][0-9]*)$/.test(value)) return null;
  const step = Number(value);
  return Number.isSafeInteger(step) ? step : null;
}

export function useSavedEvidence<T>(run: RunInfo, steps: (number | null)[], permission: string) {
  const continuing = useIsMutating({ mutationKey: runActionKey(run.id), exact: true,
    predicate: mutation => mutation.state.variables === "continue" }) > 0;
  const [transfer, setTransfer] = useState(false);
  const offline = archiveOffline(run);
  const busy = continuing || transfer || run.checkpoint_operation_pending === true;
  const scope = JSON.stringify([run.id, run.status, run.archived, run.archive_connected, run.checkpoint_location_connected,
    run.config.checkpoint_location_id, busy, permission, steps.map(step => [step, step !== null && run.checkpoints.includes(step)])]);
  const current = useRef<AbortController | null>(null);
  type State = { status: "idle" | "pending" | "stale" } | { status: "ready"; value: T } | { status: "error"; error: unknown };
  const [state, setState] = useState<State>({ status: "idle" });
  const previousScope = useRef(scope);

  const clear = useCallback((invalidate = false) => {
    current.current?.abort();
    current.current = null;
    setState(before => invalidate && before.status !== "idle" ? { status: "stale" } : { status: "idle" });
  }, []);
  useLayoutEffect(() => {
    if (previousScope.current !== scope) {
      previousScope.current = scope;
      clear(true);
    }
  }, [scope, clear]);
  useLayoutEffect(() => () => {
    current.current?.abort();
    current.current = null;
  }, []);
  useLiveEvents(event => {
    if (!("run_id" in event) || event.run_id !== run.id) return;
    if (event.type === "storage.progress") {
      setTransfer(event.status === "running");
      clear(true);
    } else if (event.type === "run.status" || (event.type === "run.checkpoint" && steps.includes(event.step))) {
      clear(true);
    }
  }, { onResync: () => { setTransfer(false); clear(true); } });

  async function submit(task: (signal: AbortSignal) => Promise<T>) {
    if (current.current || offline || busy) return;
    const controller = new AbortController();
    current.current = controller;
    setState({ status: "pending" });
    try {
      const value = await task(controller.signal);
      if (current.current === controller) setState({ status: "ready", value });
    } catch (error) {
      if (current.current === controller) setState({ status: "error", error });
    } finally {
      if (current.current === controller) current.current = null;
    }
  }

  const shown: State = previousScope.current === scope ? state : { status: state.status === "idle" ? "idle" : "stale" };
  return { state: shown, clear, submit, busy, offline };
}
