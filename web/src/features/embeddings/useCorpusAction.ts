import { useEffect, useRef, useState } from "react";

type Action<T> = { status: "idle" | "pending" } | { status: "error"; error: unknown } | { status: "success"; value: T };
type Request = { controller: AbortController; abortable: boolean };

/** POST data stays in the current view. Ignore obsolete responses even if fetch has already resolved. */
export function useCorpusAction<T>() {
  const [state, setState] = useState<Action<T>>({ status: "idle" });
  const request = useRef<Request | null>(null);

  function abandon() {
    if (request.current?.abortable) request.current.controller.abort();
    request.current = null;
  }

  useEffect(() => () => {
    if (request.current?.abortable) request.current.controller.abort();
    request.current = null;
  }, []);

  function clear() {
    abandon();
    setState({ status: "idle" });
  }

  async function run(task: (signal: AbortSignal) => Promise<T>, options?: {
    abortable?: boolean;
    onSuccess?: (value: T) => void;
  }) {
    if (request.current) return;
    const current = { controller: new AbortController(), abortable: options?.abortable ?? true };
    request.current = current;
    setState({ status: "pending" });
    try {
      const value = await task(current.controller.signal);
      if (request.current === current) {
        setState({ status: "success", value });
        options?.onSuccess?.(value);
      }
    } catch (error) {
      if (request.current === current) setState({ status: "error", error });
    } finally {
      if (request.current === current) request.current = null;
    }
  }

  return { state, run, clear, pending: state.status === "pending" };
}
