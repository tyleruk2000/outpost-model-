import { useCallback, useEffect, useRef, useState } from "react";
import { FRAME_MS } from "../../runs/index.saves";

export type PlaybackFrame = Readonly<{
  step: number;
  format: "checkpoint" | "snapshot";
  stamp?: string;
  revision?: string;
}>;

export type PlaybackPosition = Readonly<{ session: number; index: number }>;
export type PlaybackReadiness = "pending" | "ready" | "failed";

export interface PlaybackOptions {
  scope: string;
  navigation: string;
  position?: PlaybackPosition;
  readiness: PlaybackReadiness;
  open: (frame: PlaybackFrame, position: PlaybackPosition) => void;
}

type Pending = { position: PlaybackPosition; ready: () => void };
type Session = {
  controller: AbortController;
  navigation: string;
  pending?: Pending;
};
type Status = "idle" | "inventory" | "opening" | "showing";
let nextSession = 0;

function matchesPosition(a: PlaybackPosition | undefined, b: PlaybackPosition | undefined) {
  return a !== undefined && b?.session === a.session && b.index === a.index;
}

function untilReady(session: Session, position: PlaybackPosition, open: () => void) {
  const { signal } = session.controller;
  return new Promise<void>((resolve, reject) => {
    signal.throwIfAborted();
    const stop = () => reject(signal.reason);
    signal.addEventListener("abort", stop, { once: true });
    session.pending = { position, ready: () => {
      signal.removeEventListener("abort", stop);
      resolve();
    } };
    open();
  });
}

function dwell(signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    signal.throwIfAborted();
    const timer = window.setTimeout(() => {
      signal.removeEventListener("abort", stop);
      resolve();
    }, FRAME_MS);
    function stop() {
      window.clearTimeout(timer);
      reject(signal.reason);
    }
    signal.addEventListener("abort", stop, { once: true });
  });
}

export function useSavedPlayback(options: PlaybackOptions) {
  const { scope, navigation, position, readiness } = options;
  const latest = useRef(options);
  latest.current = options;
  const current = useRef<Session | undefined>(undefined);
  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState<unknown>();
  const [endedAt, setEndedAt] = useState<number>();

  const pause = useCallback(() => {
    current.current?.controller.abort();
    current.current = undefined;
    setStatus("idle");
  }, []);

  useEffect(() => {
    setStatus("idle");
    setError(undefined);
    setEndedAt(undefined);
    return () => {
      current.current?.controller.abort();
      current.current = undefined;
    };
  }, [scope]);

  useEffect(() => {
    const session = current.current;
    if (!session) return;
    const expected = session.pending?.position;
    const matching = matchesPosition(expected, position);
    if (session.navigation !== navigation) {
      if (!matching) {
        pause();
        setEndedAt(undefined);
        return;
      }
      session.navigation = navigation;
    }
    if (matching && readiness === "failed") pause();
    if (matching && readiness === "ready") session.pending?.ready();
  }, [navigation, pause, position, readiness]);

  async function start(inventory: (signal: AbortSignal) => Promise<readonly PlaybackFrame[]>) {
    if (current.current) return;
    const session: Session = { controller: new AbortController(), navigation };
    const { signal } = session.controller;
    current.current = session;
    setStatus("inventory");
    setError(undefined);
    setEndedAt(undefined);
    try {
      const frames = await inventory(signal);
      signal.throwIfAborted();
      if (frames.length < 2) return;
      const identifier = ++nextSession;
      for (const [index, frame] of frames.entries()) {
        setStatus("opening");
        const position = { session: identifier, index };
        await untilReady(session, position, () => latest.current.open(frame, position));
        signal.throwIfAborted();
        setStatus("showing");
        await dwell(signal);
      }
      setEndedAt(frames.at(-1)?.step);
    } catch (cause) {
      if (!signal.aborted) setError(cause);
    } finally {
      if (current.current === session) {
        current.current = undefined;
        setStatus("idle");
      }
    }
  }

  return { start, pause, status, error, endedAt, playing: status !== "idle",
    activeFrame: matchesPosition(current.current?.pending?.position, position) };
}
