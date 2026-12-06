import { useSyncExternalStore } from "react";
import { useLocation, useNavigate, useSearchParams } from "react-router";
import { exploreChatPath, getChatHandoff, microscopeChatPath, openChatHandoff, playbackChatPath, type ChatDestination } from "./chatHandoff";
import type { TokenRef, Turn } from "./conversation";

// The key of a reply being opened on another screen, from the moment Chat's own history
// entry is rewritten to that key until the destination has arrived. The destination's code
// may still be loading in between; Chat keeps its live view so the rewrite alone never
// swaps in the frozen reply, which Back is for.
let leaving: string | null = null;
const listeners = new Set<() => void>();

function setLeaving(key: string | null) {
  leaving = key;
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** The key of the reply Chat is handing to another screen right now, or null. */
export function useLeavingChatReply() {
  return useSyncExternalStore(subscribe, () => leaving);
}

export function useOpenChatReceipt(runId: string, step: number, consent: { scope: string; confirmed: boolean; blocked: boolean }) {
  const navigate = useNavigate();
  const { hash } = useLocation();
  const [search] = useSearchParams();
  return (turns: Turn[], selected: TokenRef, destination: ChatDestination, stop: () => void) => {
    if (consent.blocked) return "Confirm the private model to open this reply.";
    const outcome = openChatHandoff({ runId, step, turns, selected, consent, destination });
    if ("error" in outcome) return outcome.error;
    stop();
    const origin = new URLSearchParams(search);
    origin.set("reply", outcome.key);
    const next = destination === "microscope" ? microscopeChatPath(outcome.key)
      : destination === "playback" ? playbackChatPath(outcome.key) : exploreChatPath(outcome.key, destination === "continue");
    // The origin entry keeps only the key; Back reopens the frozen reply.
    setLeaving(outcome.key);
    void Promise.resolve(navigate({ search: origin.toString(), hash }, { replace: true })).then(() => {
      if (getChatHandoff()?.key === outcome.key) return navigate(next);
    }).finally(() => {
      if (leaving === outcome.key) setLeaving(null);
    });
  };
}
