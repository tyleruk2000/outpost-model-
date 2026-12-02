import { useLocation, useNavigate, useSearchParams } from "react-router";
import { exploreChatPath, getChatHandoff, microscopeChatPath, openChatHandoff, playbackChatPath, type ChatDestination } from "./chatHandoff";
import type { TokenRef, Turn } from "./conversation";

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
    void Promise.resolve(navigate({ search: origin.toString(), hash }, { replace: true })).then(() => {
      if (getChatHandoff()?.key === outcome.key) return navigate(next);
    });
  };
}
