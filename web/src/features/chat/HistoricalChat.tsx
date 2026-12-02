import { useLayoutEffect, useRef } from "react";
import { Link } from "react-router";
import type { RunInfo } from "../../api/types";
import { Empty } from "../../components/StateViews";
import { clearChatHandoff, exploreChatPath, microscopeChatPath, playbackChatPath, type ChatHandoff } from "./chatHandoff";
import { RecordedChatConsent } from "./RecordedChatConsent";
import { RecordedChatEvidence } from "./RecordedChatEvidence";
import { PortableReplyExport } from "./PortableReplyActions";
import { Transcript } from "./Transcript";

export function MissingChatHandoff() {
  return <Empty title="Recorded reply unavailable"
    hint="The reply was kept temporarily in the original tab. Open Chat to choose another reply, reopen a saved reply file or start a new conversation."
    action={<Link className="button" to="/chat">Open Chat</Link>} />;
}

export function HistoricalChat({ receipt, run }: { receipt: ChatHandoff; run?: RunInfo }) {
  const resume = useRef<HTMLAnchorElement>(null);
  useLayoutEffect(() => { resume.current?.focus(); }, [receipt.key]);
  return <RecordedChatConsent receipt={receipt} run={run}>
    <RecordedChatEvidence point={receipt.point} historical imported={receipt.imported} actions={<>
      <Link ref={receipt.destination === "microscope" ? resume : undefined} className="button" to={microscopeChatPath(receipt.key)}>Open this piece in the model microscope</Link>
      <Link ref={receipt.destination === "explore" ? resume : undefined} className="button" to={exploreChatPath(receipt.key)}>Open this piece in Explore</Link>
      <Link ref={receipt.destination === "playback" ? resume : undefined} className="button" to={playbackChatPath(receipt.key)}>Play back this reply</Link>
      {receipt.destination === "continue" && <Link ref={resume} className="button" to={exploreChatPath(receipt.key, true)}>Continue this text in Explore</Link>}
      <Link className="button" to="/chat" onClick={clearChatHandoff}>Start a new conversation</Link>
    </>} />
    <PortableReplyExport receipt={receipt} />
    <details>
      <summary>Read the recorded conversation</summary>
      <Transcript turns={receipt.turns} plain selection={receipt.selected} onSelect={() => undefined} onRetry={null} historical />
    </details>
  </RecordedChatConsent>;
}
