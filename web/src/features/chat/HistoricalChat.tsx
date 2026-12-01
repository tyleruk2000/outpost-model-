import { useLayoutEffect, useRef } from "react";
import { Link } from "react-router";
import type { RunInfo } from "../../api/types";
import { Empty } from "../../components/StateViews";
import { clearChatHandoff, microscopeChatPath, type ChatHandoff } from "./chatHandoff";
import { RecordedChatConsent } from "./RecordedChatConsent";
import { RecordedChatEvidence } from "./RecordedChatEvidence";
import { Transcript } from "./Transcript";

export function MissingChatHandoff() {
  return <Empty title="Recorded reply unavailable"
    hint="The reply was kept temporarily in the original tab. A reload, expiry or leaving the reply can clear it. Open Chat to choose a reply that is still on screen or start a new conversation."
    action={<Link className="button" to="/chat">Open Chat</Link>} />;
}

export function HistoricalChat({ receipt, run }: { receipt: ChatHandoff; run?: RunInfo }) {
  const resume = useRef<HTMLAnchorElement>(null);
  useLayoutEffect(() => { resume.current?.focus(); }, [receipt.key]);
  return <RecordedChatConsent receipt={receipt} run={run}>
    <RecordedChatEvidence point={receipt.point} historical actions={<>
      <Link ref={resume} className="button" to={microscopeChatPath(receipt.key)}>Open this piece in the model microscope</Link>
      <Link className="button" to="/chat" onClick={clearChatHandoff}>Start a new conversation</Link>
    </>} />
    <details>
      <summary>Read the recorded conversation</summary>
      <Transcript turns={receipt.turns} plain selection={receipt.selected} onSelect={() => undefined} onRetry={null} historical />
    </details>
  </RecordedChatConsent>;
}
