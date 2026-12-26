import { useQuery } from "@tanstack/react-query";
import { Explained } from "../../components/ControlHelp";
import { useState } from "react";
import { Link, useSearchParams } from "react-router";
import { api, ApiError } from "../../api/client";
import { readOnlyRunsQuery } from "../../api/queries";
import type { ArchInfo, Token, TraceResult } from "../../api/types";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import {
  authoriseChatHandoff, chatReturnPath, exploreChatPath, microscopeChatPath, playbackChatPath, readChatHandoffKey,
  revokeChatHandoff, type ChatHandoff, useChatHandoff,
} from "../chat/chatHandoff";
import { idsUpTo } from "../chat/conversation";
import { MissingChatHandoff } from "../chat/HistoricalChat";
import { PortableReplyExport } from "../chat/PortableReplyActions";
import { matchesRecordedChatConsent, RecordedChatConsent } from "../chat/RecordedChatConsent";
import { RecordedChatEvidence } from "../chat/RecordedChatEvidence";
import { ReplyPlayback } from "../chat/ReplyPlayback";
import { MeasuredPath } from "../chat/ReplyWalkthrough";
import { archiveOffline } from "../../components/ArchiveNotice";
import { savedSteps } from "./state";
import { StepThrough } from "./StepThrough";

function useVerifiedRead<T>(receipt: ChatHandoff, operation: "inspect-token" | "check-point", ids: readonly number[] | null, requested: boolean) {
  const { point } = receipt;
  return useQuery({
    queryKey: ["chat", "recorded-explore", receipt.key, receipt.access, receipt.selected.turn, receipt.selected.step, receipt.consent.confirmed, operation],
    queryFn: async ({ signal }) => {
      if (!ids || !point.revision || !authoriseChatHandoff(receipt)) throw new Error("This recorded input is unavailable.");
      try {
        const result = await api.post<T>(`/api/chat/${operation}`, {
          run_id: point.runId, step: point.step, revision: point.revision, format: point.generation?.format, ids,
          ...(receipt.consent.confirmed ? { confirm_private: true } : {}),
        }, { signal });
        signal.throwIfAborted();
        if (!authoriseChatHandoff(receipt)) throw new Error("This recorded input is unavailable.");
        return result;
      } catch (error) {
        if (!signal.aborted && error instanceof ApiError && error.code === "private_training_data") revokeChatHandoff(receipt);
        throw error;
      }
    },
    enabled: requested && !!ids, retry: false, gcTime: 0, staleTime: Infinity,
  });
}

function RecordedTrace({ receipt, pause }: { receipt: ChatHandoff; pause?: () => void }) {
  const [requested, setRequested] = useState(false);
  const query = useVerifiedRead<TraceResult>(receipt, "inspect-token", receipt.point.window?.ids ?? null, requested);
  return <section className="section recorded-chat" aria-label="Reconstruct this decision">
    <h2 className="section__title">Reconstruct this decision</h2>
    <p>A new CPU calculation reads the exact retained IDs and checks the original saved revision. Attention shows how it mixes the input positions.</p>
    {!requested ? <Explained action="explore.recorded.trace">
      {control => <div><button {...control} type="button" className="button" onClick={() => { pause?.(); setRequested(true); }}>Calculate this token’s path</button></div>}
    </Explained>
      : query.isError ? <ErrorState error={query.error} retry={() => { pause?.(); void query.refetch(); }} />
        : query.isPending ? <Loading label="Checking the saved weights and calculating the token path" />
          : <MeasuredPath trace={query.data} />}
  </section>;
}

function RecordedContinuation({ receipt }: { receipt: ChatHandoff }) {
  const [requested, setRequested] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  const turn = receipt.turns[receipt.selected.turn];
  const window = turn?.role === "model" ? turn.reply.context?.window : undefined;
  const ids = turn?.role === "model" && window ? idsUpTo(turn.reply, receipt.selected.step)?.slice(-window) ?? null : null;
  const query = useVerifiedRead<{ text: string; arch: ArchInfo; tokens: Token[] }>(receipt, "check-point", ids, requested);
  const revision = receipt.point.revision;
  return <section className="section recorded-chat" aria-label="Continue from the recorded token">
    <h2 className="section__title">Continue from the recorded token</h2>
    <p>The continuation starts with the selected token included in the input. It is a new branch of writing. The saved reply stays above.</p>
    {!ids || !revision ? <p>The exact starting input is unavailable.</p>
      : !requested ? <Explained action="explore.recorded.check">
        {control => <div><button {...control} type="button" className="button" onClick={() => setRequested(true)}>Check the starting input</button></div>}
      </Explained>
        : query.isError ? <ErrorState error={query.error} retry={() => void query.refetch()} />
          : query.isPending ? <Loading label="Checking the saved revision and starting tokens" />
            : <StepThrough consent={{ blocked: false, confirmed: receipt.consent.confirmed, notice: null }}
              runId={receipt.point.runId} step={receipt.point.step} prompt={query.data.text} arch={query.data.arch}
              promptTokens={query.data.tokens} chosenStep={selected} onChooseMoment={next => setSelected(next?.step ?? null)}
              pinned={{ revision, format: receipt.point.generation?.format, authorise: () => authoriseChatHandoff(receipt) }} />}
  </section>;
}

function Active({ receipt, panel }: { receipt: ChatHandoff; panel: string | null }) {
  const runs = useQuery(readOnlyRunsQuery);
  const [playing, setPlaying] = useState(false);
  const { point } = receipt;
  const run = runs.data?.find(candidate => candidate.id === point.runId);
  const pause = () => setPlaying(false);
  function reconstruction() {
    if (!point.revision || !point.window) return <Empty title="Exact input or saved revision unavailable"
      hint="The original reply stays above. Its recorded input and revision are needed for a new calculation." />;
    if (runs.isPending) return <Loading label="Checking which saved steps are available" />;
    if (runs.isError) return <ErrorState error={runs.error} retry={() => void runs.refetch()} />;
    if (!run || !savedSteps(run).includes(point.step) || archiveOffline(run) || run.checkpoint_operation_pending || run.kind !== "gpt") {
      return <Empty title="Original saved step unavailable" hint="The original reply stays above. New calculations need the original saved weights." />;
    }
    if (!matchesRecordedChatConsent(receipt, run)) return null;
    return panel === "step" ? <RecordedContinuation receipt={receipt} />
      : <RecordedTrace key={receipt.selected.step} receipt={receipt} pause={pause} />;
  }
  return <RecordedChatConsent receipt={receipt} run={run}>
    <RecordedChatEvidence point={point} imported={receipt.imported} actions={<>
      <Link className="button" to={chatReturnPath(receipt.key)} onClick={pause}>Return to recorded reply</Link>
      <Link className="button" to={microscopeChatPath(receipt.key)} onClick={pause}>Open this token in the model microscope</Link>
      {panel === "playback" ? <Link className="button" to={exploreChatPath(receipt.key)} onClick={pause}>Review recorded details</Link>
        : <Link className="button" to={playbackChatPath(receipt.key)}>Play back this reply</Link>}
      <Link className="button" to="/explore" replace onClick={() => revokeChatHandoff(receipt)}>Leave recorded reply</Link>
    </>}>
      {panel === "playback" && <ReplyPlayback receipt={receipt} playing={playing} setPlaying={setPlaying}>{reconstruction()}</ReplyPlayback>}
    </RecordedChatEvidence>
    <PortableReplyExport receipt={receipt} />
    {panel !== "playback" && reconstruction()}
  </RecordedChatConsent>;
}

export function RecordedExplore() {
  const [search] = useSearchParams();
  const stored = useChatHandoff();
  const panel = search.get("panel");
  const receipt = stored?.key === readChatHandoffKey(search) ? stored : null;
  return <Page title="Explore" guide="explore" lede={panel === "playback" ? "Follow the evidence from one reply token to the next." : "Read one recorded Chat choice and follow its calculation."}>
    {receipt ? <Active key={receipt.key + "/" + (panel ?? "")} receipt={receipt} panel={panel} />
      : <MissingChatHandoff />}
  </Page>;
}
