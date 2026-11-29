/**
 * One checkpoint to talk to: the pickers and sampling settings, the standing notice of
 * what the model is, the conversation with the box to write in, and beside it the
 * candidates of the token chosen (the latest one, until another is chosen).
 */

import { useQuery } from "@tanstack/react-query";
import { useId, useState } from "react";
import { useSearchParams } from "react-router";
import type { RunInfo } from "../../api/types";
import { runPrivacyWarning, usePrivateModelConsent } from "../../components/PrivateModelConsent";
import { formatCount } from "../../components/format";
import { GenerationSettings } from "../../components/GenerationSettings";
import { datasetQuery } from "../datasets/queries";
import { CheckpointPicker } from "../explore/CheckpointPicker";
import { writeParams } from "../explore/state";
import { CandidatesPanel } from "./CandidatesPanel";
import { Composer } from "./Composer";
import { ContinuationNotice } from "./ContinuationNotice";
import { replyCount, type TokenRef, type Turn } from "./conversation";
import { Transcript } from "./Transcript";
import { type ChatSettings, useConversation } from "./useConversation";

/** Room to count a million replies up from the seed exactly (the server takes up to 2^63 − 1). */
const MAX_SEED = Number.MAX_SAFE_INTEGER - 1_000_000;

const DEFAULTS: ChatSettings = { temperature: 1, topK: 0, seed: 0, maxNewTokens: 100 };

/** `chosen` if it still names a token, else the latest token of the latest reply that has one. */
function resolve(turns: Turn[], chosen: TokenRef | null): TokenRef | null {
  if (chosen) {
    const turn = turns[chosen.turn];
    if (turn?.role === "model" && chosen.step < turn.reply.steps.length) return chosen;
  }
  for (let index = turns.length - 1; index >= 0; index--) {
    const turn = turns[index];
    if (turn?.role === "model" && turn.reply.steps.length > 0) return { turn: index, step: turn.reply.steps.length - 1 };
  }
  return null;
}

export interface ChatViewProps {
  run: RunInfo;
  runs: RunInfo[];
  /** The checkpoint open. */
  step: number;
}

export function ChatView({ run, runs, step }: ChatViewProps) {
  const [search, setSearch] = useSearchParams();
  const [settings, setSettings] = useState<ChatSettings>(DEFAULTS);
  const [plain, setPlain] = useState(false);
  const consent = usePrivateModelConsent(run.id, runPrivacyWarning(run));
  const conversation = useConversation(run.id, step, consent);
  const { turns } = conversation;
  const key = `${run.id}\u0000${step}`;
  const titleId = useId();
  const [chosen, setChosen] = useState<{ key: string; token: TokenRef } | null>(null);
  const selection = resolve(turns, chosen?.key === key ? chosen.token : null);

  const datasetId = typeof run.config.dataset_id === "string" ? run.config.dataset_id : null;
  const dataset = useQuery({ ...datasetQuery(datasetId ?? ""), enabled: datasetId !== null });

  const changeCheckpoint = (runId: string, at: number | null) => {
    if (turns.length > 0 && !window.confirm("Start a new conversation with this checkpoint? The conversation on screen will be cleared.")) return;
    conversation.clear();
    setChosen(null);
    setSearch(writeParams(search, runId === run.id ? { step: at } : { run: runId, step: null }));
  };
  const startAgain = () => {
    conversation.clear();
    setChosen(null);
  };
  const send = (text: string) => {
    setChosen(null);
    conversation.send(text, settings);
  };
  const retry = () => {
    setChosen(null);
    conversation.retry(settings);
  };

  // The reply whose script is shown: the one holding the chosen token, else the latest that was sent.
  const selectedTurn = selection ? turns[selection.turn] : undefined;
  const latestSent = [...turns].reverse().find((turn) => turn.role === "model" && turn.reply.prompt !== null);
  const promptTurn = selectedTurn?.role === "model" && selectedTurn.reply.prompt !== null ? selectedTurn : latestSent;
  const shown = promptTurn ? turns.indexOf(promptTurn) : null;

  const replies = replyCount(turns);
  const seedHelp = `Reply n is drawn with seed + n − 1 (now ${formatCount(settings.seed + replies)} for reply ${formatCount(replies + 1)}), so the same conversation gives the same replies.`;

  return (
    <div className="chat">
      <div className="chat-controls">
        <div className="chat-controls__pickers">
          <CheckpointPicker runs={runs} run={run} step={step} runLabel="Run" stepLabel="Checkpoint" onChange={changeCheckpoint} />
        </div>
        <div className="chat-controls__settings">
          <GenerationSettings
            values={settings}
            onChange={(changes) => setSettings((current) => ({ ...current, ...changes }))}
            maxSeed={MAX_SEED}
            seedHelp={seedHelp}
          />
        </div>
        <button type="button" className="button chat-controls__new" disabled={turns.length === 0} onClick={startAgain}>
          New conversation
        </button>
      </div>

      <ContinuationNotice datasetName={dataset.data?.name ?? null} runId={run.id} checkpoint={step} turns={turns} shown={shown} />

      {consent.notice}
      <div className="chat-main">
        <section className="chat-conversation" aria-labelledby={titleId}>
          <div className="chat-conversation__header">
            <h2 className="chat-conversation__title" id={titleId}>
              Conversation
            </h2>
            <label className="chat-conversation__toggle">
              <input type="checkbox" checked={plain} onChange={(event) => setPlain(event.target.checked)} />
              Show replies as plain text
            </label>
          </div>
          <Transcript
            turns={turns}
            plain={plain}
            selection={selection}
            onSelect={(token) => setChosen({ key, token })}
            onRetry={conversation.streaming || consent.blocked ? null : retry}
          />
          <Composer blocked={consent.blocked} streaming={conversation.streaming} onSend={send} onStop={conversation.stop} />
        </section>
        <CandidatesPanel runId={run.id} checkpoint={step} turns={turns} selection={selection} />
      </div>
    </div>
  );
}
