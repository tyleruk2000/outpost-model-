/**
 * One checkpoint to talk to: the pickers and sampling settings, the standing notice of
 * what the model is, the conversation with the box to write in, and beside it the
 * candidates of the token chosen (the latest one, until another is chosen).
 */

import { useQuery } from "@tanstack/react-query";
import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router";
import type { RunInfo } from "../../api/types";
import { runPrivacyWarning, usePrivateModelConsent } from "../../components/PrivateModelConsent";
import { formatCount } from "../../components/format";
import { GenerationSettings } from "../../components/GenerationSettings";
import { type GenerationLimits, useLimits } from "../../api/limits";
import { formatLimit } from "../../components/limits";
import { WithLimits } from "../../components/WithLimits";
import { datasetQuery } from "../../api/datasetQueries";
import { CheckpointPicker } from "../explore";
import { writeParams } from "../explore/index.state";
import { ReplyWalkthrough } from "./ReplyWalkthrough";
import { RetrievalNextStep } from "./RetrievalNextStep";
import { clearChatHandoff, type ChatDestination } from "./chatHandoff";
import { CandidatesPanel } from "./CandidatesPanel";
import { Explained } from "../../components/ControlHelp";
import { AskFirst } from "../../components/AskFirst";
import { Composer } from "./Composer";
import { ContinuationNotice } from "./ContinuationNotice";
import { replyCount, type TokenRef, type Turn } from "./conversation";
import { ReplyContextPanel } from "./ReplyContextPanel";
import { TemperatureExperiment } from "./TemperatureExperiment";
import { Transcript } from "./Transcript";
import { type ChatSettings, useConversation } from "./useConversation";
import { useOpenChatReceipt } from "./useOpenChatReceipt";

/** Room to count a million replies up from the seed exactly (the server takes up to 2^63 − 1). */
const SEED_CEILING = {
  value: Number.MAX_SAFE_INTEGER - 1_000_000,
  reason: "reply n uses seed + n − 1, and the page must count a million replies on from it exactly.",
};

/** The server's defaults (`GET /api/limits`): Chat asks for what the route itself would choose. */
function defaults(gpt: GenerationLimits): ChatSettings {
  return { temperature: Number(gpt.temperature.default), topK: Number(gpt.top_k.default ?? 0), seed: Number(gpt.seed.default),
    maxNewTokens: Number(gpt.max_new_tokens.default) };
}

/** Where each hand-off opens, in the words of the buttons that start it. */
const destinationNames: Record<ChatDestination, string> = {
  explore: "Explore", continue: "Explore's Step through", playback: "Explore's reply playback", microscope: "the model microscope",
};

/** An action waiting for the person's answer because it would throw away their conversation or a reply. */
type Asking = { kind: "new" } | { kind: "checkpoint"; runId: string; at: number | null } | { kind: "open"; token: TokenRef; destination: ChatDestination };

const messages = (count: number) => count === 1 ? "The 1 message on screen will be cleared" : `The ${formatCount(count)} messages on screen will be cleared`;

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

/** "3 tokens": how much of the reply being written exists now. */
function streamingTokens(turns: Turn[]): string {
  const last = turns[turns.length - 1];
  const count = last?.role === "model" ? last.reply.steps.length : 0;
  return count === 1 ? "1 token" : `${formatCount(count)} tokens`;
}

export interface ChatViewProps {
  run: RunInfo;
  runs: RunInfo[];
  /** The checkpoint open. */
  step: number;
}

export function ChatView({ run, runs, step }: ChatViewProps) {
  const [search, setSearch] = useSearchParams();
  const limits = useLimits();
  const gpt = limits.data?.generation.gpt;
  const [chosenSettings, setSettings] = useState<Partial<ChatSettings>>({});
  const [settingsValid, setSettingsValid] = useState(true);
  const settings: ChatSettings | null = gpt ? { ...defaults(gpt), ...chosenSettings } : null;
  const [plain, setPlain] = useState(true);
  const consent = usePrivateModelConsent(run.id, runPrivacyWarning(run));
  const conversation = useConversation(run.id, step, consent);
  const open = useOpenChatReceipt(run.id, step, consent);
  // "Explain this reply" moves focus to the explanation's heading in the same commit that
  // opens it, and only if focus is still where the person left it when they asked.
  const explainFocus = useRef<Element | null | undefined>(undefined);
  const [explainRequest, setExplainRequest] = useState(0);
  const claimExplainFocus = useCallback(() => {
    const from = explainFocus.current;
    explainFocus.current = undefined;
    if (from === undefined) return false;
    const active = document.activeElement;
    return active === from || active === null || active === document.body;
  }, []);
  // The panel's layout effect runs first; a request it did not take (no panel) is dropped here.
  useLayoutEffect(() => { explainFocus.current = undefined; }, [explainRequest]);
  const [handoffIssue, setHandoffIssue] = useState<string>();
  const { turns } = conversation;
  const [asking, setAsking] = useState<Asking | null>(null);
  const openNow = (token: TokenRef, destination: ChatDestination) =>
    setHandoffIssue(open(turns, token, destination, conversation.stop));
  // Opening a point elsewhere stops a reply still being written, so that is asked first.
  const openDecision = (token: TokenRef, destination: ChatDestination) => {
    if (conversation.streaming) setAsking({ kind: "open", token, destination });
    else openNow(token, destination);
  };
  useLayoutEffect(() => {
    if (consent.blocked) clearChatHandoff();
  }, [consent.blocked]);
  const key = `${run.id}\u0000${step}`;
  const titleId = useId();
  const [chosen, setChosen] = useState<{ key: string; token: TokenRef } | null>(null);
  const chosenToken = chosen?.key === key ? chosen.token : null;
  const selection = resolve(turns, chosenToken);

  // The page promises every token's odds. So the first reply that finishes in this view
  // opens them at its first token, once, unless the person has already set Inspect reply
  // tokens themselves (ticked, cleared or by Explain this reply). Focus stays where it is.
  const viewChosen = useRef(false);
  const wasStreaming = useRef(false);
  useEffect(() => {
    const ended = wasStreaming.current && !conversation.streaming;
    wasStreaming.current = conversation.streaming;
    if (!ended || viewChosen.current) return;
    const last = turns.findLastIndex(turn => turn.role === "model");
    const turn = turns[last];
    if (turn?.role !== "model" || turn.reply.steps.length === 0) return;
    viewChosen.current = true;
    setPlain(false);
    setChosen({ key, token: { turn: last, step: 0 } });
  }, [conversation.streaming, turns, key]);
  const choosePlain = (next: boolean) => {
    viewChosen.current = true;
    setPlain(next);
  };

  const datasetId = typeof run.config.dataset_id === "string" ? run.config.dataset_id : null;
  const dataset = useQuery({ ...datasetQuery(datasetId ?? ""), enabled: datasetId !== null });

  const changeCheckpoint = (runId: string, at: number | null) => {
    if (turns.length > 0) setAsking({ kind: "checkpoint", runId, at });
    else switchCheckpoint(runId, at);
  };
  const switchCheckpoint = (runId: string, at: number | null) => {
    setAsking(null);
    clearChatHandoff();
    conversation.clear();
    setChosen(null);
    setHandoffIssue(undefined);
    setSearch(writeParams(search, runId === run.id ? { step: at } : { run: runId, step: null }));
  };
  const startAgain = () => {
    setAsking(null);
    clearChatHandoff();
    conversation.clear();
    setChosen(null);
    setHandoffIssue(undefined);
  };
  // Nothing is sent until the server's limits are known and every setting is within them.
  const held = !settings ? "Waiting for the server's limits on the reply settings." :
    !settingsValid ? "Correct the reply settings above to send." : null;
  const send = (text: string) => {
    if (!settings || held) return;
    setChosen(null);
    setHandoffIssue(undefined);
    conversation.send(text, settings);
  };
  const retry = () => {
    if (!settings || held) return;
    setChosen(null);
    conversation.retry(settings);
  };

  const selectedTurn = selection ? turns[selection.turn] : undefined;
  // Use the latest requested reply until the learner explicitly chooses a reply token.
  const contextTurn = chosenToken && selection === chosenToken
    ? chosenToken.turn
    : turns.findLastIndex(turn => turn.role === "model");

  const replies = replyCount(turns);
  const seedHelp = settings && `Reply n is drawn with seed + n − 1 (now ${formatCount(settings.seed + replies)} for reply ${formatCount(replies + 1)}), so the same conversation gives the same replies.`;

  return (
    <div className="chat">
      <div className="chat-controls">
        <div className="chat-controls__pickers">
          <CheckpointPicker runs={runs} run={run} step={step} runLabel="Run" stepLabel="Checkpoint" onChange={changeCheckpoint} />
        </div>
        <details className="chat-notice__more">
          <summary>Reply settings (optional)</summary>
          <p className="field__help">Temperature changes how varied the choices are (0 picks the highest score). Top-k keeps only that many leading choices; 0 keeps all. Seed makes random choices repeatable. Maximum new tokens limits work per reply, not what the model can know.</p>
          <WithLimits>{({ generation }) => <>
          <div className="chat-controls__settings">
          <GenerationSettings
            values={settings ?? defaults(generation.gpt)}
            limits={generation.gpt}
            onChange={(changes) => setSettings((current) => ({ ...current, ...changes }))}
            seedCeiling={SEED_CEILING}
            seedHelp={seedHelp}
            onValidityChange={setSettingsValid}
          />
          </div>
          <p className="field__help">A reply stops after the maximum new tokens ({formatLimit(generation.gpt.max_new_tokens.default ?? 0)} unless you change it; the server takes up to {formatLimit(generation.gpt.max_new_tokens.maximum ?? 0)}), which keeps a model that never writes a new line from running endlessly. Unlike generation in Explore, which refuses a request needing more than an estimated 1.2 trillion multiply-adds, Chat keeps to no such limit: this maximum is only a ceiling, since a reply ends at its first line break, and a long conversation would otherwise stop working on larger models. With a character tokeniser, a token is one character, not a word; byte-pair tokens can be shorter or longer. Stop ends a reply sooner.</p>
          </>}</WithLimits>
          <Explained id="chat.view.measure">
            {control => <label className="choice"><input {...control} type="checkbox" checked={chosenSettings.measureInference ?? false}
              onChange={event => setSettings(current => ({ ...current, measureInference: event.target.checked }))} />
              Measure native inference for new replies
            </label>}
          </Explained>
          <p className="field__help">Record CPU time, timings and sampled memory for replies you send with this option on.</p>
        </details>
        <Explained action="chat.view.new_conversation">
          {control => <button type="button" className="button chat-controls__new" {...control} disabled={turns.length === 0} onClick={() => setAsking({ kind: "new" })}>
            New conversation
          </button>}
        </Explained>
      </div>

      {asking?.kind === "new" || asking?.kind === "checkpoint" ? <AskFirst
        key={asking.kind}
        title={asking.kind === "new" ? "Start a new conversation?" : "Change the checkpoint?"}
        onKeep={() => setAsking(null)}
        confirm={asking.kind === "new"
          ? <Explained action="chat.view.clear_conversation">{control => <button {...control} type="button" className="button" onClick={startAgain}>Clear the conversation</button>}</Explained>
          : <Explained action="chat.view.change_checkpoint">{control => <button {...control} type="button" className="button"
              onClick={() => switchCheckpoint(asking.runId, asking.at)}>Clear and change checkpoint</button>}</Explained>}>
        <p>{asking.kind === "checkpoint" && "Talking to another checkpoint starts a new conversation. "}
          {messages(turns.length)}{conversation.streaming ? ", and the reply still being written will stop" : ""}. The conversation is kept nowhere else.</p>
        <p>To keep a reply first, open it in Explore, the model microscope or playback and use Download reply JSON there. The reply settings are kept either way.</p>
      </AskFirst> : null}

      <p className="note">This tiny model continues text; it is not a reliable assistant, and chatting does not train it. Replies stop at a new line or after the maximum new tokens in the reply settings (tokens, not words); you can stop sooner.
        {" "}It writes what tended to follow text like yours in its training text, so after a short run a reply can read as scrambled letters, not an answer: "You:" and "Model:" are just more text to it.</p>

      {consent.notice}
      <div className={plain ? "chat-main chat-main--plain" : "chat-main"}>
        <section className="chat-conversation" aria-labelledby={titleId}>
          <div className="chat-conversation__header">
            <h2 className="chat-conversation__title" id={titleId}>
              Conversation
            </h2>
            <Explained id="chat.view.inspect">
              {control => <label className="chat-conversation__toggle">
                <input {...control} type="checkbox" checked={!plain} onChange={(event) => choosePlain(!event.target.checked)} />
                Inspect reply tokens
              </label>}
            </Explained>
          </div>
          <details className="chat-context chat-notice__more" key={key}>
            <summary>Explore context</summary>
            <ReplyContextPanel runId={run.id} checkpoint={step} turns={turns} shown={contextTurn} blocked={consent.blocked} />
          </details>
          <Transcript
            turns={turns}
            plain={plain}
            selection={selection}
            onSelect={(token) => setChosen({ key, token })}
            onExplain={token => {
              choosePlain(false);
              setChosen({ key, token });
              explainFocus.current = document.activeElement;
              setExplainRequest(count => count + 1);
            }}
            onRetry={conversation.streaming || consent.blocked || held ? null : retry}
            onContinue={token => openDecision(token, "continue")}
            benchRun={run.id}
          />
          <Composer blocked={consent.blocked} held={held} streaming={conversation.streaming} onSend={send} onStop={conversation.stop} />
        </section>
        {!plain ? <CandidatesPanel turns={turns} selection={selection} onOpen={token => openDecision(token, "explore")} /> : null}
      </div>
      {asking?.kind === "open" ? <AskFirst title="Stop the reply being written?" onKeep={() => setAsking(null)}
        confirm={<Explained action="chat.view.stop_and_open">{control => <button {...control} type="button" className="button"
          onClick={() => { const { token, destination } = asking; setAsking(null); openNow(token, destination); }}>Stop the reply and open</button>}</Explained>}>
        {conversation.streaming
          ? <><p>Opening this point in {destinationNames[asking.destination]} stops the reply the model is still writing. It stays stopped at the {streamingTokens(turns)} written so far and is marked incomplete; Back returns to the conversation.</p>
            <p>Keep it to let the reply finish, then open the point.</p></>
          : <p>The reply has finished since you asked, so nothing will be stopped. Opening this point in {destinationNames[asking.destination]} leaves the conversation as it is; Back returns to it.</p>}
      </AskFirst> : null}
      {handoffIssue && <p role="alert">{handoffIssue}</p>}
      {!plain && selection && selectedTurn?.role === "model" && !consent.blocked &&
        <ReplyWalkthrough key={`${key}/${selection.turn}/${selectedTurn.reply.seed}`}
          reply={selectedTurn.reply} index={selection.step} runId={run.id} checkpoint={step} confirmed={consent.confirmed}
          tokeniserId={typeof run.config.tokeniser_id === "string" ? run.config.tokeniser_id : undefined}
          message={turns.slice(0, selection.turn).findLast(turn => turn.role === "you")?.text ?? null}
          replyNumber={replyCount(turns, selection.turn) + 1} onChoose={at => setChosen({ key, token: { turn: selection.turn, step: at } })}
          onOpen={(at, destination) => openDecision({ turn: selection.turn, step: at }, destination)}
          focusRequest={explainRequest} claimFocus={claimExplainFocus} />}
      <TemperatureExperiment key={`${consent.scope}\u0000${step}`} runId={run.id} checkpoint={step} consent={consent} />
      <details className="chat-notice__more">
        <summary>How replies work</summary>
        <ContinuationNotice datasetName={dataset.data?.name ?? null} />
      </details>
      <RetrievalNextStep runId={run.id} kind={run.kind} />
    </div>
  );
}
