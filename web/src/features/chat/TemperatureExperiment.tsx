import { type FormEvent, useId, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import type { GenStep } from "../../api/types";
import { charCount, formatProbability } from "../../components/format";
import { Explained } from "../../components/ControlHelp";
import { ErrorState } from "../../components/StateViews";
import { exactText } from "../../components/TokenStrip";
import { guideHref } from "../guides/guideSlugs";
import { type Reply, replyText } from "./conversation";
import { ReplyWalkthrough } from "./ReplyWalkthrough";
import { useOpenChatReceipt } from "./useOpenChatReceipt";
import { pendingReply, type PreparedChatRequest, type ReplyChange, streamReply } from "./streamReply";
import {
  compareFirstDecisions, EXPERIMENT_BUDGET, EXPERIMENT_MESSAGE_LIMIT, EXPERIMENT_SEED, experimentRequests,
  POSITIVE_TEMPERATURES, type PositiveTemperature,
} from "./temperatureExperimentModel";
import "./temperatureExperiment.css";

interface TemperatureExperimentProps {
  runId: string;
  checkpoint: number;
  consent: { scope: string; blocked: boolean; confirmed: boolean };
}

type ArmIndex = 0 | 1;

interface Arm {
  started: boolean;
  reply: Reply;
}

interface Pair {
  control: AbortController;
  requests: [PreparedChatRequest, PreparedChatRequest];
  arms: [Arm, Arm];
}

const ARMS = [0, 1] as const;

function replyStatus({ started, reply }: Arm): string {
  if (reply.status === "stopped") return started ? "Stopped." : "Stopped before it started.";
  if (reply.status === "failed") return "Stream failed.";
  if (reply.status === "streaming") return started ? "Writing the reply…" : "Waiting for the first reply.";
  if (reply.stopReason === "newline") return "Ended at a newline.";
  if (reply.stopReason === "token_limit") return "Reached the reply limit.";
  return "Finished. The server did not record why it stopped.";
}

function Chance({ label, value }: { label: string; value?: number }) {
  const measured = typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1;
  return <div className="temperature-experiment__chance">
    <dt>{label}</dt>
    <dd>
      {measured ? <><span className="temperature-experiment__track" aria-hidden="true">
        <span style={{ inlineSize: `${value * 100}%` }} />
      </span><strong>{formatProbability(value)}</strong></> : <span>Unavailable</span>}
    </dd>
  </div>;
}

function ReplyArm({ arm, request, selected, onExplain }: {
  arm: Arm; request: PreparedChatRequest; selected: boolean; onExplain: () => void;
}) {
  const title = useId();
  const { reply } = arm;
  const record = reply.generation;
  const first = reply.steps[0]?.index === 0 ? reply.steps[0] : undefined;
  const written = replyText(reply);
  return <section className="temperature-experiment__arm" aria-labelledby={title}>
    <header>
      <h4 id={title}>Temperature {request.temperature}</h4>
      <p>{request.temperature === 0 ? "Pick the highest score" : "Draw from the adjusted chances"}</p>
      <ul className="temperature-experiment__settings" aria-label="Settings for this reply">
        <li>Seed {record?.seed ?? request.seed}{record?.seed == null ? " (requested)" : record.seed !== request.seed ? ` (requested ${request.seed})` : ""}</li>
        <li>{record?.max_new_tokens ?? request.max_new_tokens} new pieces{record?.max_new_tokens == null ? " (requested)" : record.max_new_tokens !== request.max_new_tokens ? ` (requested ${request.max_new_tokens})` : ""}</li>
        {record?.temperature !== undefined && record.temperature !== request.temperature && <li>Recorded temperature {record.temperature}</li>}
      </ul>
    </header>
    <div className="temperature-experiment__decision">
      <p className="temperature-experiment__label">First chosen piece</p>
      {first ? <>
        <p className="temperature-experiment__piece">
          <code>{exactText(first.token.text)}</code><span>ID {first.token.id}</span>
        </p>
        <dl className="temperature-experiment__chances">
          <Chance label="Chance before settings" value={first.sampling_evidence?.base_prob} />
          <Chance label="Chance after settings" value={first.sampling_evidence?.prob} />
        </dl>
        {first.token.text.includes("\uFFFD") && <p className="field__help">A piece can contain only part of a character. The server decodes the pieces together for the finished reply.</p>}
      </> : <p>{reply.status === "streaming" ? "No first piece recorded yet." : "No first piece recorded."}</p>}
    </div>
    <div className="temperature-experiment__reply">
      <p className="temperature-experiment__label">Reply</p>
      {written !== "" ? <pre data-testid="experiment-reply-text">{written}</pre>
        : <p>{reply.stopReason === "newline" ? "No text before the newline." : "No reply text recorded."}</p>}
      <p data-testid="experiment-reply-status">{replyStatus(arm)}</p>
      {reply.status === "failed" && <ErrorState error={reply.error} />}
    </div>
    {reply.steps.length > 0 && <button type="button" className="button button--small" aria-expanded={selected} data-no-explain="disclosure" onClick={onExplain}>
      Explain this reply
    </button>}
  </section>;
}

/** Only compare positions where both replies have a recorded next piece. */
function laterDifference(first: GenStep[], second: GenStep[]): boolean {
  return first.slice(1).some((step, index) => {
    const other = second[index + 1];
    return other?.index === step.index && other.token.id !== step.token.id;
  });
}

function Comparison({ pair, running }: { pair: Pair; running: boolean }) {
  const first = pair.arms[0].reply;
  const second = pair.arms[1].reply;
  const state = compareFirstDecisions(pair.requests, [first, second]);
  if (state === "different_conditions") return <>
    <h3>Different starting conditions</h3>
    <p>The recorded setup or input differs. Each card still shows the decision that arrived.</p>
  </>;
  if (state === "missing_evidence") return running ? <>
    <h3>Waiting for both first decisions</h3>
    <p>Each reply needs a first piece and a record of the input and settings used to choose it.</p>
  </> : <>
    <h3>Comparison unavailable</h3>
    <p>The two recorded replies do not supply all the evidence needed to check their starting conditions.</p>
  </>;

  const same = first.steps[0]?.token.id === second.steps[0]?.token.id;
  return <>
    <h3>{same ? "Same first piece" : "Different first pieces"}</h3>
    <p>Both first decisions used the same saved model and the same tokens in its input window. Only the requested temperature changed.</p>
    <p>Each card’s chances describe its own chosen piece. {same
      ? "The choices can match even when their chances change."
      : "If a reply continues, its chosen piece becomes part of the next input. Later chances can reflect both temperature and which pieces the reply has added."}</p>
    {same && laterDifference(first.steps, second.steps) && <p>A later recorded piece differs. When decoding continues, each reply reads its own chosen piece. From there, the chances can reflect both the temperature and the changed input.</p>}
  </>;
}

export function TemperatureExperiment({ runId, checkpoint, consent }: TemperatureExperimentProps) {
  const title = useId();
  const messageId = useId();
  const countId = useId();
  const [draft, setDraft] = useState("");
  const [temperature, setTemperature] = useState<PositiveTemperature>(1);
  const [pair, setPair] = useState<Pair | null>(null);
  const [selected, setSelected] = useState<{ arm: ArmIndex; index: number } | null>(null);
  const [handoffIssue, setHandoffIssue] = useState<string>();
  const openReceipt = useOpenChatReceipt(runId, checkpoint, consent);
  const active = useRef<AbortController | null>(null);
  const runButton = useRef<HTMLButtonElement>(null);
  const messageField = useRef<HTMLInputElement>(null);
  const returnFocus = useRef(false);
  const shown = consent.blocked ? null : pair;
  const running = shown?.arms.some(arm => arm.reply.status === "streaming") ?? false;
  const messageLength = charCount(draft);
  const tooLong = messageLength > EXPERIMENT_MESSAGE_LIMIT;
  const canRun = !running && !consent.blocked && !tooLong && draft.trim() !== "";

  useLayoutEffect(() => () => {
    active.current?.abort();
    active.current = null;
  }, []);
  useLayoutEffect(() => {
    if (!consent.blocked) return;
    active.current?.abort();
    active.current = null;
    setPair(null);
    setSelected(null);
  }, [consent.blocked]);
  useLayoutEffect(() => {
    if (running || !returnFocus.current) return;
    returnFocus.current = false;
    if (runButton.current?.disabled) messageField.current?.focus();
    else runButton.current?.focus();
  }, [running]);

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!canRun || active.current) return;
    const control = new AbortController();
    active.current = control;
    const requests = experimentRequests({ runId, checkpoint, message: draft, temperature, confirmed: consent.confirmed });
    setPair({
      control, requests,
      arms: [{ started: true, reply: pendingReply(requests[0]) }, { started: false, reply: pendingReply(requests[1]) }],
    });
    setSelected(null);

    function patch(arm: ArmIndex, change: ReplyChange) {
      if (active.current !== control || control.signal.aborted) return;
      setPair(current => {
        // Final changes may apply after the ref has been released. The captured
        // pair must still own the state they were queued to update.
        if (current?.control !== control) return current;
        const arms: [Arm, Arm] = [...current.arms];
        arms[arm] = { started: true, reply: change(arms[arm].reply) };
        return { ...current, arms };
      });
    }

    try {
      await streamReply(requests[0], control.signal, change => patch(0, change));
      if (active.current !== control || control.signal.aborted) return;
      patch(1, reply => reply);
      await streamReply(requests[1], control.signal, change => patch(1, change));
    } finally {
      if (active.current === control) active.current = null;
    }
  };

  const stop = () => {
    const control = active.current;
    if (!control) return;
    active.current = null;
    control.abort();
    returnFocus.current = true;
    setPair(current => {
      if (current?.control !== control) return current;
      const stopArm = (arm: Arm): Arm => arm.reply.status === "streaming"
        ? { ...arm, reply: { ...arm.reply, status: "stopped" } }
        : arm;
      return { ...current, arms: [stopArm(current.arms[0]), stopArm(current.arms[1])] };
    });
  };

  return <section className="temperature-experiment" aria-labelledby={title}>
    <details>
      <summary id={title}>Try a temperature experiment</summary>
      <div className="temperature-experiment__body">
        <header className="temperature-experiment__intro">
          <h2>Will changing how the next piece is chosen change the first piece of the reply?</h2>
          <p>The model reads the message and scores possible next pieces. Temperature adjusts their chances. At zero the model picks the highest score. At a positive temperature several pieces can have a chance.</p>
          <Link to={guideHref("docs/chat-by-hand.md")}>Run the temperature experiment in Terminal</Link>
        </header>
        <details className="temperature-experiment__why">
          <summary>Why keep the other settings fixed?</summary>
          <p>A tokeniser turns text into pieces called tokens and gives each piece an ID. A checkpoint saves the model’s learned numbers. Both replies use the same checkpoint and tokeniser. The seed makes a random draw repeatable. Keeping these settings and the message fixed lets us test what changing temperature does at the first decision.</p>
          <p>The context window is the most tokens the model can read at once. Each fresh reply begins with the same message. We check the actual input tokens the model kept before comparing the first choices.</p>
        </details>

        <form className="temperature-experiment__form" onSubmit={submit}>
          <Explained id="chat.experiment.message">
            {control => <div className="field">
              <label className="field__label" htmlFor={messageId}>Experiment message</label>
              <input {...control} ref={messageField} id={messageId} type="text" className="field__input" value={draft} autoComplete="off"
                aria-describedby={`${countId} ${control["aria-describedby"]}`} aria-invalid={tooLong || undefined}
                onChange={event => setDraft(event.target.value)} />
              <span className="field__help" id={countId}>
                {messageLength} of {EXPERIMENT_MESSAGE_LIMIT} characters. {tooLong ? "Shorten your message to run both replies." : "Spaces count."}
              </span>
            </div>}
          </Explained>
          <Explained id="chat.experiment.temperature">
            {control => <label className="field">
              <span className="field__label">Second temperature</span>
              <select {...control} className="field__input" value={temperature} onChange={event => setTemperature(Number(event.target.value) as PositiveTemperature)}>
                {POSITIVE_TEMPERATURES.map(value => <option key={value} value={value}>{value}</option>)}
              </select>
            </label>}
          </Explained>
          <p className="temperature-experiment__fixed">Checkpoint {checkpoint} · seed {EXPERIMENT_SEED} · all candidates · up to {EXPERIMENT_BUDGET} new pieces per reply. The short budget makes the two replies easier to compare. A newline can end a reply sooner. Ordinary Chat uses its own settings.</p>
          <p className="temperature-experiment__prediction">Before you run both replies, predict whether their first pieces will match.</p>
          <div className="temperature-experiment__actions">
            <Explained action="chat.experiment.run">
              {control => <button ref={runButton} type="submit" className="button button--primary" {...control} disabled={!canRun}>Run both replies</button>}
            </Explained>
            {running && <Explained action="chat.experiment.stop">
              {control => <button type="button" className="button" {...control} onClick={stop}>Stop</button>}
            </Explained>}
          </div>
          {consent.blocked && <p className="field__help">Confirm the private model above to run both replies.</p>}
        </form>

        {shown ? <>
          <div className="temperature-experiment__results" data-testid="temperature-results">
            <div className="temperature-experiment__comparison" role="status"><Comparison pair={shown} running={running} /></div>
            <div className="temperature-experiment__shared">
              <p className="temperature-experiment__label">Shared experiment message</p>
              <pre>{shown.requests[0].messages[0]?.text}</pre>
              <p>Same requested checkpoint ({shown.requests[0].step}) · chance bars use a 0–100% scale</p>
            </div>
            <div className="temperature-experiment__arms">
              {ARMS.map(arm => <ReplyArm key={arm} arm={shown.arms[arm]} request={shown.requests[arm]} selected={selected?.arm === arm}
                onExplain={() => setSelected(current => current?.arm === arm ? null : { arm, index: 0 })} />)}
            </div>
          </div>
          {selected && <ReplyWalkthrough key={selected.arm} reply={shown.arms[selected.arm].reply} index={selected.index}
            replyNumber={selected.arm + 1} runId={runId} checkpoint={checkpoint} confirmed={consent.confirmed}
            experimentTemperature={shown.requests[selected.arm].temperature!}
            message={shown.requests[selected.arm].messages[0]?.text ?? null}
            onChoose={index => setSelected({ arm: selected.arm, index })}
            onOpen={(index, destination) => setHandoffIssue(openReceipt([
              { role: "you", text: shown.requests[selected.arm].messages[0]?.text ?? "" },
              { role: "model", reply: shown.arms[selected.arm].reply },
            ], { turn: 1, step: index }, destination, () => active.current?.abort()))} />}
          {handoffIssue && <p role="alert">{handoffIssue}</p>}
        </> : <p className="field__help">Both replies will appear here when you run the experiment.</p>}
      </div>
    </details>
  </section>;
}
