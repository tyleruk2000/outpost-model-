import { useQuery } from "@tanstack/react-query";
import { useId, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { api } from "../../api/client";
import type { GenStep, TraceResult, TraceStep } from "../../api/types";
import { formatCount, formatProbability } from "../../components/format";
import { Explained } from "../../components/ControlHelp";
import { ErrorState, Loading } from "../../components/StateViews";
import { CalculationSteps } from "./CalculationSteps";
import { RecordedDraw } from "./RecordedDraw";
import { TraceValue } from "../explore/TraceValue";
import { guideHref } from "../../content/guideSlugs";
import { exactText, spokenText } from "../../components/TokenStrip";
import { decisionWindow, replyText, type Reply } from "./conversation";
import { CHAT_HANDOFF_MS, type ChatDestination } from "./chatHandoff";
import { OriginalReplyText } from "./OriginalReplyText";
import "./ReplyWalkthrough.css";
import { countNumber } from "../../components/partNumbers";
import { tokeniserQuery, vocabQuery } from "../../api/tokeniserQueries";
import { pieceName } from "../learning/TrainingExample";

/**
 * The last input piece by name, and the IDs that are the unknown token. A character
 * tokeniser gives ID 0 to any character its training text never contained
 * (`tokenisers/char.py`): Chat's own "You:" and "Model:" labels can be such text. A
 * word tokeniser gives it to every piece outside its bounded vocabulary, including
 * rarer words its training text did contain (`word.py`). A byte-pair tokeniser has no
 * unknown token. Read from the run's saved tokeniser; while it loads, or if it cannot
 * be read, only the ID is shown.
 */
function InputPieces({ ids, prompt, tokeniserId }: { ids: readonly number[]; prompt: string | undefined; tokeniserId?: string }) {
  const tokeniser = useQuery({ ...tokeniserQuery(tokeniserId ?? ""), enabled: !!tokeniserId });
  const ready = tokeniser.data?.status === "ready";
  const vocab = useQuery({ ...vocabQuery(tokeniserId ?? ""), enabled: !!tokeniserId && ready });
  const type = tokeniser.data?.type;
  const hasUnknown = ready && (type === "char" || type === "word");
  const last = ids.at(-1);
  const piece = vocab.data?.find(token => token.id === last)?.text;
  const named = last === undefined ? null : hasUnknown && last === 0 ? `: ${pieceName({ id: 0, text: "", kind: "unknown" })}`
    : piece !== undefined ? `: ${pieceName({ id: last, text: piece })}` : null;
  const zeros = hasUnknown ? ids.filter(id => id === 0).length : 0;
  const known = new Set(vocab.data?.map(token => token.text));
  const missing = type === "char" && vocab.data && prompt ? [...new Set(prompt)].filter(character => !known.has(character)) : [];
  const quoted = missing.map(character => pieceName({ id: 0, text: character }));
  const list = quoted.length > 1 ? `${quoted.slice(0, -1).join(", ")} or ${quoted.at(-1)}` : quoted[0];
  return <>
    <span className="reply-path__value" aria-label="Last retained token id">Last input id {last}{named}</span>
    {zeros > 0 && <p>{formatCount(zeros)} of these {formatCount(ids.length)} IDs are 0, the unknown token.
      {" "}{list ? `The tokeniser’s training text never contained ${list}, so each becomes ID 0, and to the model they all read the same.`
        : type === "word" ? "Each token outside the tokeniser’s vocabulary becomes ID 0, and to the model they all read the same."
        : "Each token its training text never contained becomes ID 0, and to the model they all read the same."}</p>}
  </>;
}

function vector(step?: TraceStep) {
  if (!step) return "Omitted in this model.";
  const numbers = step.output.values.flat();
  return `[${numbers.slice(0, 4).join(", ")}${numbers.length > 4 ? ", …" : ""}] · ${step.output.shape.join(" × ")} numbers`;
}

export function MeasuredPath({ trace }: { trace: TraceResult }) {
  const stages = trace.steps;
  const token = trace.tokens[trace.position];
  const tokenVector = stages.find(s => s.id === "tok_emb");
  const positionVector = stages.find(s => s.id === "pos_emb");
  const attention = stages.filter(s => s.id === "softmax");
  return <div className="reply-path__calculation">
    <h3>Reconstructed from the saved weights</h3>
    <p>This calculates the last input position again, using the whole retained window. Rounding can differ from the original cached calculation.</p>
    <div className="reply-path__grid">
      <div><h4>Look up the token</h4><p>{token && <><code>{exactText(token.text)}</code> has id {token.id}. </>}The id selects the learned numbers the model uses for that piece of text.</p><code>{vector(tokenVector)}</code>{tokenVector && <details><summary>See the token vector</summary><TraceValue value={tokenVector.output} /></details>}</div>
      <div><h4>{positionVector ? "Add its position" : "Position lookup switched off"}</h4><p>The last input is at position {trace.position}, counting from zero. {positionVector ? "Adding its position’s numbers lets the same token start differently in different places." : "The model uses the token’s numbers directly."}</p><code>{vector(positionVector)}</code>{positionVector && <details><summary>See the position vector</summary><TraceValue value={positionVector.output} /></details>}</div>
    </div>
    <details><summary>Follow one attention head through the layers</summary>
      <p>Each layer mixes information from earlier positions and the current one. These weights describe that mixing for head 0, the first, counting from zero.</p>
      <ol>{attention.map(s => {
        const weights = s.output.values.flat().map(value => value ?? 0);
        const peak = weights.indexOf(Math.max(...weights));
        return <li key={s.layer}>Layer {s.layer ?? 0} · strongest weight {formatProbability(weights[peak] ?? 0)} on position {peak} <code>{exactText(trace.tokens[peak]?.text ?? "")}</code>.</li>;
      })}</ol>
      <p>A large attention weight alone cannot tell us why a token won or whether the model understood the message.</p>
    </details>
    <CalculationSteps steps={stages} />
  </div>;
}

export function ReplyWalkthrough({ reply, message, index, replyNumber, runId, checkpoint, confirmed, onChoose, experimentTemperature, onOpen,
  focusRequest, claimFocus, tokeniserId }: {
  reply: Reply; index: number; replyNumber: number; runId: string; checkpoint: number; confirmed: boolean;
  /** The run's saved tokeniser, to name input pieces and the unknown token. */
  tokeniserId?: string;
  message: string | null;
  onChoose: (index: number) => void;
  experimentTemperature?: number;
  onOpen: (index: number, destination: ChatDestination) => void;
  /** Changes each time the person asks to open this explanation. */
  focusRequest?: number;
  /** True once if this panel should take focus for the latest request. */
  claimFocus?: () => boolean;
}) {
  const title = useId();
  const heading = useRef<HTMLHeadingElement>(null);
  useLayoutEffect(() => {
    if (experimentTemperature !== undefined) heading.current?.focus();
  }, [experimentTemperature]);
  useLayoutEffect(() => {
    if (claimFocus?.()) heading.current?.focus();
  }, [focusRequest, claimFocus]);
  const [requestedStep, setRequestedStep] = useState<GenStep | null>(null);
  const step = reply.steps[index]!;
  const requested = requestedStep === step;
  const record = reply.generation;
  const ids = decisionWindow(reply, index);
  const matches = record?.run_id === runId && record.step === checkpoint && !!record.revision && !!ids?.length;
  const trace = useQuery({
    queryKey: ["chat", "decision", runId, checkpoint, record?.revision, record?.format, ids, confirmed],
    queryFn: ({ signal }) => api.post<TraceResult>("/api/chat/inspect-token", { run_id: runId, step: checkpoint,
      revision: record?.revision, format: record?.format, ids, ...(confirmed ? { confirm_private: true } : {}) }, { signal }),
    enabled: requested && matches, staleTime: Infinity, gcTime: 0, retry: false,
  });
  const draw = step.sampling_evidence;
  const total = (reply.promptIds?.length ?? 0) + index;
  const end = reply.status === "streaming" ? "Still writing." : reply.status === "stopped" ? "You stopped the reply."
    : reply.status === "failed" ? "The stream failed." : reply.stopReason === "newline" ? "A new line ended this reply."
    : reply.stopReason === "token_limit" ? "The reply reached its token limit." : "The server did not record a stopping reason.";
  return <section className="section reply-path" aria-labelledby={title}>
    <h2 id={title} ref={heading} className="section__title" tabIndex={-1}>Inside this reply</h2>
    <p>Training adjusted this model’s weights. Here it reads with those saved weights and chooses one more piece of text.</p>
    <div className="reply-path__navigation">
      <button type="button" className="button button--small" data-no-explain="selection" disabled={index === 0} onClick={() => onChoose(index - 1)}>Previous token</button>
      <strong aria-live="polite">Reply {replyNumber} · token {countNumber(index)} of {reply.steps.length} · <code>{spokenText(step.token.text)}</code></strong>
      <button type="button" className="button button--small" data-no-explain="selection" disabled={index + 1 >= reply.steps.length} onClick={() => onChoose(index + 1)}>Next token</button>
    </div>
    <div className="reply-path__navigation">
      <Explained action="chat.walkthrough.playback">
        {control => <button className="button button--primary" type="button" {...control} onClick={() => onOpen(index, "playback")}>Play back this reply</button>}
      </Explained>
      <Explained action="chat.walkthrough.microscope">
        {control => <button className="button" type="button" {...control} onClick={() => onOpen(index, "microscope")}>Open this token in the model microscope</button>}
      </Explained>
      <Explained action="chat.walkthrough.explore">
        {control => <button className="button" type="button" {...control} onClick={() => onOpen(index, "explore")}>Open this token in Explore</button>}
      </Explained>
      <Link to={guideHref("docs/follow-a-chat-decision.md")}>Guide to this Chat decision</Link>
    </div>
    <p className="field__help">
      The buttons that open this reply elsewhere, here, in the conversation and in Candidates, keep a frozen copy of this conversation in
      this tab’s memory for up to <span className="num">{formatCount(CHAT_HANDOFF_MS / 60_000)}</span> minutes, so Back returns to it.
    </p>
    <OriginalReplyText message={message} prompt={reply.prompt} reply={replyText(reply)} status={reply.status}
      canonical={reply.canonicalPrefix === true} />
    <ol className="reply-path__grid reply-path__stages" aria-label="Three stages of this decision">
      <li><h3>Read the input</h3><p>The words leading up to a reply give it context. Only the tokens inside the model’s window can affect this guess.</p>{ids ? <><p>{formatCount(ids.length)} tokens fit. {formatCount(total - ids.length)} earlier tokens fell outside the window.</p>
        <details><summary>Read the retained IDs</summary><p>Token IDs in this step’s input order</p><pre>{ids.join(" ")}</pre></details>
        <InputPieces ids={ids} prompt={reply.prompt ?? undefined} tokeniserId={tokeniserId} /></>
        : <p>The original server did not record the exact input window.</p>}</li>
      <li><h3>Score the next token</h3><p>Several tokens could come next. The layers give each one a score so their chances can be compared.</p>
        {draw && Number.isFinite(draw.logit) && Number.isFinite(draw.base_prob) && <p>For <code>{exactText(step.token.text)}</code> the score was {draw.logit.toPrecision(4)}. Its probability before the settings was {formatProbability(draw.base_prob)}.</p>}
        {record && <p>Temperature {record.temperature} · {record.top_k ? `keep the top ${record.top_k}` : "keep all candidates"}.</p>}</li>
      <li><h3>Choose and append</h3><p>Choosing one token turns the possible endings into the next part of this reply. Added <code>{spokenText(step.token.text)}</code>, id {step.token.id}. If the reply continues, the next step reads it too.</p>
        {draw && Number.isFinite(draw.prob) && <p>{draw.forced ? "This step used a forced token." : `Its chance after the settings was ${formatProbability(draw.prob)}.`}</p>}
        {index === reply.steps.length - 1 && <p>{end}</p>}</li>
    </ol>
    <h3>Recorded during generation</h3>
    <RecordedDraw step={step} />
    <details><summary>Recorded evidence for this decision</summary>
      <p>Run {runId} · checkpoint {checkpoint}{record && <> · seed {record.seed} · limit {record.max_new_tokens} tokens</>}.</p>
      <p>{step.computed_positions} positions computed · {step.reused_positions} positions reused from the cache.</p>
      <p>{experimentTemperature === undefined
        ? "Seed and temperature belong to this reply. Changing the controls above affects a later reply."
        : `This reply used the experiment request for temperature ${experimentTemperature}. Changing the form affects a new pair.`}</p>
    </details>
    {matches ? <>
      {!requested && <Explained action="chat.walkthrough.calculate">
        {control => <button className="button" type="button" {...control} onClick={() => { onChoose(index); setRequestedStep(step); }}>Calculate this token’s path</button>}
      </Explained>}
      {requested && (trace.isError ? <ErrorState error={trace.error} retry={() => void trace.refetch()} /> : trace.data ? <MeasuredPath trace={trace.data} /> : <Loading label="Calculating one token’s path" />)}
    </> : <p className="section__note">A verified internal calculation is unavailable for this reply. The timeline shows the events the server recorded.</p>}
  </section>;
}
