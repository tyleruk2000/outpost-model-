import { useQuery } from "@tanstack/react-query";
import { useId, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { api } from "../../api/client";
import type { GenStep, TraceResult, TraceStep } from "../../api/types";
import { formatCount, formatProbability } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { CalculationSteps } from "./CalculationSteps";
import { RecordedDraw } from "./RecordedDraw";
import { TraceValue } from "../explore/TraceValue";
import { guideHref } from "../guides/guideSlugs";
import { exactText } from "../../components/TokenStrip";
import { ChatPointLink } from "./ChatPointLink";
import { decisionWindow, type Reply } from "./conversation";
import "./ReplyWalkthrough.css";

function vector(step?: TraceStep) {
  if (!step) return "Omitted in this model.";
  const numbers = step.output.values.flat();
  return `[${numbers.slice(0, 4).join(", ")}${numbers.length > 4 ? ", …" : ""}] · ${step.output.shape.join(" × ")} numbers`;
}

function MeasuredPath({ trace }: { trace: TraceResult }) {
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
      <p>Each layer mixes information from earlier positions and the current one. These weights describe that mixing for head 1.</p>
      <ol>{attention.map(s => {
        const weights = s.output.values.flat().map(value => value ?? 0);
        const peak = weights.indexOf(Math.max(...weights));
        return <li key={s.layer}>Layer {(s.layer ?? 0) + 1} · strongest weight {formatProbability(weights[peak] ?? 0)} on position {peak} <code>{exactText(trace.tokens[peak]?.text ?? "")}</code>.</li>;
      })}</ol>
      <p>A large attention weight alone cannot tell us why a token won or whether the model understood the message.</p>
    </details>
    <CalculationSteps steps={stages} />
  </div>;
}

export function ReplyWalkthrough({ reply, index, replyNumber, runId, checkpoint, confirmed, onChoose, experimentTemperature, onOpenMicroscope }: {
  reply: Reply; index: number; replyNumber: number; runId: string; checkpoint: number; confirmed: boolean;
  onChoose: (index: number) => void;
  experimentTemperature?: number;
  onOpenMicroscope?: (index: number) => string | undefined;
}) {
  const title = useId();
  const heading = useRef<HTMLHeadingElement>(null);
  useLayoutEffect(() => {
    if (experimentTemperature !== undefined) heading.current?.focus();
  }, [experimentTemperature]);
  const [requestedStep, setRequestedStep] = useState<GenStep | null>(null);
  const [handoffError, setHandoffError] = useState<{ index: number; text: string }>();
  const step = reply.steps[index]!;
  const requested = requestedStep === step;
  const record = reply.generation;
  const ids = decisionWindow(reply, index);
  const matches = record?.run_id === runId && record.step === checkpoint && !!record.revision && !!ids?.length;
  const trace = useQuery({
    queryKey: ["chat", "decision", runId, checkpoint, record?.revision, ids, confirmed],
    queryFn: ({ signal }) => api.post<TraceResult>("/api/chat/inspect-token", { run_id: runId, step: checkpoint,
      revision: record?.revision, ids, ...(confirmed ? { confirm_private: true } : {}) }, { signal }),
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
      <button type="button" className="button button--small" disabled={index === 0} onClick={() => onChoose(index - 1)}>Previous token</button>
      <strong aria-live="polite">Reply {replyNumber} · token {index + 1} of {reply.steps.length} · <code>{exactText(step.token.text)}</code></strong>
      <button type="button" className="button button--small" disabled={index + 1 >= reply.steps.length} onClick={() => onChoose(index + 1)}>Next token</button>
    </div>
    {onOpenMicroscope && <div className="reply-path__navigation">
      <button className="button button--primary" type="button" onClick={() => {
        const text = onOpenMicroscope(index);
        setHandoffError(text ? { index, text } : undefined);
      }}>Open this piece in the model microscope</button>
      <Link to={guideHref("docs/follow-a-chat-decision.md")}>Guide to this Chat decision</Link>
    </div>}
    {handoffError?.index === index && <p role="alert">{handoffError.text}</p>}
    <ol className="reply-path__grid reply-path__stages" aria-label="Three stages of this decision">
      <li><h3>Read the input</h3><p>The words leading up to a reply give it context. Only the pieces inside the model’s window can affect this guess.</p>{ids ? <><p>{formatCount(ids.length)} tokens fit. {formatCount(total - ids.length)} earlier tokens fell outside the window.</p>
        <details><summary>Read the formatted script and retained ids</summary><p>Conversation as formatted for this reply</p><pre>{reply.prompt}</pre>
          <p>Token ids in this step’s input order</p><pre>{ids.join(" ")}</pre></details>
        <span className="reply-path__value" aria-label="Last retained token id">Last input id {ids.at(-1)}</span></>
        : <p>The original server did not record the exact input window.</p>}</li>
      <li><h3>Score the next piece</h3><p>Several pieces could come next. The layers give each one a score so their chances can be compared.</p>
        {draw && Number.isFinite(draw.logit) && Number.isFinite(draw.base_prob) && <p>For <code>{exactText(step.token.text)}</code> the score was {draw.logit.toPrecision(4)}. Its probability before the settings was {formatProbability(draw.base_prob)}.</p>}
        {record && <p>Temperature {record.temperature} · {record.top_k ? `keep the top ${record.top_k}` : "keep all candidates"}.</p>}</li>
      <li><h3>Choose and append</h3><p>Choosing one piece turns the possible endings into the next part of this reply. Added <code>{exactText(step.token.text)}</code>, id {step.token.id}. If the reply continues, the next step reads it too.</p>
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
      {!requested && <button className="button" type="button" onClick={() => { onChoose(index); setRequestedStep(step); }}>Calculate this token’s path</button>}
      {requested && (trace.isError ? <ErrorState error={trace.error} retry={() => void trace.refetch()} /> : trace.data ? <MeasuredPath trace={trace.data} /> : <Loading label="Calculating one token’s path" />)}
      {trace.data && requested && <div className="reply-path__navigation">
        <ChatPointLink runId={runId} checkpoint={checkpoint} reply={reply} index={index} confirmed={confirmed} panel="attention">Explore attention at this decision</ChatPointLink>
        <ChatPointLink runId={runId} checkpoint={checkpoint} reply={reply} index={index} confirmed={confirmed} panel="walkthrough">Open the full calculation</ChatPointLink>
      </div>}
    </> : <p className="section__note">A verified internal calculation is unavailable for this reply. The timeline shows the events the server recorded.</p>}
  </section>;
}
