/**
 * The Walkthrough: the chosen token followed through every operation of the forward
 * pass, with the real numbers going in and coming out and the line of code that does
 * each (`POST /api/inspect/trace`).
 *
 * - Above, the flow view (`FlowView`): the whole pass as one diagram; choosing a part
 *   opens its step here.
 * - Below, the steps: a list grouped by stage and block, the current step in the
 *   middle (its formula, its inputs and output drawn by `TraceValue`, the sentence on
 *   what just happened) and beside it the code with that step's line marked. Next and
 *   Previous (buttons, or the left and right arrow keys anywhere in the panel except
 *   in a control that uses them itself), a head picker for the attention steps, and
 *   "Jump to" a block.
 *
 * One request per checkpoint, prompt (as the panels' token ids), token and head, kept
 * by TanStack Query, so going back to a head already seen asks nothing. Choosing
 * another head or token keeps the same step open (a model's steps are the same for
 * every head and token), showing the old numbers marked as updating until the new
 * ones arrive. A model built without a part has no step for it, and the panel says
 * which parts were left out.
 */

import { Explained } from "../../components/ControlHelp";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import type { TraceStep } from "../../api/types";
import { type KeyboardEvent, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { ReproduceThis } from "../../components/ReproduceThis";
import { SeeElsewhere } from "../../components/SeeElsewhere";
import { ErrorState, Loading } from "../../components/StateViews";
import { exactText } from "../../components/TokenStrip";
import type { ExplainTopic } from "../../content/explain";
import { ATTENTION_THRESHOLD, type FlowNode, layoutFlow } from "./flow";
import { FlowView } from "./FlowView";
import { formatPercent } from "./odds";
import { Panel, type StageProps } from "./Panel";
import { attentionRowQuery, traceQuery } from "./queries";
import { TraceValue } from "./TraceValue";
import { blockCount, firstStepOfBlock, groupSteps, nextStep, prevStep, removedParts, STAGE_TOPIC, stageOf } from "./walk";
import "./walkthrough.css";

/** Keys a control keeps for itself: the panel's own arrow keys stand aside for them. */
const OWN_ARROWS = "input, select, textarea, [contenteditable], [data-own-arrows], pre";

/** How many tokens the chosen one may attend to: itself and those before it, or all of them without the causal mask. */
function visibleCount(steps: TraceStep[], position: number, count: number): number {
  return steps.some((step) => step.id === "mask") ? position + 1 : count;
}

/** What every line's thickness in the flow view shows, said exactly as `flow.ts` draws it. */
function WidthKey({ position, mlp, replaced }: { position: boolean; mlp: boolean; replaced: boolean }) {
  return (
    <ul className="walk__key">
      <li>
        <strong>Lengths</strong> use one square-root scale. This covers the chosen token's stream, the token vector{position && " and the position vector"} at the start,
        and the attention output{mlp && " and the MLP output"} that {replaced ? (mlp ? "replace" : "replaces") : (mlp ? "are added to" : "is added to")} the stream.
        A vector's length is the square root of the sum of its numbers squared. A zero-length vector still has a thin line and the longest vector is 12 drawing units wide.
      </li>
      <li>
        <strong>Shares</strong>: from a token to a head, that head's attention weight from the chosen token (links under {formatPercent(ATTENTION_THRESHOLD)} are left
        out). A link to a candidate shows its probability. On this separate scale, equal changes in share add the same thickness.
        A share of 0% is 0.75 drawing units wide and 100% is 8. Zoom scales both kinds of line together.
      </li>
      <li>
        <strong>Dashed lines</strong> show a connection without using thickness to show a value. The diagram uses them for the other tokens' streams and the connections
        from the heads to the attention output, whose lengths are not drawn.
        {mlp || replaced ? <> Some connections are dashed by design{mlp && " where the MLP reads the stream"}{mlp && replaced && " and"}{replaced && " for the stream a block replaces"}.</> : null}
      </li>
    </ul>
  );
}

export interface WalkthroughProps extends StageProps {
  /** The model was built with weight tying off (`tie_weights` false in its run's settings). */
  untied?: boolean;
  /** Open a block's GELU step (its neurons), when another panel asks: a new `nonce` each time. */
  openMlp?: { layer: number; nonce: number } | null;
}

export function Walkthrough({ inputs, position, result, onSelectPosition, untied = false, openMlp = null }: WalkthroughProps) {
  const { tokens, arch } = result;
  const ids = useMemo(() => tokens.map((token) => token.id), [tokens]);
  const [chosenHead, setHead] = useState(0);
  const head = Math.min(chosenHead, Math.max(arch.n_head - 1, 0));
  const [chosenIndex, setIndex] = useState(0);
  const trace = useQuery({ ...traceQuery(inputs.runId, inputs.step, ids, position, head), placeholderData: keepPreviousData });
  // The same question the Attention panel asks, so it is answered once for both.
  const rows = useQuery(attentionRowQuery(inputs, position));
  const listRef = useRef<HTMLOListElement>(null);
  const headId = useId();
  const jumpId = useId();

  const steps = trace.data?.steps ?? [];
  const index = Math.min(chosenIndex, Math.max(steps.length - 1, 0));
  const step = steps[index];
  const groups = useMemo(() => groupSteps(steps), [steps]);
  const removed = useMemo(() => removedParts(steps, untied), [steps, untied]);
  const widthKey = {
    position: steps.some((one) => one.id === "pos_emb"),
    mlp: steps.some((one) => one.id === "mlp_down"),
    replaced: steps.some((one) => one.id === "replace_attn"),
  };
  const blocks = blockCount(steps);
  const attention = rows.data?.attention_row && rows.data.position === trace.data?.position ? rows.data.attention_row : null;
  const layout = useMemo(
    () => (trace.data ? layoutFlow({ tokens: trace.data.tokens, position: trace.data.position, steps: trace.data.steps, attention, nHead: arch.n_head }) : null),
    [trace.data, attention, arch.n_head],
  );

  // Asked to open a block's neurons (from the Neurons panel): its GELU step, once the steps are here.
  const openedFor = useRef<number | null>(null);
  useEffect(() => {
    if (!openMlp || openedFor.current === openMlp.nonce || steps.length === 0) return;
    openedFor.current = openMlp.nonce;
    const gelu = steps.findIndex((one) => one.id === "gelu" && one.layer === openMlp.layer);
    setIndex(gelu >= 0 ? gelu : Math.max(0, firstStepOfBlock(steps, openMlp.layer)));
  }, [openMlp, steps]);

  // Keep the current step in view inside the list (not the page).
  useLayoutEffect(() => {
    const list = listRef.current;
    const item = list?.querySelector<HTMLElement>('[aria-current="step"]');
    if (!list || !item) return;
    const top = item.offsetTop - list.offsetTop;
    if (top < list.scrollTop || top + item.offsetHeight > list.scrollTop + list.clientHeight) list.scrollTop = Math.max(0, top - list.clientHeight / 2);
  }, [index, steps.length]);

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if ((event.target as HTMLElement).closest(OWN_ARROWS)) return;
    event.preventDefault();
    setIndex(event.key === "ArrowRight" ? nextStep(index, steps.length) : prevStep(index));
  };

  const choosePart = (node: FlowNode) => {
    if (node.kind === "token" && node.token !== null && node.token !== position) {
      onSelectPosition(node.token);
      return;
    }
    if (node.head !== null) setHead(node.head);
    if (node.step >= 0) setIndex(node.step);
  };

  const stage = step ? stageOf(step) : "embeddings";
  const topics: ExplainTopic[] = ["walkthrough", STAGE_TOPIC[stage]];
  const chosen = tokens[position];

  let content;
  if (trace.isPending) content = <Loading label="Following the token through the model" />;
  else if (trace.isError) content = <ErrorState error={trace.error} retry={() => void trace.refetch()} />;
  else if (!step || !layout) content = <p className="explore-panel__note">The model sent no steps for this token.</p>;
  else {
    const updating = trace.isPlaceholderData;
    const jumpValue = step.layer !== null ? `block-${step.layer}` : stage === "embeddings" ? "embeddings" : "output";
    const jump = (value: string) => {
      if (value === "embeddings") setIndex(0);
      else if (value === "output") setIndex(steps.findIndex((one) => stageOf(one) === "output"));
      else setIndex(Math.max(0, firstStepOfBlock(steps, Number(value.slice("block-".length)))));
    };
    content = (
      <div className="walk" onKeyDown={onKeyDown}>
        {removed.length > 0 ? (
          <div className="walk__removed">
            <p>This model was built with parts left out, so their steps are not here:</p>
            <ul>
              {removed.map((part) => (
                <li key={part}>{part}</li>
              ))}
            </ul>
          </div>
        ) : null}

        <section className="walk__flow" aria-labelledby={`${headId}-flow`}>
          <h3 className="explore-panel__subtitle" id={`${headId}-flow`}>
            The whole forward pass
          </h3>
          <p className="explore-panel__note">
            The prompt's tokens are on the left, the chosen token's stream runs along the bottom through every block, and the likeliest next tokens are on the right.
          </p>
          <ul className="walk__visual-key" aria-label="How to read the connecting lines">
            <li><span className="walk__line-sample" aria-hidden="true" /><span><strong>Number lists</strong> Thicker means a greater vector length, not greater importance.</span></li>
            <li><span className="walk__line-sample walk__line-sample--share" aria-hidden="true" /><span><strong>Attention and chances</strong> Thicker means a larger share. This uses a different scale.</span></li>
            <li><span className="walk__line-sample walk__line-sample--dashed" aria-hidden="true" /><span><strong>Dashed</strong> Shows a connection; thickness does not represent a value.</span></li>
          </ul>
          {layout.thinned ? (
            <p className="explore-panel__note">
              There are {layout.thinned.total} attention links of {formatPercent(ATTENTION_THRESHOLD)} or more; to keep the diagram smooth only the{" "}
              {layout.thinned.shown} of {(layout.thinned.threshold * 100).toFixed(1)}% or more are drawn.
            </p>
          ) : null}
          {layout.hasAttention && !layout.links.some((link) => link.kind === "attention") ? (
            <p className="explore-panel__note">
              No head gives any token {formatPercent(ATTENTION_THRESHOLD)} or more of the chosen token's attention: every head spreads its weight thinly over the{" "}
              {visibleCount(steps, position, tokens.length)} tokens it can see, so no attention links are drawn. The diagram in words still gives each head's largest weights.
            </p>
          ) : null}
          {rows.isPending ? <p className="explore-panel__note">Reading every head's attention…</p> : null}
          {rows.isError ? <ErrorState error={rows.error} retry={() => void rows.refetch()} /> : null}
          <FlowView layout={layout} currentStep={index} head={head} onChoose={choosePart} />
          <details className="walk__words">
            <summary>The diagram in words</summary>
            <WidthKey {...widthKey} />
            <ol aria-label="The forward pass, stage by stage">
              {layout.stages.map((words) => (
                <li key={words}>{words}</li>
              ))}
            </ol>
          </details>
          <p className="walk__credit">
            The idea for this diagram comes from Transformer Explainer by the Polo Club of Data Science at Georgia Tech (MIT licence); it is drawn here from your own
            model's numbers, with none of its code.
          </p>
          <SeeElsewhere topic="forward-pass" />
        </section>

        <div className="walk__controls">
          {/* At either end the button says it does nothing (aria-disabled) but keeps its
              focus, so the arrow keys and Tab carry on from where the person is. */}
          <button type="button" className="button button--small" data-no-explain="navigation" onClick={() => setIndex(prevStep(index))} aria-disabled={index === 0}>
            Previous step
          </button>
          <button type="button" className="button button--small button--primary" data-no-explain="navigation" onClick={() => setIndex(nextStep(index, steps.length))} aria-disabled={index === steps.length - 1}>
            Next step
          </button>
          <Explained id="explore.walkthrough.head">
            {control => <label className="field walk__field" htmlFor={headId}>
            <span className="field__label">Head</span>
            <select {...control} id={headId} className="field__input" value={head} onChange={(event) => setHead(Number(event.target.value))}>
              {Array.from({ length: arch.n_head }, (_, one) => (
                <option key={one} value={one}>
                  Head {one + 1}
                </option>
              ))}
            </select>
          </label>}
          </Explained>
          <Explained id="explore.walkthrough.jump">
            {control => <label className="field walk__field" htmlFor={jumpId}>
            <span className="field__label">Jump to</span>
            <select {...control} id={jumpId} className="field__input" value={jumpValue} onChange={(event) => jump(event.target.value)}>
              <option value="embeddings">Embeddings</option>
              {Array.from({ length: blocks }, (_, layer) => (
                <option key={layer} value={`block-${layer}`}>
                  Block {layer + 1}
                </option>
              ))}
              <option value="output">Output</option>
            </select>
          </label>}
          </Explained>
          <span className="walk__keys">or the ← and → keys</span>
        </div>

        <div className="walk__body">
          <nav className="walk__list" aria-label="Steps">
            <ol ref={listRef} className="walk__groups">
              {groups.map((group) => (
                <li key={group.key} className="walk__group">
                  <p className="walk__group-title">{group.title}</p>
                  <ol className="walk__steps">
                    {group.steps.map(({ step: one, index: at }) => (
                      <li key={at}>
                        <button
                          type="button"
                          className={at === index ? "walk__step walk__step--current" : "walk__step"}
                          aria-current={at === index ? "step" : undefined}
                          aria-label={`${group.title}: ${one.title}`}
                          data-no-explain="navigation"
                          onClick={() => setIndex(at)}
                        >
                          {one.title}
                        </button>
                      </li>
                    ))}
                  </ol>
                </li>
              ))}
            </ol>
          </nav>

          <article className={updating ? "walk__current walk__current--updating" : "walk__current"} data-testid="walk-current" data-step={step.id} data-layer={step.layer ?? ""} aria-busy={updating}>
            <header className="walk__current-header">
              <p className="walk__eyebrow">
                {groups.find((group) => group.steps.some((placed) => placed.index === index))?.title}
                {step.head !== null ? ` · head ${step.head + 1}` : ""}
              </p>
              <h3 className="walk__title">{step.title}</h3>
              <p className="walk__count">
                Step {index + 1} of {steps.length}
                {updating ? " · updating…" : ""}
              </p>
            </header>
            <pre className="walk__formula">
              <code>{step.formula}</code>
            </pre>
            <p className="walk__note">{step.note}</p>
            <div className="walk__values">
              <h4 className="walk__values-title">{step.inputs.length === 1 ? "In" : "In, one by one"}</h4>
              {step.inputs.map((value, at) => (
                <TraceValue key={`${step.id}-${step.layer}-in-${at}`} value={value} />
              ))}
              <h4 className="walk__values-title">Out</h4>
              <TraceValue key={`${step.id}-${step.layer}-out`} value={step.output} />
            </div>
          </article>

          <div className="walk__code">
            <CodeExcerpt name={step.excerpt} highlightLine={step.line} />
          </div>
        </div>
      </div>
    );
  }

  return (
    <Panel
      section="walkthrough"
      title="Walkthrough"
      lede={
        <>
          Follow the chosen token{chosen ? <> <code>{exactText(chosen.text)}</code></> : null} through every operation of the forward pass, with the real numbers going
          in and out and the line of code that does each.
        </>
      }
      topics={topics}
    >
      {content}
      <ReproduceThis
        name="trace_step"
        request={step && !trace.isPlaceholderData ? { run_id: inputs.runId, step: inputs.step, ids, position, head, layer: step.layer ?? 0, operation: step.id } : null}
        emptyReason="A program is available once the walkthrough has shown an operation for this token."
      />
    </Panel>
  );
}
