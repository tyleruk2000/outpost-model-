/**
 * One checkpoint, one prompt: the pickers and the prompt box, the prompt's tokens with
 * one chosen, the "you are here" pipeline, and the panels in the order data flows
 * through the model, as many as the model's kind lists.
 */

import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router";
import type { RunInfo } from "../../api/types";
import { formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { type TokenMark, TokenStrip } from "../../components/TokenStrip";
import { datasetQuery } from "../datasets/queries";
import { describeShape, RUN_STATUS_LABELS, shortId } from "../runs/queries";
import { kindsQuery } from "../train/queries";
import { AttentionPanel } from "./AttentionPanel";
import { EmbeddingsPanel } from "./EmbeddingsPanel";
import { LayersPanel } from "./LayersPanel";
import { OddsPanel } from "./OddsPanel";
import { sectionId } from "./Panel";
import { Pipeline } from "./Pipeline";
import { PromptForm } from "./PromptForm";
import { type PromptInputs, promptQuery } from "./queries";
import { chooseStep, defaultPrompt, type ExploreParams, SECTIONS, type Section, writeParams } from "./state";
import { TokensPanel } from "./TokensPanel";

export interface ExploreViewProps {
  run: RunInfo;
  runs: RunInfo[];
  params: ExploreParams;
}

function hasWords(value: unknown): boolean {
  return typeof value === "string" && value.trim() !== "";
}

function scrollToSection(section: Section): void {
  document.getElementById(sectionId(section))?.scrollIntoView?.({ block: "start" });
}

/** The panel nearest the top of the window as the page scrolls, for the pipeline to mark. */
function useSectionInView(enabled: boolean, onChange: (section: Section) => void): void {
  const callback = useRef(onChange);
  callback.current = onChange;
  useEffect(() => {
    if (!enabled || typeof IntersectionObserver === "undefined") return;
    const visible = new Map<Element, boolean>();
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) visible.set(entry.target, entry.isIntersecting);
        // The first panel, in page order, that crosses the band under the sticky header.
        for (const element of document.querySelectorAll("[data-section]")) {
          if (visible.get(element)) {
            callback.current(element.getAttribute("data-section") as Section);
            return;
          }
        }
      },
      { rootMargin: "-20% 0px -60% 0px" },
    );
    for (const element of document.querySelectorAll("[data-section]")) observer.observe(element);
    return () => observer.disconnect();
  }, [enabled]);
}

export function ExploreView({ run, runs, params }: ExploreViewProps) {
  const [search, setSearch] = useSearchParams();
  const update = (changes: Partial<ExploreParams>, replace = false) => setSearch(writeParams(search, changes), { replace });
  const kinds = useQuery(kindsQuery);
  const step = chooseStep(run, params.step) as number;

  // With no prompt in the address and no words in the run's sample prompt, the first
  // words of its training text make the default.
  const datasetId = typeof run.config.dataset_id === "string" ? run.config.dataset_id : null;
  const needsPreview = params.text === null && !hasWords(run.config.sample_prompt) && datasetId !== null;
  const dataset = useQuery({ ...datasetQuery(datasetId ?? ""), enabled: needsPreview });
  const choosingPrompt = needsPreview && dataset.isPending;
  const text = params.text ?? defaultPrompt(run, dataset.data?.preview);
  const inputs: PromptInputs = { runId: run.id, step, text };
  const prompt = useQuery({ ...promptQuery(inputs), enabled: !choosingPrompt, placeholderData: keepPreviousData });

  const [current, setCurrent] = useState<Section | null>(params.panel);
  const ready = prompt.isSuccess && !prompt.isPlaceholderData;
  useSectionInView(ready, setCurrent);

  // A link to a panel scrolls to it once the panels are there, and again while the
  // panels above it fill in and push it down, until the person scrolls for themselves.
  const scrolled = useRef(false);
  useEffect(() => {
    if (!ready || scrolled.current || params.panel === null) return;
    scrolled.current = true;
    const panel = params.panel;
    scrollToSection(panel);
    const timers = [400, 1000, 2000].map((ms) => setTimeout(() => scrollToSection(panel), ms));
    const stop = () => {
      for (const timer of timers) clearTimeout(timer);
    };
    const events = ["wheel", "touchstart", "keydown", "pointerdown"] as const;
    for (const name of events) window.addEventListener(name, stop, { once: true, passive: true });
    return () => {
      stop();
      for (const name of events) window.removeEventListener(name, stop);
    };
  }, [ready, params.panel]);

  const kind = kinds.data?.find((one) => one.id === run.kind);
  const panels = SECTIONS.filter((section) => kind?.explore_panels.includes(section));
  const choosable = runs.filter((one) => one.checkpoints.length > 0 || one.id === run.id);

  const pickers = (
    <div className="explore-pickers">
      <label className="field">
        <span className="field__label">Run</span>
        <select className="field__input" value={run.id} onChange={(event) => update({ run: event.target.value, step: null, pos: null })}>
          {choosable.map((one) => {
            const shape = describeShape(one.config);
            return (
              <option key={one.id} value={one.id}>
                {shortId(one.id)}
                {shape ? ` · ${shape}` : ""} · {RUN_STATUS_LABELS[one.status] ?? one.status}
              </option>
            );
          })}
        </select>
      </label>
      <label className="field">
        <span className="field__label">Checkpoint</span>
        <select className="field__input field__input--mono" value={String(step)} onChange={(event) => update({ step: Number(event.target.value), pos: null })}>
          {!run.checkpoints.includes(step) ? <option value={String(step)}>step {formatCount(step)}</option> : null}
          {[...run.checkpoints].reverse().map((one, index) => (
            <option key={one} value={String(one)}>
              step {formatCount(one)}
              {index === 0 ? " (latest)" : ""}
            </option>
          ))}
        </select>
      </label>
      {prompt.data ? (
        <p className="explore-pickers__arch">
          {prompt.data.arch.n_layer} {prompt.data.arch.n_layer === 1 ? "layer" : "layers"} · {prompt.data.arch.n_head} heads · width{" "}
          {prompt.data.arch.n_embd} · context {formatCount(prompt.data.arch.block_size)} · vocabulary {formatCount(prompt.data.arch.vocab_size)} ·{" "}
          {formatCount(prompt.data.arch.parameters)} parameters
        </p>
      ) : null}
    </div>
  );

  const form = (
    <PromptForm key={text} text={text} onSubmit={(next) => update({ text: next, pos: null })} busy={prompt.isFetching && !choosingPrompt} />
  );

  let body;
  if (choosingPrompt || prompt.isPending) body = <Loading label="Running the prompt through the model" />;
  else if (prompt.isError) body = <ErrorState error={prompt.error} retry={() => void prompt.refetch()} />;
  else if (kinds.isPending) body = <Loading label="Loading what this model can show" />;
  else if (kinds.isError) body = <ErrorState error={kinds.error} retry={() => void kinds.refetch()} />;
  else {
    const result = prompt.data;
    const T = result.tokens.length;
    const position = params.pos !== null && params.pos < T ? params.pos : T - 1;
    const choose = (next: number) => update({ pos: Math.max(0, Math.min(T - 1, next)) }, true);
    const marks: Record<number, TokenMark> = {};
    for (const index of result.unknown) marks[index] = "unknown";
    const go = (section: Section) => {
      setCurrent(section);
      update({ panel: section }, true);
      scrollToSection(section);
    };
    const shared = { inputs, position, result, onSelectPosition: choose };
    body = (
      <>
        <div className={ready ? "explore-strip" : "explore-strip explore-strip--stale"} aria-busy={!ready}>
          <TokenStrip tokens={result.tokens} marks={marks} selected={position} onSelect={choose} label="Tokens of the prompt" />
        </div>
        <Pipeline arch={result.arch} panels={panels} current={current} onGo={go} tokens={result.tokens} position={position} onSelectPosition={choose} />
        {!ready ? (
          <Loading label="Running the new prompt" />
        ) : (
          <>
            {panels.length === 0 ? <p className="section__note">This kind of model has no panels to show here.</p> : null}
            {panels.includes("tokens") ? <TokensPanel {...shared} tokeniserId={typeof run.config.tokeniser_id === "string" ? run.config.tokeniser_id : null} /> : null}
            {panels.includes("embeddings") ? <EmbeddingsPanel {...shared} /> : null}
            {panels.includes("attention") ? <AttentionPanel {...shared} /> : null}
            {panels.includes("layers") ? <LayersPanel {...shared} /> : null}
            {panels.includes("odds") ? <OddsPanel {...shared} /> : null}
          </>
        )}
      </>
    );
  }

  return (
    <div className="explore">
      <div className="explore-controls">
        {pickers}
        {form}
      </div>
      {body}
    </div>
  );
}
