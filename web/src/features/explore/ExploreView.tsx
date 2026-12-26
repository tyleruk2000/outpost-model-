/**
 * One checkpoint, one prompt: the pickers and the prompt box, the prompt's tokens with
 * one chosen, the "you are here" pipeline, then the panel index (the panels grouped by
 * the question each answers, as many as the model's kind lists) beside one panel at a
 * time. The panel shown is `panel=` in the address (`shownPanel`), so every link to a
 * panel still lands on it. A panel is drawn, and asks the server for its numbers, the
 * first time it is shown; one shown before stays drawn but hidden, so Step through's
 * written tokens and a panel's own choices survive a visit to another panel.
 *
 * Choosing a generated token in Step through makes it the *moment* every panel shows:
 * the prompt and the generated text up to that token, with that token chosen. The
 * prompt box and the address keep the prompt itself, so Step through is not started
 * again; a new prompt or checkpoint ends the moment.
 */

import { GlossaryTerm } from "../../components/GlossaryTerm";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { type ReactNode, useLayoutEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router";
import type { AblationMode, ArchInfo, RunInfo, SwitchedOff, Token } from "../../api/types";
import { runPrivacyWarning, usePrivateModelConsent } from "../../components/PrivateModelConsent";
import { formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { type TokenMark, TokenStrip } from "../../components/TokenStrip";
import { datasetQuery } from "../../api/datasetQueries";
import { kindsQuery } from "../../api/trainQueries";
import { formatOff, parseMode, resolveOff } from "./ablation";
import { AttentionPanel } from "./AttentionPanel";
import { Attribution } from "./Attribution";
import { CheckpointPicker } from "./CheckpointPicker";
import { Compare } from "./Compare";
import { EmbeddingsPanel } from "./EmbeddingsPanel";
import { LayersPanel } from "./LayersPanel";
import { Neurons } from "./Neurons";
import { OddsPanel } from "./OddsPanel";
import { Panel, type StageProps, sectionId } from "./Panel";
import { PanelIndex, PanelNeighbours } from "./PanelIndex";
import { ChosenToken, Pipeline } from "./Pipeline";
import { PromptForm } from "./PromptForm";
import { encodeQuery, type PromptInputs, promptQuery, vocabQuery } from "./queries";
import { chooseStep, defaultPrompt, type ExploreParams, panelOrder, SECTIONS, type Section, shownPanel, writeParams } from "./state";
import { type Moment, STEP_LEDE, STEP_TOPICS, StepThrough } from "./StepThrough";
import { Surprise } from "./Surprise";
import { DamagedBanner } from "./SwitchOff";
import { TokensPanel } from "./TokensPanel";
import { Walkthrough } from "./Walkthrough";

export interface ExploreViewProps {
  run: RunInfo;
  runs: RunInfo[];
  params: ExploreParams;
}

function hasWords(value: unknown): boolean {
  return typeof value === "string" && value.trim() !== "";
}

/**
 * The moment's marks on the tokens the panels were given: the moment's own ids, or
 * their last `block_size` when the server cut them to the context.
 */
export function alignMarks(shown: Token[], moment: Moment): Record<number, TokenMark> {
  const start = moment.tokens.length - shown.length;
  if (start < 0 || shown.some((token, index) => token.id !== moment.tokens[start + index]?.id)) return {};
  const marks: Record<number, TokenMark> = {};
  for (const [key, mark] of Object.entries(moment.marks)) {
    const index = Number(key) - start;
    if (index >= 0) marks[index] = mark;
  }
  return marks;
}

/** Why a model has no walkthrough when it gives no reason of its own. */
export const NO_WALKTHROUGH =
  "the walkthrough follows the hand-written GPT's own code line by line, and this kind of model does not offer it.";

/** The Walkthrough, for a model whose build offers it; for one that does not, the reason, in its place. */
function WalkthroughSection({ untied, openMlp, ...props }: StageProps & { untied: boolean; openMlp: { layer: number; nonce: number } | null }) {
  const { arch } = props.result;
  if (arch.abilities?.includes("walkthrough")) return <Walkthrough {...props} untied={untied} openMlp={openMlp} />;
  return (
    <p className="section__note" data-section="walkthrough" id={sectionId("walkthrough")} tabIndex={-1}>
      No walkthrough for this model: {arch.unavailable?.walkthrough ?? NO_WALKTHROUGH}
    </p>
  );
}

/** Why a model has no surprise or neurons panel when it gives no reason of its own. */
export const NO_SURPRISE = "this kind of model does not offer to score a text token by token.";
export const NO_NEURONS = "this kind of model does not offer to show what its neurons respond to.";

/** Why a model cannot be split into parts when it gives no reason of its own. */
export const NO_COMPONENTS = "this kind of model does not offer to split its answer into parts or to switch parts off.";

/** Whether `arch` can be split into parts and have them switched off (the "components" ability). */
function canSwitchOff(arch: ArchInfo | undefined): boolean {
  return arch?.abilities?.includes("components") ?? false;
}

export function ExploreView({ run, runs, params }: ExploreViewProps) {
  const [search, setSearch] = useSearchParams();
  const update = (changes: Partial<ExploreParams>, replace = false) => {
    const next = writeParams(search, changes);
    if ("text" in changes || "ids" in changes || "run" in changes || "step" in changes) next.delete("chat");
    setSearch(next, { replace });
  };
  const kinds = useQuery(kindsQuery);
  const step = chooseStep(run, params.step) as number;

  // With no prompt in the address and no words in the run's sample prompt, the first
  // words of its training text make the default.
  const datasetId = typeof run.config.dataset_id === "string" ? run.config.dataset_id : null;
  const needsPreview = params.ids === null && params.text === null && !hasWords(run.config.sample_prompt) && datasetId !== null;
  const dataset = useQuery({ ...datasetQuery(datasetId ?? ""), enabled: needsPreview });
  const choosingPrompt = needsPreview && dataset.isPending;
  const text = params.text ?? (params.ids ? "" : defaultPrompt(run, dataset.data?.preview));
  // Token ids in the address (a link from Chat) are the prompt as they are; the text
  // stays for the prompt box, and for a second checkpoint with another tokeniser.
  const givenIds = params.ids;
  const base: PromptInputs = givenIds ? { runId: run.id, step, text, ids: givenIds } : { runId: run.id, step, text };
  // What is switched off is part of it: Step through starts again when that changes.
  const consent = usePrivateModelConsent(run.id, runPrivacyWarning(run));
  const baseKey = `${consent.scope}\u0000${step}\u0000${givenIds ? `ids:${givenIds.join(",")}` : text}\u0000${params.off ? `${params.off}:${params.mode ?? "zero"}` : ""}`;
  // A moment of Step through, kept only while the prompt it was made from is the one open.
  const [chosenMoment, setMoment] = useState<{ key: string; moment: Moment } | null>(null);
  const moment = chosenMoment?.key === baseKey ? chosenMoment.moment : null;
  // The moment is inspected by its ids, so the panels see exactly what the model generated from.
  const inputs: PromptInputs = moment ? { ...base, text: moment.text, ids: moment.ids } : base;
  const basePrompt = useQuery({ ...promptQuery(base), enabled: !choosingPrompt, placeholderData: keepPreviousData });
  // Inspection keeps only the last `block_size` tokens; Step through starts from all of them.
  // With ids, the whole prompt is those ids, named from the model's vocabulary.
  const cut = basePrompt.isSuccess && !basePrompt.isPlaceholderData && basePrompt.data.truncated;
  const wholeText = useQuery({ ...encodeQuery(run.id, step, text), enabled: cut && !givenIds });
  const vocab = useQuery({ ...vocabQuery(run.id, step), enabled: cut && givenIds !== null });
  const wholePrompt = givenIds ? vocab : wholeText;
  const wholeTokens = givenIds ? vocab.data && givenIds.map((id) => vocab.data[id] ?? { id, text: "\ufffd" }) : wholeText.data?.tokens;
  const promptTokens = cut ? wholeTokens : basePrompt.data?.tokens;
  const prompt = useQuery({ ...promptQuery(inputs), enabled: !choosingPrompt, placeholderData: keepPreviousData });

  // What is switched off (`off=`, `mode=`): only the parts this model has, and none
  // for a model that cannot have parts switched off.
  const arch = prompt.data?.arch ?? basePrompt.data?.arch;
  const switching = canSwitchOff(arch);
  const mode = parseMode(params.mode);
  const { off, ablation, notes: offNotes } = resolveOff(params.off, mode, arch, switching);
  const setOff = (next: SwitchedOff[]) => update({ off: formatOff(next) || null }, true);
  const setMode = (next: AblationMode) => update({ mode: next === "mean" ? "mean" : null }, true);

  const ready = prompt.isSuccess && !prompt.isPlaceholderData;

  const kind = kinds.data?.find((one) => one.id === run.kind);
  // The Walkthrough is an ability (the hand-written GPT's), not one of a kind's panels:
  // its place is always there, holding either the panel or the reason a model has none.
  // Attribution is an ability too: its place holds the panel or the reason a model has none.
  // So are Surprise and Neurons.
  const abilityPanels: Section[] = ["walkthrough", "attribution", "surprise", "neurons"];
  const panels = SECTIONS.filter((section) => abilityPanels.includes(section) || kind?.explore_panels.includes(section));
  const current = shownPanel(params, panels);
  // Every panel shown so far stays drawn (hidden when another is shown), so its state lives on.
  const [visited, setVisited] = useState<Section[]>([]);
  if (kind && !visited.includes(current)) setVisited([...visited, current]);
  const drawn = (section: Section) => section === current || visited.includes(section);
  const hrefFor = (section: Section) => `?${writeParams(search, { panel: section })}`;
  // Focus moves to a panel chosen from the index once it is drawn, before paint.
  const focusPanel = useRef<Section | null>(null);
  const go = (section: Section, how: "choose" | "step" = "choose") => {
    focusPanel.current = how === "choose" ? section : null;
    update({ panel: section }, true);
  };
  useLayoutEffect(() => {
    const wanted = focusPanel.current;
    if (wanted === null || wanted !== current) return;
    const element = document.getElementById(sectionId(wanted));
    if (!element) return;
    focusPanel.current = null;
    element.focus({ preventScroll: true });
    element.scrollIntoView?.({ block: "start" });
  });
  // A link to a panel brings it into view once it is drawn, without taking focus.
  const linked = useRef(params.panel !== null);
  useLayoutEffect(() => {
    if (!linked.current || !ready) return;
    const element = document.getElementById(sectionId(current));
    if (!element) return;
    linked.current = false;
    element.scrollIntoView?.({ block: "start" });
  });
  // The Neurons panel opening a block's MLP in the walkthrough: a new nonce each time it asks.
  const [openMlp, setOpenMlp] = useState<{ layer: number; nonce: number } | null>(null);
  const pickers = (
    <div className="explore-pickers">
      <CheckpointPicker
        runs={runs}
        run={run}
        step={step}
        runLabel="Run"
        stepLabel="Checkpoint"
        // Ids belong to one run's vocabulary: another run is given the text.
        onChange={(id, at) => update(id === run.id ? { step: at, pos: null } : { run: id, step: null, pos: null, ids: null })}
      />
      {prompt.data ? (
        <p className="explore-pickers__arch">
          {prompt.data.arch.n_layer} {prompt.data.arch.n_layer === 1 ? "layer" : "layers"} · {prompt.data.arch.n_head}{" "}
          <GlossaryTerm term="Attention heads">heads</GlossaryTerm> · <GlossaryTerm term="Width">width</GlossaryTerm>{" "}
          {prompt.data.arch.n_embd} · <GlossaryTerm term="Context length">context</GlossaryTerm> {formatCount(prompt.data.arch.block_size)} · vocabulary {formatCount(prompt.data.arch.vocab_size)} ·{" "}
          {formatCount(prompt.data.arch.parameters)} <GlossaryTerm term="Parameter">parameters</GlossaryTerm>
        </p>
      ) : null}
    </div>
  );

  const form = (
    <>
      <PromptForm key={text} text={text} onSubmit={next => update({ text: next, pos: null, ids: null })} busy={prompt.isFetching && !choosingPrompt} />
      {givenIds ? (
        <p className="note">
          This prompt is the <span className="num">{formatCount(givenIds.length)}</span> token ids the link gave, read exactly as they are, not cut from the text
          again. Run a prompt to type your own.
        </p>
      ) : null}
    </>
  );

  // The chosen token, in the tokens the panels are given.
  const T = prompt.data?.tokens.length ?? 0;
  const position = params.pos !== null && params.pos < T ? params.pos : T - 1;
  const choose = (next: number) => update({ pos: Math.max(0, Math.min(T - 1, next)) }, true);

  /** Which panel each of the model's stages is: drawn once shown, hidden when another is shown. */
  const keep = (section: Section, element: ReactNode) =>
    drawn(section) ? <div key={section} className="explore-stage__panel" hidden={section !== current}>{element}</div> : null;

  // The prompt's tokens sit in the prompt's own card, under the text they are cut from;
  // the Pipeline follows the card. Together with the lesson moving below the panels
  // (ExploreScreen), this brings the first panel's picture into the first screen.
  let strip: ReactNode = null;
  let top: ReactNode = null;
  let stageBody: ReactNode;
  let chosen: ReactNode = null;
  if (choosingPrompt || prompt.isPending) stageBody = <Loading label="Running the prompt through the model" />;
  else if (prompt.isError) stageBody = <ErrorState error={prompt.error} retry={() => void prompt.refetch()} />;
  else if (kinds.isPending) stageBody = <Loading label="Loading what this model can show" />;
  else if (kinds.isError) stageBody = <ErrorState error={kinds.error} retry={() => void kinds.refetch()} />;
  else {
    const result = prompt.data;
    const marks: Record<number, TokenMark> = {};
    if (moment) Object.assign(marks, alignMarks(result.tokens, moment));
    for (const index of result.unknown) marks[index] = "unknown";
    const shared = { inputs, position, result, onSelectPosition: choose };
    chosen = <ChosenToken tokens={result.tokens} position={position} onSelectPosition={choose} />;
    strip = (
        <div className={ready ? "explore-strip" : "explore-strip explore-strip--stale"} aria-busy={!ready}>
          {moment ? (
            <p className="explore-strip__moment">
              <span>
                The prompt and the text generated up to step <span className="num">{moment.step + 1}</span> of Step through, as every panel sees it.
              </span>
              <button type="button" className="button button--small" data-no-explain="view" onClick={() => setMoment(null)}>
                Back to the prompt
              </button>
            </p>
          ) : null}
          <TokenStrip tokens={result.tokens} marks={marks} selected={position} onSelect={choose} explain="explore.prompt.token" label="Tokens of the prompt" />
        </div>
    );
    top = <Pipeline arch={result.arch} panels={panels} current={current} onGo={(section) => go(section)} />;
    const regular: Partial<Record<Section, ReactNode>> = ready ? {
      tokens: panels.includes("tokens") ? <TokensPanel {...shared} tokeniserId={typeof run.config.tokeniser_id === "string" ? run.config.tokeniser_id : null} /> : null,
      embeddings: panels.includes("embeddings") ? <EmbeddingsPanel {...shared} /> : null,
      attention: panels.includes("attention") ? <AttentionPanel {...shared} run={run} /> : null,
      layers: panels.includes("layers") ? <LayersPanel {...shared} /> : null,
      neurons: result.arch.abilities?.includes("neurons") ? (
        <Neurons
          {...shared}
          run={run}
          arch={result.arch}
          params={params}
          update={update}
          onOpenWalkthrough={
            result.arch.abilities.includes("walkthrough")
              ? (layer) => {
                  setOpenMlp((last) => ({ layer, nonce: (last?.nonce ?? 0) + 1 }));
                  go("walkthrough");
                }
              : undefined
          }
        />
      ) : (
        <p className="section__note" data-section="neurons" id={sectionId("neurons")} tabIndex={-1}>
          No neurons panel for this model: {result.arch.unavailable?.neurons ?? NO_NEURONS}
        </p>
      ),
      odds: panels.includes("odds") ? <OddsPanel {...shared} ablation={ablation} /> : null,
      attribution: switching ? (
        <Attribution
          {...shared}
          arch={result.arch}
          positions={run.config.use_position !== false}
          off={off}
          mode={mode}
          ablation={ablation}
          onChangeOff={setOff}
          onMode={setMode}
        />
      ) : (
        <p className="section__note" data-section="attribution" id={sectionId("attribution")} tabIndex={-1}>
          No attribution or switching off for this model: {result.arch.unavailable?.components ?? NO_COMPONENTS}
        </p>
      ),
      surprise: result.arch.abilities?.includes("surprise") ? (
        <Surprise
          run={run}
          runs={runs}
          step={step}
          promptText={inputs.text}
          promptIds={inputs.ids ?? null}
          vocabSize={result.arch.vocab_size}
          blockSize={result.arch.block_size}
          params={params}
          update={update}
        />
      ) : (
        <p className="section__note" data-section="surprise" id={sectionId("surprise")} tabIndex={-1}>
          No surprise panel for this model: {result.arch.unavailable?.surprise ?? NO_SURPRISE}
        </p>
      ),
      walkthrough: panels.includes("walkthrough") ? <WalkthroughSection {...shared} untied={run.config.tie_weights === false} openMlp={openMlp} /> : null,
    } : {};
    stageBody = (
      <>
        {ablation && ready ? (
          <DamagedBanner inputs={inputs} position={position} ablation={ablation} notes={offNotes} onPutBack={() => setOff([])} />
        ) : null}
        {ready && !ablation && offNotes.length > 0 ? (
          <div className="note" role="status">
            {offNotes.map((note) => <p key={note}>{note}</p>)}
          </div>
        ) : null}
        {!ready && current !== "step" ? <Loading label="Running the new prompt" /> : null}
        {ready ? panelOrder(panels).filter((section) => section !== "step" && section !== "compare").map((section) => keep(section, regular[section])) : null}
      </>
    );
  }

  // Outside the panels' loading and error states: while they load a new moment, or
  // fail on one, the generated text stays.
  const showStep = panels.includes("step") && basePrompt.isSuccess && !basePrompt.isPlaceholderData;
  // A prompt longer than the context is encoded whole first, since generation starts
  // from all of it: until that answers, the panel says so (or why it cannot start).
  const stepWaiting =
    showStep && !promptTokens ? (
      <Panel section="step" title="Step through" lede={STEP_LEDE} topics={STEP_TOPICS}>
        {wholePrompt.isError ? (
          <ErrorState error={wholePrompt.error} retry={() => void wholePrompt.refetch()} />
        ) : (
          <Loading label="Reading the whole prompt, which is longer than the context" />
        )}
      </Panel>
    ) : null;
  const stepThrough =
    showStep && promptTokens ? (
      <StepThrough
        key={baseKey}
        consent={consent}
        runId={run.id}
        step={step}
        prompt={text}
        arch={basePrompt.data.arch}
        promptTokens={promptTokens}
        chosenStep={moment?.step ?? null}
        ablation={ablation}
        onChooseMoment={(next) => {
          setMoment(next ? { key: baseKey, moment: next } : null);
          update({ pos: null }, true);
        }}
      />
    ) : null;
  const compare =
    panels.includes("compare") && ready && prompt.isSuccess ? (
      <Compare run={run} step={step} runs={runs} params={params} inputs={inputs} result={prompt.data} position={position} onSelectPosition={choose} update={update} />
    ) : null;

  return (
    <div className="explore">
      <div className="explore-controls">
        {pickers}
        <div className="explore-controls__prompt">
          {form}
          {strip}
        </div>
      </div>
      {top}
      <div className="explore-layout">
        {kind ? (
          <PanelIndex panels={panels} current={current} hrefFor={hrefFor} onGo={go}>
            {chosen}
          </PanelIndex>
        ) : null}
        <div className="explore-stage">
          {stageBody}
          {keep("step", stepThrough ?? stepWaiting)}
          {keep("compare", compare)}
          {kind ? <PanelNeighbours panels={panels} current={current} hrefFor={hrefFor} onGo={go} /> : null}
        </div>
      </div>
    </div>
  );
}
