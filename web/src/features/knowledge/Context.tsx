import { useMutation } from "@tanstack/react-query";
import { OllamaLocalOnly } from "../../components/OllamaLocalOnly";
import { type ChangeEvent, useId, useState } from "react";
import { useLimits } from "../../api/limits";
import { FieldProblem, describedBy } from "../../components/GenerationSettings";
import { checkNumber } from "../../components/limits";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { knowledge } from "./api";
import { ModelPicker } from "./ModelPicker";
import { PromptEvidence } from "./PromptEvidence";
import { Developer, modelTitle, passagesDidNotFit, samplingTopKDefault } from "./Teaching";
import type { Generation, JobStatus, Level, Mode, Model, PromptPreview, PromptRequest, SearchReceipt, Snapshot, WindowPolicy } from "./types";
import { shortId } from "../../components/recordNames";

const defaults = { output: "", temperature: "0", topK: "", seed: "0", context: "4096" };
type Props = { search?: SearchReceipt | undefined; snapshot?: Snapshot | undefined; current: boolean; level: Level;
  chosen: string[]; inspected: string; onInspect: (id: string) => void; revision: number; busy: boolean; onJob: (job: JobStatus) => void;
  model: Model | null; onModel: (model: Model | null) => void; onInputsChanged: () => void; initial?: PromptPreview | undefined };

export function Context({ search, snapshot, current, level, chosen, inspected, onInspect, revision, busy, onJob, model, onModel, onInputsChanged, initial }: Props) {
  const [provider, setProvider] = useState<Model["kind"]>(model?.kind ?? "native");
  const [privateModel, setPrivateModel] = useState(initial?.model.kind === "native");
  const [capacity, setCapacity] = useState<number | null>(null);
  const [consentKey, setConsentKey] = useState("");
  const [policy, setPolicy] = useState<WindowPolicy>(initial?.arms[0]?.context.window_policy ?? "require_fit");
  // Left at its default, the lab GPT's policy may fall back to keeping the newest tokens
  // when the input cannot fit; a policy the person chose (or a reopened input) is sent as it is.
  const [policyChosen, setPolicyChosen] = useState(Boolean(initial));
  const [mode, setMode] = useState<Mode>(initial?.mode ?? "with_without");
  const [settings, setSettings] = useState(initial ? {
    output: initial.generation.max_new_tokens == null ? "" : String(initial.generation.max_new_tokens),
    temperature: String(initial.generation.temperature), topK: initial.generation.top_k == null ? "" : String(initial.generation.top_k),
    seed: String(initial.generation.seed), context: String(initial.generation.num_ctx),
  } : defaults);
  const connect = useMutation({ mutationFn: knowledge.connect });
  const preview = useMutation({ mutationFn: ({ body }: { body: PromptRequest; revision: number }) => knowledge.prompt(body) });
  const generate = useMutation({ mutationFn: knowledge.compare, onSuccess: onJob });
  const connection = connect.data;
  const selected = connection?.models.find(item => model?.kind === "ollama" && model.model === item.model && model.digest === item.digest);
  const needsConsent = provider === "ollama" || privateModel || snapshot?.private || search?.private;
  const consentIdentity = JSON.stringify([search?.id, model, provider]);
  const consent = consentKey === consentIdentity;
  const generation: Generation = {
    max_new_tokens: settings.output === "" ? null : Number(settings.output),
    temperature: Number(settings.temperature), top_k: settings.topK === "" ? null : Number(settings.topK),
    seed: Number(settings.seed), num_ctx: provider === "ollama" ? Number(settings.context) : 4096,
  };
  // Each setting checked against the server's Knowledge limits (`GET /api/limits`); an
  // empty budget or top-k sends no value, and the server chooses.
  const limitsQuery = useLimits();
  const limits = limitsQuery.data;
  const bounds = limits?.generation.knowledge;
  const greedyBelow = limits?.generation.gpt.greedy_below ?? null;
  const check = (text: string, ...args: Parameters<typeof checkNumber> extends [string, ...infer Rest] ? Rest : never) => {
    const result = checkNumber(text, ...args);
    return result.ok ? null : result.problem;
  };
  const problems = bounds ? {
    output: settings.output === "" ? null : check(settings.output,
      provider === "native" ? { ...bounds.max_new_tokens, maximum: bounds.native_max_new_tokens } : bounds.max_new_tokens,
      { name: "new token budget" }),
    temperature: check(settings.temperature, bounds.temperature, { name: "temperature" }),
    topK: settings.topK === "" ? null : check(settings.topK, bounds.top_k, { name: "sampling top-k" }),
    seed: check(settings.seed, bounds.seed, { name: "seed" }),
    context: provider === "ollama" ? check(settings.context, bounds.num_ctx, { name: "configured context" }) : null,
  } : null;
  const firstProblem = problems ? Object.values(problems).find(problem => problem !== null) ?? null : "Waiting for the server's limits on these settings.";
  const ids = { output: useId(), temperature: useId(), topK: useId(), seed: useId(), context: useId() };
  const groupIds = { who: useId(), how: useId(), check: useId() };
  const requested: PromptRequest | undefined = model && search ? { model, search_id: search.id, selected_chunk_ids: mode === "model_only" ? [] : chosen,
    generation, window_policy: provider === "native" ? policy : "require_fit",
    ...(provider === "native" && !policyChosen ? { allow_policy_fallback: true as const } : {}), mode: mode, confirm_private: consent } : undefined;
  const modelReady = model?.kind === provider && (provider === "native" || connection?.local_only_attested && selected);
  const valid = requested && current && (mode === "model_only" || chosen.length > 0) && modelReady && (!needsConsent || consent) &&
    firstProblem === null;
  const reviewed = preview.data && current && preview.variables?.revision === revision &&
    JSON.stringify(preview.variables?.body) === JSON.stringify(requested) ? preview.data : undefined;
  const locked = busy || preview.isPending || generate.isPending || connect.isPending;
  let previewBlock = "";
  if (!valid && !locked) {
    if (!current || !search) previewBlock = "Run a search for this setup first.";
    else if (!modelReady) previewBlock = provider === "native" ? "Pin a saved answer model first." : "Select a verified local Ollama model first.";
    else if (mode === "with_without" && !chosen.length) previewBlock = "Choose a passage or switch to Model only.";
    else if (needsConsent && !consent) previewBlock = "Confirm use of this material above.";
    else previewBlock = `Check the reply limit and sampling settings. ${firstProblem ?? ""}`.trim();
  }
  const invalidate = () => { preview.reset(); generate.reset(); onInputsChanged(); };
  const readModels = () => { invalidate(); connect.mutate(); };
  const startGeneration = () => { if (requested && reviewed && valid) generate.mutate({ ...requested, expected_prompt_digest: reviewed.digest }); };
  const useModel = (next: Model | null) => { onModel(next); invalidate(); setConsentKey(""); };
  const set = (key: keyof typeof defaults, value: string) => { setSettings(old => ({ ...old, [key]: value })); invalidate(); };
  const agree = (event: ChangeEvent<HTMLInputElement>) => { setConsentKey(event.target.checked ? consentIdentity : ""); invalidate(); };

  // Laid out as the evidence, then three groups in the order a learner uses them (lab-12e item 8).
  return <div className="kb-stack">
    <section className="kb-panel">
      <h2>Build model input</h2>
      {!current && <Empty title="Run a search for this setup first" hint="Both answer methods use the exact question from a saved search." />}
      {current && search && <dl className="kb-status kb-wrap" role="group" aria-label="What this input starts from">
        <div><dt>Saved question</dt><dd>{search.question}</dd></div>
        <div><dt>Chosen passages</dt><dd>{chosen.length}</dd></div>
      </dl>}
      <p className="section__note">Passages are supplied as text. They cannot enable tools or change the sources this app reads.</p>
      <section className="kb-stack kb-input-group" aria-labelledby={groupIds.who}>
      <h3 id={groupIds.who}>1. Who answers</h3>
      <Explained id="knowledge.input.provider">
        {control => <label className="kb-single-field">Answer provider<select {...control} value={provider} disabled={locked} onChange={event => {
          setProvider(event.target.value === "ollama" ? "ollama" : "native"); setPrivateModel(false); setCapacity(null); useModel(null);
        }}><option value="native">Saved lab GPT</option><option value="ollama">Local Ollama</option></select></label>}
      </Explained>
      {provider === "native" ? <>
        <p className="section__note">Use a saved GPT step. Scratch encoders can search and have no answer generator here.</p>
        <ModelPicker purpose="answer" disabled={locked} initial={model?.kind === "native" ? model : undefined} onChange={() => {
          setPrivateModel(false); setCapacity(null); useModel(null);
        }} onPinned={point => {
          setPrivateModel(point.private ?? false); setCapacity(point.architecture.block_size);
          useModel({ kind: "native", run_id: point.run_id, step: point.step, expected_revision: point.revision });
        }} />
        {model?.kind === "native" && <p role="status">Pinned {modelTitle(model)} · Revision <code>{shortId(model.expected_revision, "revision")}</code>
          {capacity && ` · ${capacity} context tokens`}</p>}
        {model?.kind === "native" && capacity && <ContextWindowNote capacity={capacity} />}
      </> : <>
        <p className="section__note">Connect to the Ollama service configured by the operator on this lab machine. Only installed local models are listed.</p>
        <div className="kb-actions">{connection ? <Explained action="knowledge.input.refresh">
          {control => <button {...control} className="button" type="button" disabled={locked} onClick={readModels}>Refresh local Ollama models</button>}
        </Explained> : <Explained action="knowledge.input.connect">
          {control => <button {...control} className="button" type="button" disabled={locked} onClick={readModels}>Connect to local Ollama</button>}
        </Explained>}</div>
        {connect.isPending && <Loading label="Connecting to the configured Ollama service" />}
        {connect.isError && <><ErrorState error={connect.error} />
          <p className="section__note">Start Ollama on the lab machine. The operator may set <code>MODELLAB_OLLAMA_URL</code> before starting Model lab.</p></>}
        {connection && <>
          <p className="kb-wrap">Ollama {connection.version} · <code>{connection.endpoint}</code>
            {connection.listing_truncated && " · Model list truncated"}</p>
          {!connection.local_only_attested && <OllamaLocalOnly title="Answers from Ollama need one setting first"
            check="Reload this page and press Connect to local Ollama again: this box is gone and the installed models are listed to choose from." />}
          {!connection.models.length && <Empty title="No eligible installed models" hint="Install a compatible local model from the Ollama terminal, then refresh this list." />}
          {!!connection.models.length && <Explained id="knowledge.input.ollama_model">
            {control => <label className="kb-single-field">Installed Ollama model<select {...control} value={selected?.model ?? ""} disabled={locked}
              onChange={event => {
                const item = connection.models.find(entry => entry.model === event.target.value);
                useModel(item ? { kind: "ollama", model: item.model, digest: item.digest } : null);
              }}><option value="">Choose an installed model</option>
              {connection.models.map(item => <option key={item.model} value={item.model}>{item.model} · {shortId(item.digest, "digest")}</option>)}
            </select></label>}
          </Explained>}
          {selected && <p className="section__note">{selected.architecture ?? "Architecture unavailable"} · {selected.context_length == null ?
            "Model-reported context unavailable" : `Model reports ${selected.context_length} context tokens`}. The configured context below is separate.</p>}
        </>}
      </>}
      </section>
      <form className="kb-stack" onSubmit={event => {
        event.preventDefault();
        if (valid && requested && !locked) { generate.reset(); preview.mutate({ body: requested, revision }); }
      }}>
        <section className="kb-stack kb-input-group" aria-labelledby={groupIds.how}>
        <h3 id={groupIds.how}>2. How it answers</h3>
        <fieldset className="kb-fields" disabled={locked}>
          <Explained id="knowledge.input.mode">
            {control => <label>Answer experiment<select {...control} value={mode} onChange={event => {
              setMode(event.target.value === "model_only" ? "model_only" : "with_without"); invalidate();
            }}><option value="with_without">Compare model only and model with RAG</option>
              <option value="model_only">Model only</option></select></label>}
          </Explained>
          <Explained id="knowledge.input.budget">
            {control => <><label>New token budget<input {...control} type="number" min={1}
              max={bounds ? provider === "native" ? bounds.native_max_new_tokens : Number(bounds.max_new_tokens.maximum) : undefined}
              placeholder={provider === "native" ? capacity == null ? "Saved model default" : String(Math.max(1, Math.min(256, Math.floor(capacity / 4)))) : String(limits?.generation.ollama.max_new_tokens.default ?? "")}
              aria-invalid={!!problems?.output || undefined} aria-describedby={describedBy(control, problems?.output && ids.output)}
              value={settings.output} onChange={event => set("output", event.target.value)} /></label>
              <FieldProblem id={ids.output} problem={problems?.output ?? null} /></>}
          </Explained>
          {provider === "native" && <Explained id="knowledge.input.policy">
            {control => <label>Context policy<select {...control} value={policy} onChange={event => {
              setPolicy(event.target.value === "take_suffix" ? "take_suffix" : "require_fit"); setPolicyChosen(true); invalidate();
            }}><option value="require_fit">Keep input through output</option><option value="take_suffix">Keep newest tokens when full</option></select></label>}
          </Explained>}
          {provider === "native" && !policyChosen && <p className="section__note">Left at this default, the lab keeps the newest tokens instead if the input cannot fit this model, and says so after Preview.</p>}
          {provider === "ollama" && <Explained id="knowledge.input.num_ctx">
            {control => <><label>Configured context (tokens)<input {...control} type="number" min={bounds ? Number(bounds.num_ctx.minimum) : undefined}
              max={bounds?.num_ctx.maximum == null ? undefined : Number(bounds.num_ctx.maximum)}
              aria-invalid={!!problems?.context || undefined} aria-describedby={describedBy(control, problems?.context && ids.context)}
              value={settings.context} onChange={event => set("context", event.target.value)} /></label>
              <FieldProblem id={ids.context} problem={problems?.context ?? null} /></>}
          </Explained>}
        </fieldset>
        {!chosen.length && current && <p className="note">There are no selected passages. Choose Model only to preview and run an answer without passages.</p>}
        <details className="kb-details"><summary>Sampling settings</summary>
          <fieldset className="kb-fields" disabled={locked}>
            <Explained id="knowledge.input.temperature">
              {control => <><label>Temperature<input {...control} type="number" min={bounds ? Number(bounds.temperature.minimum) : undefined}
                max={bounds?.temperature.maximum == null ? undefined : Number(bounds.temperature.maximum)} step="any" value={settings.temperature}
                aria-invalid={!!problems?.temperature || undefined} aria-describedby={describedBy(control, problems?.temperature && ids.temperature)}
                onChange={event => set("temperature", event.target.value)} /></label>
                <FieldProblem id={ids.temperature} problem={problems?.temperature ?? null} /></>}
            </Explained>
            <Explained id="knowledge.input.top_k">
              {control => <><label>Sampling top-k<input {...control} type="number" min={bounds ? Number(bounds.top_k.minimum) : undefined}
                max={bounds?.top_k.maximum == null ? undefined : Number(bounds.top_k.maximum)} placeholder={samplingTopKDefault(provider)}
                aria-invalid={!!problems?.topK || undefined} aria-describedby={describedBy(control, problems?.topK && ids.topK)}
                value={settings.topK} onChange={event => set("topK", event.target.value)} /></label>
                <FieldProblem id={ids.topK} problem={problems?.topK ?? null} /></>}
            </Explained>
            <Explained id="knowledge.input.seed">
              {control => <><label>Seed<input {...control} type="number" min={bounds ? Number(bounds.seed.minimum) : undefined}
                max={bounds?.seed.maximum == null ? undefined : Number(bounds.seed.maximum)}
                aria-invalid={!!problems?.seed || undefined} aria-describedby={describedBy(control, problems?.seed && ids.seed)}
                value={settings.seed} onChange={event => set("seed", event.target.value)} /></label>
                <FieldProblem id={ids.seed} problem={problems?.seed ?? null} /></>}
            </Explained>
            {/* model/sampling.py adjust: below GREEDY_BELOW the draw is an argmax and never reads the generator;
                GET /api/limits reports that threshold as generation.gpt.greedy_below. */}
            {provider === "native" && greedyBelow != null && settings.temperature.trim() !== "" && Number(settings.temperature) < greedyBelow &&
              <p className="section__note">At temperature 0 (or anything below {greedyBelow}) the lab GPT always takes the likeliest token, so the seed changes nothing. Raise the temperature to see different seeds give different answers.</p>}
          </fieldset>
        </details>
        </section>
        <section className="kb-stack kb-input-group" aria-labelledby={groupIds.check}>
        <h3 id={groupIds.check}>3. Check and generate</h3>
        {needsConsent && (provider === "ollama" ? <Explained id="knowledge.input.consent_ollama">
          {control => <label className="kb-check"><input {...control} type="checkbox" disabled={locked} checked={consent} onChange={agree} />
            I agree to send the question and selected passages to this local Ollama service when I generate.</label>}
        </Explained> : <Explained id="knowledge.input.consent_private">
          {control => <label className="kb-check"><input {...control} type="checkbox" disabled={locked} checked={consent} onChange={agree} />
            I agree to use the private material in this experiment and save its local evidence.</label>}
        </Explained>)}
        <ol aria-label="Preview and generate" className="kb-input-steps">
          <li>
            <strong>Check what the model will read</strong>
            <p className="section__note">See the exact question and which chosen passages fit. Previewing creates no reply.</p>
            <Explained action="knowledge.input.preview">
              {control => <button {...control} className={reviewed ? "button" : "button button--primary"} disabled={!valid || locked}>Preview model input</button>}
            </Explained>
            {previewBlock && !limitsQuery.isError && <p className="section__note">{previewBlock}</p>}
            {limitsQuery.isError && <ErrorState error={limitsQuery.error} retry={() => void limitsQuery.refetch()} />}
          </li>
          <li>
            <strong>Generate and check the reply</strong>
            <p className="section__note">A generation attempt saves the question, supplied passages and output as a private copy. The model’s weights stay fixed.</p>
            {mode === "model_only" ? <Explained action="knowledge.input.generate_model_only">
              {control => <button {...control} className={reviewed ? "button button--primary" : "button"} type="button" disabled={!valid || !reviewed || locked} onClick={startGeneration}>Generate model-only answer</button>}
            </Explained> : <Explained action="knowledge.input.generate">
              {control => <button {...control} className={reviewed ? "button button--primary" : "button"} type="button" disabled={!valid || !reviewed || locked} onClick={startGeneration}>Compare answers</button>}
            </Explained>}
            {valid && !locked && <p className="section__note">{reviewed ?
              mode === "model_only" ? "Input checked. Generate the answer when ready." : "Input checked. Compare answers when ready." :
              "Preview this input first."}</p>}
          </li>
        </ol>
        </section>
      </form>
      {preview.isPending && <Loading label="Checking the exact model input" />}
      {generate.isPending && <Loading label="Starting generation" />}
      {preview.isError && <ErrorState error={preview.error} />}
      {generate.isError && <ErrorState error={generate.error} />}
      {preview.data && !reviewed && <p className="note">The setup changed. Preview this input again before generating.</p>}
      {level === "Developer" && requested && <Developer label="Input request (POST /api/knowledge/prompt-preview)" value={requested} />}
    </section>
    {reviewed && <section className="kb-panel" aria-label="Reviewed model input">
      <div className="kb-head"><h2>Reviewed model input</h2><span>{reviewed.generation.max_new_tokens} new tokens per answer</span></div>
      {reviewed.output_lowered_from != null && <p className="note">The default for this model is {reviewed.output_lowered_from} new tokens (a quarter of its context, at most 256).
        At {reviewed.output_lowered_from} this experiment would pass the lab's limit of 600 million estimated multiply-adds, so the lab lowered it to {reviewed.generation.max_new_tokens}, which fits.
        Enter a New token budget to choose your own.</p>}
      {reviewed.window_policy_changed_from === "require_fit" && <p className="note">Keep input through output could not fit: this model reads {reviewed.arms[0]?.context.capacity} tokens{passagesDidNotFit(reviewed) ?
        ". The instructions, question, labels and reply fit, but no chosen passage fits with them." :
        ", fewer than the instructions, question, labels and reply need."} The lab used Keep newest tokens when full instead, so the earliest input tokens drop out of the window,
        and the saved attempt records that policy. Choose a context policy yourself to have it used as chosen.</p>}
      <PromptEvidence key={reviewed.digest} preview={reviewed} level={level} inspected={inspected} search={search} onInspect={onInspect} />
    </section>}
  </div>;
}

/** Why a passage must fit: shown once the pinned step's context length is known (server/modellab/knowledge/native.py _arm). */
function ContextWindowNote({ capacity }: { capacity: number }) {
  return <div className="kb-stack">
    <p>This model reads {capacity} tokens at a time: its <GlossaryTerm term="context window">context window</GlossaryTerm>. The lab counts a passage as supplied only if all of it is inside that window when the model predicts the first reply token, and refuses the comparison if none is.</p>
    {capacity < 128 && <p className="section__note">With a character tokeniser one token is one character, so the passage, the question and the labels around them must fit in {capacity} characters. Prepare with “Use short passages for small models”, set Top passages to 1, keep the question to a few words and choose Keep newest tokens when full.</p>}
  </div>;
}
