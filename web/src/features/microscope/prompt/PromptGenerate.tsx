import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { ApiError } from "../../../api/client";
import { Explained } from "../../../components/ControlHelp";
import { ErrorState, Loading } from "../../../components/StateViews";
import { TokenStrip, visibleText } from "../../../components/TokenStrip";
import type { MicroscopeSelection } from "../selection";
import { ExactRows } from "./PromptReadout";
import { generatePrompt, isStalePromptSource, type GeneratePrompt, type GenerationSettings, type PromptGeneration, type PromptObservation } from "./promptApi";
import { pieceKind, piecesForStrip } from "./promptPieces";

type Mode = GenerationSettings["mode"];
const exact = (value: number) => Object.is(value, -0) ? "-0" : String(value);
const percent = (value: number) => `${Number((value * 100).toPrecision(5))}%`;

function Decisions({ result }: { result: PromptGeneration }) {
  const [index, setIndex] = useState(result.steps.length - 1);
  const [showNumbers, setShowNumbers] = useState(false);
  const step = result.steps[index]!;
  const pieces = result.steps.map(entry => entry.token);
  const settings = result.settings;
  return <div className="prompt-evidence">
    <h4>Pieces actually generated</h4>
    <p>{settings.mode === "greedy" ? "Highest score" :
      `Seed ${settings.seed} · temperature ${settings.temperature} · top-k ${settings.top_k ?? "all IDs"}`} · {settings.steps}
      {settings.steps === 1 ? " requested piece" : " requested pieces"}.</p>
    <TokenStrip tokens={pieces} {...piecesForStrip(pieces, true)} label="Generated pieces" selected={index} onSelect={setIndex} explain="microscope.generate.piece" />
    <p>Choice {index + 1} read {step.ids.length} tokens from positions {step.first}–{step.total - 1}.
      It selected <code>{visibleText(step.token.text)}</code> · ID {step.token.id}
      {pieceKind(step.token) && ` · ${pieceKind(step.token).toLowerCase()}`}.</p>
    <p>Base probability {percent(step.selected_base_probability)}. Probability used for selection {percent(step.selected_probability)}.</p>
    {step.draw
      ? <p>The seeded draw was <code>{exact(step.draw.point)}</code>. The chosen ID's interval ran from
        {" "}<code>{exact(step.draw.lower)}</code> to <code>{exact(step.draw.upper)}</code>.</p>
      : <p>Greedy generation chose the ID with the highest score, using the lowest ID for an exact tie.</p>}
    <details>
      <summary>Read the retained pre-choice IDs</summary>
      <p><code>{step.ids.join(", ")}</code></p>
    </details>
    <details onToggle={event => setShowNumbers(event.currentTarget.open)}>
      <summary>Read the base and adjusted probabilities</summary>
      {showNumbers && <ExactRows key={index} label="Exact generation distributions" columns={["ID", "Score", "Base", "Adjusted"]}
        rows={step.logits.map((logit, id) => [String(id), exact(logit), exact(step.probabilities[id]!), exact(step.adjusted[id]!)])} />}
    </details>
  </div>;
}

export function PromptGenerate({ source, observation, generate = generatePrompt, onSourceFailure }: {
  source: MicroscopeSelection; observation: PromptObservation; generate?: GeneratePrompt;
  onSourceFailure: (failure: unknown) => void;
}) {
  const [mode, setMode] = useState<Mode>("greedy");
  const [steps, setSteps] = useState(1);
  const [seed, setSeed] = useState("0");
  const [temperature, setTemperature] = useState(1);
  const [topK, setTopK] = useState("");
  const [result, setResult] = useState<PromptGeneration>();
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<unknown>();
  const [generation, setGeneration] = useState(0);
  const active = useRef<AbortController | null>(null);
  const title = useId();
  const build = observation.primary.source.architecture;
  useEffect(() => () => active.current?.abort(), []);

  function stop() {
    active.current?.abort();
    active.current = null;
    setRunning(false);
  }

  async function run(event: FormEvent) {
    event.preventDefault();
    if (active.current) return;
    const controller = new AbortController();
    active.current = controller;
    setError(undefined);
    setRunning(true);
    const settings: GenerationSettings = mode === "greedy" ? { mode, steps }
      : { mode, steps, seed, temperature, top_k: topK === "" ? null : Number(topK) };
    const accumulated = result?.accumulated_ids ?? observation.input.ids;
    const total = (result?.input.first ?? observation.input.first) + accumulated.length;
    const retained = accumulated.slice(-build.block_size);
    try {
      const next = await generate(source, { settings, window_policy: "require_fit", input: {
        kind: "ids", ids: retained, tokeniser_sha256: observation.primary.source.tokeniser.sha256,
        supplied_window: { first: total - retained.length, total },
      } }, controller.signal);
      if (!controller.signal.aborted) {
        // Keep the experiment bounded to its original submitted suffix plus
        // this tab's recent generated decisions.
        setResult(next);
        setGeneration(count => count + 1);
      }
    } catch (failure) {
      if (!controller.signal.aborted) {
        if (isStalePromptSource(failure) || (failure instanceof ApiError && failure.code === "private_training_data")) {
          onSourceFailure(failure);
        } else setError(failure);
      }
    } finally {
      if (active.current === controller) {
        active.current = null;
        setRunning(false);
      }
    }
  }

  return <section className="prompt-evidence" aria-labelledby={title}>
    <h3 id={title}>Write from this input</h3>
    <p>Generation reads the last position of the retained input. Each chosen piece becomes part of the next input.
      A seeded draw starts a new random sequence each time you ask.</p>
    <details>
      <summary>How a seeded draw changes the chances</summary>
      <p>Lower temperature concentrates the chances on higher scores. Higher temperature spreads them more evenly.
        Top-k keeps the k highest scores before the remaining chances are made to add to one. Leave top-k blank to use every ID.</p>
    </details>
    <form className="prompt-form" onSubmit={event => void run(event)}>
      <div className="prompt-fields">
        <Explained id="microscope.generate.mode">
          {control => <label className="field"><span className="field__label">Choose how to generate</span>
            <select {...control} className="field__input" value={mode} onChange={event => setMode(event.target.value as Mode)} disabled={running}>
              <option value="greedy">Highest score</option>
              <option value="sample">Seeded draw</option>
            </select>
          </label>}
        </Explained>
        <Explained id="microscope.generate.steps">
          {control => <label className="field"><span className="field__label">Pieces to generate</span>
            <input {...control} className="field__input" type="number" min={1} max={8} value={steps} required disabled={running}
              onChange={event => setSteps(event.target.valueAsNumber)} />
          </label>}
        </Explained>
        {mode === "sample" && <>
          <Explained id="microscope.generate.seed">
            {control => <label className="field"><span className="field__label">Seed</span>
              <input {...control} className="field__input" inputMode="numeric" pattern="[0-9]{1,19}" maxLength={19} required value={seed}
                disabled={running} onChange={event => setSeed(event.target.value)} />
            </label>}
          </Explained>
          <Explained id="microscope.generate.temperature">
            {control => <label className="field"><span className="field__label">Temperature</span>
              <input {...control} className="field__input" type="number" min={0.0001} max={100} step="any" required value={temperature}
                disabled={running} onChange={event => setTemperature(event.target.valueAsNumber)} />
            </label>}
          </Explained>
          <Explained id="microscope.generate.top_k">
            {control => <label className="field"><span className="field__label">Top-k</span>
              <input {...control} className="field__input" type="number" min={1} max={build.vocab_size} value={topK}
                placeholder="All IDs" disabled={running} onChange={event => setTopK(event.target.value)} />
            </label>}
          </Explained>
        </>}
      </div>
      <div className="prompt-actions">
        <Explained action="microscope.generate.run">
          {control => <button {...control} type="submit" className="button" disabled={running}>{result ? "Continue from these pieces" : "Generate pieces"}</button>}
        </Explained>
        {running && <Explained action="microscope.generate.stop">
          {control => <button {...control} type="button" className="button" onClick={stop}>Stop generation</button>}
        </Explained>}
      </div>
    </form>
    {running && <Loading label="Generating from the exact saved model" />}
    {error !== undefined && <ErrorState error={error} />}
    {result && <Decisions key={generation} result={result} />}
  </section>;
}
