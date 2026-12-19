import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useId, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { api } from "../../api/client";
import type { TokeniserType } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { LearningFlow } from "../../components/LearningFlow";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { visibleText } from "../../components/TokenStrip";
import { useAccessRequired } from "../access/session";
import { datasetIsUsable, datasetsQuery } from "../datasets/queries";
import { guideForScreen, guideHref } from "../guides/guideSlugs";
import { tokenisersQuery, typeLabel } from "../tokenisers/queries";
import { TinyEvidence } from "./TinyEvidence";
import { percentage } from "./TinyTeaching";
import { active, base, count, type Depth, type Detail, type Run, type Trace, type Receipt } from "./types";
import "./tiny.css";
import { partNumber } from "../../components/partNumbers";
import { shortId } from "../../components/recordNames";

function requestId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), x => x.toString(16).padStart(2, "0")).join("");
}

// Losing an HTTP reply keeps its request identity. A deliberate retry of the
// same action resolves the durable outcome even after the worker has advanced.
function useAction() {
  const controller = useRef<AbortController | null>(null);
  const attempt = useRef({signature: "", key: ""});
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<unknown>(null);
  useEffect(() => () => { controller.current?.abort(); }, []);
  async function run<T>(signature: string, perform: (key: string, signal: AbortSignal) => Promise<T>, accept: (value: T) => void) {
    if (controller.current) return;
    if (attempt.current.signature !== signature) attempt.current = {signature, key: requestId()};
    const ctl = new AbortController();
    controller.current = ctl;
    setError(null); setPending(true);
    try {
      const result = await perform(attempt.current.key, ctl.signal);
      if (!ctl.signal.aborted) {attempt.current.signature = ""; accept(result);}
    } catch (e) {
      if (!ctl.signal.aborted) setError(e);
    } finally {
      if (!ctl.signal.aborted) setPending(false);
      controller.current = null;
    }
  }
  return { run, error, pending };
}

// The first line of the authored recipe, including its line break.
const wordPieces = ["the", " ", "red", " ", "hen", " ", "sat", " ", "on", " ", "the", " ", "mat", ".", "\n"];
const recipeLine = wordPieces.join("");
const recipeSplits = [{ label: "Character", pieces: Array.from(recipeLine) }, { label: "Whole-word", pieces: wordPieces }];

function RecipeTokenisation() {
  const caption = useId();
  return <figure className="tiny-example" aria-labelledby={caption}>
    <figcaption id={caption}><strong>Same recipe line, different pieces</strong></figcaption>
    <p>The recipe repeats <q>{recipeLine.trimEnd()}</q> and <q>the red cat sat on the mat.</q> on separate lines. The pieces below show the first line. ␣ marks a space and ↵ marks the line break.</p>
    {recipeSplits.map(({ label, pieces }) => <div key={label}>
      <p><strong>{label}</strong> · {pieces.length} tokens</p>
      <ol className="token-strip" aria-label={`${label} pieces`}>
        {pieces.map((piece, index) => <li key={index}>
          <code className={`token token--${index % 2 ? "b" : "a"}`}>{visibleText(piece)}</code>
        </li>)}
      </ol>
    </div>)}
    <p>Whole-word keeps each known word together. Spaces, punctuation and line breaks are separate pieces. The model reads one ID per piece, so its 16 positions can cover more of this line with Whole-word. Pieces missing from the saved vocabulary, including unfamiliar spellings, use the unknown ID 0 and decode as <code>�</code>.</p>
  </figure>;
}

function NewModel({opened}: {opened: (id: string) => void}) {
  const datasets = useQuery(datasetsQuery), tokenisers = useQuery(tokenisersQuery);
  const [datasetId, setDataset] = useState("");
  const [tokeniserId, setTokeniser] = useState("");
  const [recipeTokeniser, setRecipeTokeniser] = useState<Extract<TokeniserType, "char" | "word">>("char");
  const [horizon, setHorizon] = useState("32");
  const [confirmed, setConfirmed] = useState(false);
  const action = useAction();
  const dataset = datasets.data?.find(d => d.id === datasetId);
  const match = tokenisers.data?.filter(t => t.dataset_id === datasetId && t.status === "ready") ?? [];
  const selected = match.find(t => t.id === tokeniserId);
  const body = {dataset_id: datasetId || null, tokeniser_id: tokeniserId || null, horizon: Number(horizon), confirm_private: confirmed,
    ...(datasetId ? {} : { recipe_tokeniser: recipeTokeniser })};
  return <section className="tiny-panel" aria-label="Initialise a tiny model">
    <h2 id="tiny-model-setup" tabIndex={-1}>Start before the first update</h2>
    <p>Choose the text and the number of updates you may want later. Initialise prepares the text and saves the starting weights at step 0. You choose when to start training.</p>
    <form onSubmit={e => { e.preventDefault(); void action.run(JSON.stringify(body), (key, signal) => api.post<Detail>(base, {...body, request_id: key}, {signal}), run => opened(run.id)); }}>
      <div className="tiny-fields">
        <Explained id="tiny.new.training_text">{control => <label>Training text <select {...control} value={datasetId} disabled={action.pending} onChange={e => {setDataset(e.target.value); setTokeniser(""); setConfirmed(false);}}>
          <option value="">The red hen and the red cat · authored recipe</option>
          {datasets.data?.filter(datasetIsUsable).map(d => <option key={d.id} value={d.id}>{d.name}{d.private ? " (private)" : ""}</option>)}
        </select></label>}</Explained>
        {!datasetId && <Explained id="tiny.new.recipe_tokeniser">{control => <label>Recipe tokeniser <select {...control} value={recipeTokeniser} disabled={action.pending}
          onChange={e => setRecipeTokeniser(e.target.value === "word" ? "word" : "char")}>
          <option value="char">Character</option>
          <option value="word">Whole-word</option>
        </select></label>}</Explained>}
        {datasetId && <Explained id="tiny.new.matching_tokeniser">{control => <label>Matching tokeniser <select {...control} value={tokeniserId} disabled={action.pending} onChange={e => setTokeniser(e.target.value)}>
          <option value="">Choose a ready tokeniser</option>
          {match.map(t => <option value={t.id} key={t.id}>{typeLabel(t.type)} · {t.vocab_size} entries · {shortId(t.id)}</option>)}
        </select></label>}</Explained>}
        <Explained id="tiny.new.horizon">{control => <label>Planned updates <input {...control} type="number" value={horizon} min={1} max={128} step={1} required onChange={e => setHorizon(e.target.value)} disabled={action.pending}/></label>}</Explained>
      </div>
      <ShortSchedule horizon={Number(horizon)} />
      {dataset?.private && <Explained id="tiny.new.private">{control => <label><input {...control} type="checkbox" checked={confirmed} onChange={e => setConfirmed(e.target.checked)}/> Use this private dataset</label>}</Explained>}
      {datasetId && !match.length && <p>No ready matching tokeniser. <Link to="/tokenisers">Open Tokenisers</Link></p>}
      {selected && selected.vocab_size > 128 && <p>This vocabulary exceeds the 128-entry lesson limit. <Link to="/train">Use ordinary Train</Link>.</p>}
      {/* tiny/service.py initialise creates the recipe's dataset and tokeniser afresh each time (lab-wwg). */}
      {!datasetId && <p className="section__note">Each Initialise with the built-in recipe makes a new copy of its dataset and tokeniser, even when an earlier
        copy is saved. Extra copies can be deleted in <Link to="/tokenisers">Tokenisers</Link> and then <Link to="/datasets">Datasets</Link>, once no run
        uses them (a dataset is kept while a tokeniser fitted on it exists; a run made here is deleted from its page in Runs).</p>}
      <Explained action="tiny.new.initialise">{control => <button {...control} className="button button--primary" disabled={action.pending || !!(datasetId && (!selected || selected.vocab_size > 128)) || (dataset?.private && !confirmed)}>Initialise</button>}</Explained>
    </form>
    {action.pending && <Loading label="Initialising the tiny run"/>}
    {action.error != null && <ErrorState error={action.error}/>}
    {(datasets.error || tokenisers.error) && <ErrorState error={datasets.error || tokenisers.error}/>}
    {!datasetId && <RecipeTokenisation />}
    <p>One layer, one attention head, eight numbers per token and sixteen input positions. The input table also scores the outputs. Training uses one window at a time,
      {" "}<GlossaryTerm term="float32">float32</GlossaryTerm> numbers (four bytes each) on the CPU and no <GlossaryTerm term="dropout">dropout</GlossaryTerm> (no values are zeroed at random).
      {" "}The planned number of updates sets the learning-rate schedule.</p>
  </section>;
}

function SavedRun({id, depth, exit, focusStartingWeights, desired, setDesired}: {
  id: string; depth: Depth; exit: () => void; focusStartingWeights: boolean;
  /** The saved step chosen in the address (?step=), or null for the latest. */
  desired: number | null; setDesired: (step: number | null) => void;
}) {
  const client = useQueryClient(), action = useAction();
  const url = `${base}/${id}`;
  const q = useQuery({queryKey: ["tiny-run", id], queryFn: ({signal}) => api.get<Detail>(url, {signal}),
    refetchInterval: query => active(query.state.data?.status) ? 350 : 5000, retry: false});
  const [confirmed, setConfirmed] = useState(false);
  const [steps, setSteps] = useState("1");
  const [countNotice, setCountNotice] = useState("");
  const [selectedPosition, setSelectedPosition] = useState(0);
  const [view, setView] = useState<{step: number; private: boolean; checkpoint: boolean; revision: string; sourceRevision?: string | null; expires:number} | null>(null);
  const [predictionStep, setPredictionStep] = useState<number | null>(null);
  const [prediction, setPrediction] = useState<{step: number; trace_step: number; revision: string; probabilities: number[][]} | null>(null);
  const lessonPanel = useRef<HTMLElement>(null);
  const runHeading = useRef<HTMLHeadingElement>(null);
  const focusStarting = useRef(focusStartingWeights);
  const focusLesson = useRef(false);
  const pendingCapture = useRef<{request: string; step: number; sourceRevision: string; private: boolean} | null>(null);
  const run = q.data;
  useEffect(() => {
    if (focusStarting.current && run?.receipts.some(receipt => receipt.step === 0) && runHeading.current) {
      focusStarting.current = false;
      runHeading.current.focus();
      runHeading.current.scrollIntoView?.({block:"start"});
    }
  }, [run]);
  const busy = active(run?.status);
  const remaining = run ? Math.max(0, run.horizon - Math.max(run.step, 0)) : undefined;
  const previousRemaining = useRef<number | undefined>(undefined);
  useEffect(() => {
    if (remaining === previousRemaining.current) return;
    previousRemaining.current = remaining;
    if (remaining === undefined || remaining === 0) return;
    if (Number(steps) > remaining) {
      setCountNotice(`Only ${remaining} updates now remain, so the earlier count of ${steps} has been reduced to ${remaining}.`);
      setSteps(String(remaining));
    }
  }, [remaining, steps]);
  const privacy = !!run?.private;
  const canRead = !!run && !q.error && (!privacy || confirmed);
  const openReceipt = useCallback((saved: Receipt) => {
    if (!canRead) return;
    pendingCapture.current = null;
    focusLesson.current = true;
    setDesired(saved.step);
    setView({step:saved.step, private:privacy, revision:saved.revision, sourceRevision:saved.source_revision,
      expires:Date.now()+15*60_000, checkpoint:saved.status !== "captured"});
    setPrediction(null);
  }, [canRead, privacy, setDesired]);
  const receipt = view && run?.receipts.find(item => item.step === view.step);
  const changed = !!view && !!run && (!receipt || receipt.revision !== view.revision || receipt.source_revision !== view.sourceRevision);
  const hasView = !!view && canRead && view.private === privacy && !changed && view.expires > Date.now();
  const trace = useQuery({queryKey: ["tiny-evidence", id, view?.step, view?.revision, view?.checkpoint, privacy, confirmed], enabled: hasView,
    gcTime: 0, staleTime: Infinity, retry: false, refetchOnWindowFocus: false,
    queryFn: async ({signal}) => { const result = await api.post<Trace>(`${url}/steps/${view!.step}${view!.checkpoint ? "/weights" : ""}`,
      {...(view!.checkpoint ? {revision: view!.revision} : {}), confirm_private: confirmed}, {signal});
      if (result.run_id !== id || result.step !== view!.step || result.revision !== view!.revision ||
          (!view!.checkpoint && (result.source_revision ?? null) !== (view!.sourceRevision ?? null))) {
        throw new Error("This saved evidence does not match the opened receipt. Reopen the current saved step.");
      }
      return result;
    }});
  useEffect(() => {
    if (!view) return;
    if (changed) {setView(null);setPrediction(null);return;}
    const timer = window.setTimeout(() => {setView(null); setConfirmed(false); setPrediction(null);}, Math.max(0,view.expires-Date.now()));
    return () => clearTimeout(timer);
  }, [view, changed]);
  useEffect(() => {
    setConfirmed(false); setView(null); setPrediction(null);
  }, [privacy]);
  useEffect(() => {
    const capture = pendingCapture.current;
    if (!capture) return;
    if (!canRead || capture.private !== privacy || action.error) {
      pendingCapture.current = null;
      return;
    }
    if (!run || busy || action.pending) return;
    const saved = run.receipts.find(item => item.step === capture.step && item.request === capture.request &&
      item.status === "captured" && item.source_revision === capture.sourceRevision);
    if (saved && run.step === capture.step) openReceipt(saved);
    else if (run.step >= capture.step || run.operations.some(op => op.request === capture.request && op.status !== "pending")) {
      pendingCapture.current = null;
    }
  }, [run, busy, canRead, privacy, action.pending, action.error, openReceipt]);
  useEffect(() => {
    if (hasView && trace.data && focusLesson.current && lessonPanel.current) {
      focusLesson.current = false;
      lessonPanel.current.focus();
      lessonPanel.current.scrollIntoView?.({block:"start"});
    }
  }, [hasView, trace.data]);
  if (q.isPending) return <Loading label="Opening the tiny run"/>;
  if (q.error || !run) return <ErrorState error={q.error} retry={() => void q.refetch()}/>;
  const invalidCount = !Number.isInteger(Number(steps)) || Number(steps) < 1 || Number(steps) > (remaining ?? 0);
  const uncertain = run.operations.find(op => op.status === "uncertain");
  const latest = run.receipts.at(-1);
  const selected = run.receipts.find(r => r.step === desired) ?? latest;
  const inspectSelected = () => { if (selected) openReceipt(selected); };
  const selectedModel = run.receipts.find(r => r.step === predictionStep) ?? latest;
  const refresh = (next?: Detail) => {
    if (next) client.setQueryData(["tiny-run", id], next);
    void q.refetch(); void client.invalidateQueries({queryKey: ["tiny-runs"]});
  };
  const advance = (capture: boolean) => {
    if (!run.revision) return;
    const body = {count: capture ? 1 : Number(steps), capture, revision: run.revision, confirm_private: confirmed};
    void action.run(JSON.stringify(body), (key, signal) => {
      pendingCapture.current = capture ? {request: key, step: run.step + 1, sourceRevision: body.revision, private: privacy} : null;
      return api.post<Detail>(`${url}/advance`, {...body, request_id: key}, {signal});
    }, next => {
      if (!capture || pendingCapture.current) {
        setDesired(null); setView(null); setPrediction(null);
      }
      refresh(next);
    });
  };
  const evidence = hasView ? trace.data : undefined;
  return <section className="tiny-panel" aria-label="Saved tiny model">
    <div className="tiny-heading"><h2 ref={runHeading} tabIndex={-1}>{run.dataset}</h2><button className="button" data-no-explain="navigation" onClick={exit}>Choose another run</button></div>
    {run.tokeniser_type && <p>Tokeniser · {typeLabel(run.tokeniser_type)}</p>}
    <p className="tiny-status" role="status">{busy ? run.status : run.step === run.horizon ? "Experiment complete" : run.status === "stopped" ? "Stopped at a saved boundary" : run.status} ·
      {" "}{Math.max(0,run.step)} of {run.horizon} planned updates · {count(run.disk_bytes)} bytes on disk</p>
    {run.error && <p role="alert">{run.error.message} {run.error.hint}</p>}
    {uncertain && <p role="alert">{uncertain.reason} Further updates are blocked until the saved files can be verified.
      {" "}You can still inspect earlier saved steps.</p>}
    {run.private && <Explained id="tiny.saved.private">{control => <label><input {...control} type="checkbox" checked={confirmed} onChange={e => {
      pendingCapture.current = null; setConfirmed(e.target.checked); setView(null); setPrediction(null);
    }}/> Show private model evidence</label>}</Explained>}
    {!hasView && selected && <section className="tiny-example" aria-label="Where to start learning">
      <h3>{selected.step === 0 ? "Before learning: the numbers already exist" : selected.status === "captured" ? `Open the lesson saved at update ${selected.step}` : "This step saved weights, without a lesson recording"}</h3>
      <p>{selected.step === 0
        ? "Initialising creates the model’s numerical tables. Most weights start randomly; biases and normalisation scales have fixed starting values. Your training text is still a separate dataset: no learning update has used it to adjust these numbers yet."
        : selected.status === "captured" ? "The recording keeps the actual text pieces, guesses, error and weight changes from this update. Open it to follow what happened. Reading it does not apply the update again."
        : "You can inspect the saved numerical tables. This step has no available recording of the temporary calculations; choose a captured step to follow those calculations."}</p>
      {selected.step === 0 ? <Explained action="tiny.saved.open">{control => <button {...control} type="button" className="button button--primary" disabled={!canRead} onClick={()=>openReceipt(selected)}>
        Begin with starting weights</button>}</Explained>
      : selected.status === "captured" ? <Explained action="tiny.saved.open_lesson">{control => <button {...control} type="button" className="button button--primary" disabled={!canRead} onClick={()=>openReceipt(selected)}>
        Open captured lesson</button>}</Explained>
      : <Explained action="tiny.saved.open_numbers">{control => <button {...control} type="button" className="button button--primary" disabled={!canRead} onClick={()=>openReceipt(selected)}>
        Open these saved numbers</button>}</Explained>}
    </section>}
    <div className="tiny-actions">
      <Explained action="tiny.saved.capture">{control => <button {...control} className="button button--primary" disabled={!canRead || busy || !!uncertain || !remaining || !run.revision || action.pending}
        onClick={() => advance(true)}>Run one update and capture</button>}</Explained>
      <Explained id="tiny.saved.steps">{control => <label>Steps to continue <input {...control} type="number" value={steps} disabled={!remaining} min={1} max={remaining} onChange={e => {setSteps(e.target.value); setCountNotice("");}}/></label>}</Explained>
      <Explained action="tiny.saved.continue">{control => <button {...control} className="button" disabled={!canRead || busy || !!uncertain || !run.revision || invalidCount || action.pending}
        onClick={() => advance(false)}>Continue</button>}</Explained>
      {busy && <Explained action="tiny.saved.stop">{control => <button {...control} className="button" disabled={action.pending} onClick={() => {
        pendingCapture.current = null;
        void action.run("stop", (_, signal) => api.post(`/api/runs/${id}/stop`, {}, {signal}), () => refresh());
      }}>Stop</button>}</Explained>}
    </div>
    <p><strong>{remaining} updates remain.</strong> An update means: read a window of training text, predict its next pieces, measure the error, then adjust the model’s weights once. The fixed total is the experiment you chose, not a claim that the model has finished learning.</p>
    <progress value={Math.max(0, run.step)} max={run.horizon} aria-label="Completed training updates" />
    {countNotice && <p role="status">{countNotice}</p>}
    {!!remaining && invalidCount && <p role="status">Enter a whole number from 1 to {remaining} to continue. This run cannot go beyond its planned {run.horizon} updates.</p>}
    <p>One captured update records the actual calculations, saves the resulting weights and opens the lesson. Continue saves each step’s weights and optimiser without recording those temporary calculations.
      {" "}{!remaining && <>This run reached its fixed horizon. <Link to="/train">Start a larger experiment in Train.</Link></>}</p>
    <p><strong>Inspect without training:</strong> choose a saved step, then replay it below. Replay reads the calculations that were recorded; it does not repeat the weight update.</p>
    <div className="tiny-actions"><Explained id="tiny.saved.step">{control => <label>Saved step <select {...control} value={selected?.step ?? ""} onChange={e => {
      pendingCapture.current = null; setDesired(Number(e.target.value)); setView(null); setPrediction(null);
    }}>
      {run.receipts.map(r => <option value={r.step} key={r.step}>Step {r.step} · {r.status.replaceAll("_", " ")}</option>)}</select></label>}</Explained>
      {selected?.status !== "captured" ? <Explained action="tiny.saved.inspect_weights">{control => <button {...control} className="button" disabled={!canRead || !selected} onClick={inspectSelected}>Inspect saved weights</button>}</Explained>
      : selected.step ? <Explained action="tiny.saved.inspect">{control => <button {...control} className="button" disabled={!canRead} onClick={inspectSelected}>Replay saved update</button>}</Explained>
      : <Explained action="tiny.saved.inspect_start">{control => <button {...control} className="button" disabled={!canRead} onClick={inspectSelected}>Inspect starting weights</button>}</Explained>}
      {hasView && <button className="button" data-no-explain="view" onClick={() => {pendingCapture.current = null; setView(null); setPrediction(null);}}>Clear evidence</button>}
    </div>
    {selected && <p>Full checkpoint · {count(selected.checkpoint_bytes)} bytes. {selected.status === "missing_trace" ?
      "The weights were saved, but the update’s trace is missing. Repeating the request does not repeat the update." :
      selected.status === "checkpoint_only" ? "The checkpoint contains the model and optimiser. No training trace was requested." : "Inspection and replay only read saved values."}
      {" "}<Link to={`/runs/${id}`}>Open ordinary run</Link></p>}
    {action.pending && <Loading label="Waiting for the worker"/>}{action.error != null && <ErrorState error={action.error}/>}
    {hasView && trace.isPending && <Loading label="Reading recorded values"/>}{hasView && trace.error && <ErrorState error={trace.error}/>}
    {evidence && <section className="tiny-opened-lesson" ref={lessonPanel} tabIndex={-1} aria-label="Opened saved lesson">
      <TinyEvidence key={evidence.revision} trace={evidence} depth={depth} onPositionChange={setSelectedPosition}/>
    </section>}
    {evidence?.inputs && selectedModel && <section><h3>Repeat the prediction</h3>
      <p>Inference means using a model to make predictions. Here it reads the saved input IDs with the checkpoint you choose. Its weights stay unchanged. Select a text position above to inspect that prediction.</p>
      <Explained id="tiny.saved.prediction_step">{control => <label>Prediction checkpoint <select {...control} value={selectedModel.step} onChange={e => {setPredictionStep(Number(e.target.value)); setPrediction(null);}}>
        {run.receipts.map(r => <option key={r.step} value={r.step}>Step {r.step}</option>)}</select></label>}</Explained>
      <Explained action="tiny.saved.predict">{control => <button {...control} className="button" disabled={action.pending} onClick={() => void action.run("predict", (_, signal) =>
        api.post<{step: number; trace_step: number; revision: string; probabilities: number[][]}>(`${url}/prediction`, {trace_step: evidence.step, step: selectedModel.step,
          revision: selectedModel.revision, confirm_private: confirmed}, {signal}), setPrediction)}>Repeat prediction</button>}</Explained>
      {prediction && prediction.revision === selectedModel.revision && prediction.trace_step === evidence.step && <p>{(() => {
        const chance = prediction.probabilities[selectedPosition]?.[evidence.targets![selectedPosition]!];
        return `At position ${partNumber(selectedPosition)}, step ${prediction.step} gives the true next token ${JSON.stringify(evidence.vocabulary![evidence.targets![selectedPosition]!])} ${chance === undefined ? "no recorded" : `a ${percentage(chance)}`} chance.`;
      })()}</p>}
    </section>}
    {depth === "Developer" && selected && <details open><summary>Read a saved result in Terminal</summary>
      <p>In a terminal on the computer running the lab, set LAB to its local address. This request reads the published trace as JSON. Training code is in <code>server/modellab/tiny/runner.py</code> and <code>server/modellab/training/loop.py</code>.</p>
      <pre>{`LAB=${window.location.origin}\ncurl -sS -X POST "$LAB${url}/steps/${selected.step}${selected.status === "captured" ? "" : "/weights"}" -H 'Content-Type: application/json' -d '${JSON.stringify({confirm_private: confirmed, ...(selected.status === "captured" ? {} : {revision:selected.revision})})}' \n`}</pre>
      <p>Result revision <code>{selected.revision}</code>. The run folder holds <code>checkpoints/step_{selected.step}.pt</code>, operation journals and any recorded trace in <code>tiny/</code>.</p>
    </details>}
  </section>;
}

/**
 * Said under Planned updates for a run of 4 or fewer: the server sets warm-up to min(4, N)
 * (server/modellab/tiny/service.py initialise), and update n of the warm-up uses
 * 0.003 × n ÷ warm-up (server/modellab/training/schedule.py lr_at), so the rate reaches
 * 0.003 only at the last update and the cosine decay never starts.
 */
/** "Own text · character tokeniser · saved to update 3 of 24 · 123456": the shared record-name style. */
function lessonRunName(run: Run): string {
  return [
    run.dataset,
    run.tokeniser_type ? `${typeLabel(run.tokeniser_type).toLowerCase()} tokeniser` : null,
    run.step < 0 ? `nothing saved yet of ${run.horizon} updates` : `saved to update ${run.step} of ${run.horizon}`,
    shortId(run.id),
  ].filter(Boolean).join(" · ");
}

function ShortSchedule({ horizon }: { horizon: number }) {
  if (!Number.isInteger(horizon) || horizon < 1 || horizon > 4) return null;
  const rates = Array.from({ length: horizon }, (_, index) => String(Number((0.003 * (index + 1) / horizon).toPrecision(3))));
  return <p>{horizon === 1
    ? "With 1 update the warm-up covers it: the learning rate is 0.003 at that update and never decays."
    : `With ${horizon} updates the warm-up covers every one: the learning rate is ${rates.slice(0, -1).join(", ")}, then 0.003 at the last update, and never decays.`}
    {" "}Choose 5 or more to see it fall.</p>;
}

export default function TinyLaboratory() {
  // The opened run lives in the address (?run=<id>), so a reload or a shared link
  // returns to the same saved model instead of the empty form.
  const [params, setParams] = useSearchParams();
  const id = params.get("run") ?? "";
  const setId = (value: string) => setParams(previous => {
    const next = new URLSearchParams(previous);
    if (value) next.set("run", value); else next.delete("run");
    next.delete("step");
    next.delete("position");
    next.delete("mode");
    return next;
  }, {replace: true});
  // The chosen saved step joins the run in the address, so a reload keeps the learner's place.
  const stepText = params.get("step");
  const desiredStep = stepText !== null && /^\d+$/.test(stepText) ? Number(stepText) : null;
  const setStep = useCallback((value: number | null) => setParams(previous => {
    const next = new URLSearchParams(previous);
    if (value === null) next.delete("step"); else next.set("step", String(value));
    // Another saved step is another example, so its reading starts again at Learn and position 0.
    if (next.get("step") !== previous.get("step")) { next.delete("position"); next.delete("mode"); }
    return next;
  }, {replace: true}), [setParams]);
  const [depth, setDepth] = useState<Depth>("Beginner");
  const [focusStartingWeights, setFocusStartingWeights] = useState(false);
  const required = useAccessRequired();
  const list = useQuery({queryKey: ["tiny-runs"], queryFn: ({signal}) => api.get<{runs: Run[]; total_bytes: number}>(base, {signal}), retry:false});
  const open = (value: string, justCreated = false) => {
    setId(value); setFocusStartingWeights(justCreated); void list.refetch();
  };
  return <div className="tiny-lab">
    <header><h1>Tiny laboratory</h1>
      <p>Make a model small enough to see every <Link to={guideHref("docs/glossary.md", "parameter-weight")}>weight</Link> (a learned number it calculates with). Save its starting state, train on one real example, then trace how that example changed its next prediction.</p>
      {!id && !required && !!list.data?.runs.length && <nav className="tiny-continue" aria-label="Continue a saved tiny model">
        <h2>Continue a saved model</h2>
        <p>Open one to carry on from its last saved update, or set up a new one below. Lesson run lists every saved model.</p>
        <ul>{list.data.runs.slice(0, 3).map(r => <li key={r.id}><Link to={`?run=${r.id}`}>{r.dataset} · {Math.max(r.step, 0)} of {r.horizon} planned updates</Link></li>)}</ul>
      </nav>}
      {!id && !required && <div className="tiny-entry">
        <a href="#tiny-model-setup" className={list.data?.runs.length ? "button" : "button button--primary"}>Set up starting weights</a>
        <p>Choose text for your model. You can see its starting numbers before training.</p>
      </div>}
      <Link to={guideForScreen.train}>Training guide</Link></header>
    {!id && <LearningFlow label="How text teaches this model" steps={[
      {label:"Writing supplies answers",detail:"The next piece in the saved text is the expected answer.",why:"The writing provides its own labels. The tokeniser supplies the pieces.",visual:"text"},
      {label:"The model makes guesses",detail:"Its current weights turn numbered pieces into next-piece chances.",why:"A newly initialised model can calculate, but has not learned from this text.",visual:"scores"},
      {label:"Training adjusts weights",detail:"Compare guesses with the real next pieces and make one numerical update.",why:"Repeating this process can improve predictions. It does not copy the text file into the model.",visual:"adjust"},
    ]}/>}
    <div className="tiny-fields"><Explained id="tiny.lab.depth">{control => <label>Explanation depth <select {...control} value={depth} onChange={e => setDepth(e.target.value as Depth)}>
      <option>Beginner</option><option>Technical</option><option>Developer</option></select></label>}</Explained>
      <Explained id="tiny.lab.run">{control => <label>Lesson run <select {...control} value={id} onChange={e => open(e.target.value)}><option value="">New tiny model</option>
        {id && !list.data?.runs.some(r => r.id === id) && <option value={id}>Run {shortId(id)}</option>}
        {list.data?.runs.map(r => <option key={r.id} value={r.id}>{lessonRunName(r)}</option>)}</select></label>}</Explained></div>
    {list.isPending && <Loading label="Loading saved tiny models"/>}
    {list.error && <ErrorState error={list.error} retry={() => void list.refetch()}/>}
    {list.data && !list.data.runs.length && !id && <Empty title="No saved tiny models yet" hint="Initialise the recipe below to save your first starting state."/>}
    {!required && (id ? <SavedRun key={id} id={id} depth={depth} exit={() => open("")} focusStartingWeights={focusStartingWeights}
      desired={desiredStep} setDesired={setStep}/> :
      <NewModel opened={value => open(value, true)}/>)}
    <footer>Each tiny run has a 64 MiB storage limit, including temporary publication. Saved models remain available when you reopen the lab.
      {list.data && <> All tiny runs use {count(list.data.total_bytes)} bytes.</>} <Link to="/storage">Open Storage</Link></footer>
  </div>;
}
