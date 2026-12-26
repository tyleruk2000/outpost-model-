import { useEffect, useId, useRef, useState } from "react";
import { Link } from "react-router";
import { guideHref } from "../../content/guideSlugs";
import { useLimits } from "../../api/limits";
import { EXACT_IN_A_BROWSER, FieldProblem, describedBy } from "../../components/GenerationSettings";
import { checkNumber, formatLimit } from "../../components/limits";
import { fitsTextLimit, TextLimitNote } from "../../components/TextLimitNote";
import { WithLimits } from "../../components/WithLimits";
import { api, streamPost } from "../../api/client";
import { VisualReading } from "../../components/VisualReading";
import { BarList } from "../../components/BarList";
import { Explained } from "../../components/ControlHelp";
import { ExplainPanel } from "../../components/ExplainPanel";
import { LearningFlow } from "../../components/LearningFlow";
import { usePrivateModelConsent } from "../../components/PrivateModelConsent";
import { ErrorState } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { TokenStrip, visibleText } from "../../components/TokenStrip";
import { modelPath, percentage, type ContinuationEvent, type Draw, type Inspection, type Limits, type Model } from "./api";
import { formatCount } from "../../components/format";

/** A check's problem, or null when the value is one the server takes. */
const checked = (result: ReturnType<typeof checkNumber>) => result.ok ? null : result.problem;

/** How many times, in words for one: "once", "2 times". */
const times = (count: number) => count === 1 ? "once" : `${count} times`;

function CountResult({ result, model }: { result: Inspection; model: Model }) {
  const [picked, setPicked] = useState<number>();
  const chosen = picked === undefined ? undefined : result.candidates[picked];
  const candidate = chosen ?? {
    id: result.candidate_id, text: result.candidate_text, count: result.candidate_count, probability: result.probability,
  };
  const selected = result.candidates.findIndex(item => item.id === candidate.id);
  const numerator = chosen ? chosen.count + result.alpha : result.numerator;
  const history = result.history_ids.join(", ");
  const token = visibleText(candidate.text);

  // Keep the token strip responsive for a long exact-ID transcript.
  const visible = result.tokens.slice(-64);
  const retained = visible.length - result.history_ids.length;
  return <div className="ngram-result">
    <h3>What the model looked up</h3>
    {visible.length < result.tokens.length && <p>Showing the last {visible.length} of {result.tokens.length} submitted tokens. The highlighted ending is the complete history used for this lookup.</p>}
    <TokenStrip tokens={visible} label="Submitted tokens" shades={visible.map((_, i) =>
      i >= retained ? { step: 6, note: "Used as history" } : { step: null, note: "Outside the history" })} />
    <p>History used, in order: <strong>{history}</strong>. Each box above shows a token and its ID. ␣ marks a space and ↵ a new line.</p>
    {model.order === 3 && result.history_ids.length === 2 && result.row_total === 0 && <p>
      The history {history} never occurred in the training text, so its row is empty and every one of the {result.vocab_size} tokens
      gets (0 + {result.alpha}) ÷ (0 + {result.alpha} × {result.vocab_size}) = 1/{result.vocab_size} ≈ {percentage(1 / result.vocab_size)}.
      {" "}It does not fall back to the row for the last token alone, {result.history_ids[1]}, even if that row has counts.
      {" "}Using a shorter history like that is called <Link to={guideHref("docs/glossary.md", "backoff")}>backoff</Link>; this lab does not do it.
    </p>}
    <h3>Most likely next tokens</h3>
    <p>Choose a bar to see how its count becomes a chance. Every bar uses the same history and row total.</p>
    <BarList label="Fitted next-token probabilities" max={1} format={percentage} selected={selected} onSelect={setPicked} noExplain="selection" items={result.candidates.map((item, index) => ({
      key: String(item.id),
      label: <>
        {visibleText(item.text)} · ID {item.id} · count {item.count}
        {picked === index && <span className="ngram-bar-calculation">
          ({item.count} + {result.alpha}) ÷ {result.denominator} ≈ {percentage(item.probability)}
        </span>}
      </>,
      value: item.probability,
    }))} />
    <p role="status">Selected {token} (ID {candidate.id}) · count {candidate.count} · {percentage(candidate.probability)}</p>
    <LearningFlow label={`Chance of ${token} (ID ${candidate.id})`} steps={[
      { visual: "lookup", label: "Count the observations", detail: `This token followed the history ${times(candidate.count)} out of ${result.row_total} observed next tokens.`,
        why: "A token can be common overall yet rare after these particular tokens." },
      { visual: "adjust", label: "Give every token a share", detail: `For this token: ${candidate.count} + ${result.alpha} = ${numerator}. For the whole row: ${result.row_total} + ${result.alpha} × ${result.vocab_size} = ${result.denominator}.`,
        why: "A token never seen after this history can still come next. The added share gives it a chance." },
      { visual: "scores", label: "Divide by the row total with smoothing", detail: `${numerator} / ${result.denominator} ≈ ${percentage(candidate.probability)}. Every token uses this same denominator.`,
        why: "This turns the counts into chances that add up to 100% across the vocabulary." },
    ]} />
    <TableScroll label="Selected count and chance">
      <table className="data-table teaching-table"><caption>Selected count and chance</caption>
        <thead><tr><th scope="col">History IDs</th><th scope="col">Candidate</th><th scope="col">Count</th><th scope="col">Row total</th><th scope="col">Chance</th></tr></thead>
        <tbody><tr><td>{history}</td><td>{token} (ID {candidate.id})</td><td>{candidate.count}</td><td>{result.row_total}</td>
          <td>{numerator} / {result.denominator} ≈ {percentage(candidate.probability)}</td></tr></tbody>
      </table>
    </TableScroll>
    {result.row_total === 0 && <p>This history never occurred before a training target. Every token has the same chance, 1 / {result.vocab_size}.</p>}
    {result.row_total > 0 && candidate.count === 0 && <p>This row exists, but the selected token never followed it. All of its probability comes from smoothing.</p>}
    <VisualReading
      what="A counting model’s next-token chances for the highlighted ending. It counted patterns in training text; it has no neural-network layers."
      how={`Each row is a vocabulary token. Count means how often it followed this history. Bar width is its chance after adding smoothing, with full width equal to 100%. Showing ${result.candidates.length} of ${result.vocab_size} vocabulary entries.`}
      why="Comparing two counts uses one saved row. Change the prompt’s ending and choose Inspect counts to try a different row."
      notice={result.row_total === 0 ? `No matching history was observed. All ${result.vocab_size} tokens tie; the first row is not a learned favourite.`
        : `The selected token occurred ${times(candidate.count)} after this history. Smoothing adds a small allowance before the probability calculation above.`}
      source={<>Model <code>{model.id}</code> counted the training split of “{model.dataset_name}”. Its frozen tokeniser is <code>{model.tokeniser_id}</code>; validation text was held back from these counts.</>}
      limits="These are fitted next-token probabilities, not answer accuracy or retrieval relevance. Changing generation temperature changes draws, not the saved counts. Equal counts are ordered by token ID."
    />
  </div>;
}

interface Transcript { text: string; ids: number[] }
interface SetAside { prompt: string; transcript?: Transcript; draws: Draw[]; drawIndex: number }
/** A prompt short enough to quote in one line. */
const shorten = (text: string) => { const chars = Array.from(text); return chars.length > 40 ? chars.slice(0, 40).join("") + "…" : text; };
export function InspectCounts({ model, limits }: { model: Model; limits: Limits }) {
  const [prompt, setPrompt] = useState("");
  const [candidate, setCandidate] = useState("");
  const [result, setResult] = useState<Inspection>();
  const [transcript, setTranscript] = useState<Transcript>();
  const [draws, setDraws] = useState<Draw[]>([]);
  const [drawIndex, setDrawIndex] = useState(0);
  const [count, setCount] = useState(0);
  const [mode, setMode] = useState<"inspect" | "generate">();
  const [failure, setFailure] = useState<{ cause: unknown; action: "inspect" | "generate"; draw?: Draw }>();
  const [status, setStatus] = useState("");
  const [seed, setSeed] = useState("0");
  const [temperature, setTemperature] = useState("1");
  const [topK, setTopK] = useState("");
  const [budget, setBudget] = useState(String(limits.default_new_tokens));
  const work = useRef<AbortController | null>(null);
  const continueButton = useRef<HTMLButtonElement>(null);
  useEffect(() => () => work.current?.abort(), []);
  // After Stop, Continue text takes focus once it is drawn enabled again and Stop has gone,
  // not on the next frame, which on a slow machine could come first and find it disabled.
  const focusAfterStop = useRef(false);
  useEffect(() => {
    if (!focusAfterStop.current || mode) return;
    focusAfterStop.current = false;
    continueButton.current?.focus();
  });
  const consent = usePrivateModelConsent(model.id, model.dataset_private ? {
    code: "private_training_data", dataset_id: model.dataset_id, dataset_name: model.dataset_name,
    message: `This model counted private writing from “${model.dataset_name}” and can repeat it word for word.`,
  } : undefined);

  // Continued text that an edit or "Return to the original prompt" took off the screen, kept
  // until the page is left so it can be brought back; nothing about it is stored anywhere.
  const [aside, setAside] = useState<SetAside>();
  function edit(text: string) {
    work.current?.abort();
    if (transcript) setAside({ prompt, transcript, draws, drawIndex });
    setMode(undefined); setFailure(undefined); setStatus(""); setResult(undefined);
    setTranscript(undefined); setDraws([]); setPrompt(text);
  }
  function bringBack() {
    if (!aside) return;
    work.current?.abort();
    // Swap, so whatever is on screen is set aside in its turn.
    setAside(transcript || prompt !== aside.prompt ? { prompt, transcript, draws, drawIndex } : undefined);
    setMode(undefined); setFailure(undefined); setStatus(""); setResult(undefined);
    setPrompt(aside.prompt); setTranscript(aside.transcript); setDraws(aside.draws); setDrawIndex(aside.drawIndex);
  }
  const promptLimit = { bytes: limits.max_prompt_bytes, characters: null };
  const fitsPrompt = prompt.length > 0 && fitsTextLimit(prompt, promptLimit);
  const validCandidate = candidate === "" || (Number.isInteger(Number(candidate)) && +candidate >= 0 && +candidate < model.vocab_size);
  // Each sampling field checked against the server's N-gram limits (`GET /api/limits`).
  const ngram = useLimits().data?.generation.ngram;
  const problems = ngram ? {
    seed: checked(checkNumber(seed, ngram.seed, { name: "seed", pageMaximum: EXACT_IN_A_BROWSER, pageMinimum: { ...EXACT_IN_A_BROWSER, value: -EXACT_IN_A_BROWSER.value } })),
    temperature: checked(checkNumber(temperature, ngram.temperature, { name: "temperature" })),
    topK: topK.trim() === "" ? null : checked(checkNumber(topK, ngram.top_k, { name: "top-k" })),
    budget: checked(checkNumber(budget, ngram.max_new_tokens, { name: "number of new tokens" })),
  } : null;
  const validSampling = problems !== null && Object.values(problems).every(problem => problem === null);
  const keepsEvery = ngram?.top_k_beyond_vocabulary && topK.trim() !== "" && problems?.topK === null && +topK >= model.vocab_size;
  const ids = { prompt: useId(), seed: useId(), temperature: useId(), topK: useId(), topKNote: useId(), budget: useId() };

  async function inspect(draw?: Draw) {
    work.current?.abort();
    const controller = new AbortController();
    work.current = controller;
    setMode("inspect"); setResult(undefined); setFailure(undefined); setStatus("");
    // Keep every ID in the transcript. For very long text, the service only needs the retained suffix.
    const source = draw ? { ids: draw.history_ids } : transcript ? { ids: transcript.ids.slice(-limits.max_prompt_ids) } : { text: prompt };
    const chosen = draw?.token.id ?? (candidate === "" ? undefined : +candidate);
    try {
      const response = await api.post<Inspection>(modelPath(model.id) + "/inspect", { ...source, candidate_id: chosen }, { signal: controller.signal });
      if (!controller.signal.aborted) { setResult(response); setStatus("Count lookup complete."); }
    } catch (cause) {
      if (!controller.signal.aborted) setFailure({ cause, action: "inspect", draw });
    } finally { if (!controller.signal.aborted) setMode(undefined); }
  }

  async function generate() {
    work.current?.abort();
    const controller = new AbortController();
    work.current = controller;
    setMode("generate"); setCount(0); setFailure(undefined); setStatus("");
    // A four-ID suffix covers both the count history and the UTF-8 edit boundary.
    const source = transcript ? { ids: transcript.ids.slice(-4) } : { text: prompt };
    const received: Draw[] = [];
    let complete = false;
    try {
      await streamPost<ContinuationEvent>(modelPath(model.id) + "/continue", {
        ...source, seed: +seed, temperature: +temperature, top_k: topK === "" ? null : +topK,
        max_new_tokens: +budget, confirm_private: consent.confirmed,
      }, event => {
        if (controller.signal.aborted) return;
        if ("token" in event) {
          received.push(event);
          setCount(received.length);
        } else if ("done" in event) {
          complete = true;
          const old = Array.from(transcript?.text ?? "");
          const text = transcript ? old.slice(0, old.length - event.text_edit.remove_chars).join("") +
            Array.from(event.text).slice(event.text_edit.append_from).join("") : event.text;
          const ids = transcript ? transcript.ids.concat(received.map(d => d.token.id)) : event.ids;
          setTranscript({ text, ids }); setDraws(received); setDrawIndex(received.length - 1);
          setResult(undefined); setStatus(`Completed ${received.length} draws. The decoded text is ready.`);
        }
      }, { signal: controller.signal });
      if (!complete && !controller.signal.aborted) throw new Error("The stream ended before the lab returned the decoded text. Try the continuation again.");
    } catch (cause) {
      if (!controller.signal.aborted) setFailure({ cause, action: "generate" });
    } finally { if (!controller.signal.aborted) setMode(undefined); }
  }
  function stop() {
    work.current?.abort(); setMode(undefined);
    setStatus("Stopped. The unfinished batch was discarded. Your last complete text is ready to use.");
    focusAfterStop.current = true;
  }
  const draw = draws[drawIndex];
  return <>
    <section className="ngram-section" aria-labelledby="counts-heading"><h2 id="counts-heading">Fitted counts</h2>
      <p>A lookup reads one saved row. Enter the start of some text and ask which token might follow. This model uses up to {model.order - 1} preceding {model.order === 2 ? "token" : "tokens"}.</p>
      {model.order === 3 && <p>A one-token prompt uses the saved one-token row. An unseen two-token history gives every token an equal chance, even if its last token has a familiar row.</p>}
      <Explained id="ngram.counts.prompt">{control => <div className="field"><label htmlFor={ids.prompt}>Prompt</label><textarea {...control} id={ids.prompt} value={prompt} onChange={e => edit(e.target.value)} rows={3}
        aria-invalid={prompt.length > 0 && !fitsPrompt || undefined} aria-describedby={describedBy(control, `${ids.prompt}-count`)} />
        <TextLimitNote id={`${ids.prompt}-count`} text={prompt} limit={promptLimit} /></div>}</Explained>
      <p>{prompt.length === 0 ? "Enter some text to look up a history." : !fitsPrompt ? `Shorten the prompt to ${formatLimit(limits.max_prompt_bytes)} UTF-8 bytes.` : transcript ? "Further lookups and draws use the exact IDs of your completed text. Editing the prompt starts a new sequence and sets this text aside." : "The model reads the tokens of your prompt directly."}</p>
      {aside && <div className="ngram-actions"><p role="status">{aside.transcript
        ? `The continued text from the prompt “${shorten(aside.prompt)}” was set aside, with its draws.`
        : `The prompt “${shorten(aside.prompt)}” was set aside.`} It is kept on this page until you leave it.</p>
        {aside.transcript
          ? <Explained action="ngram.draw.bring_back">{control => <button {...control} className="button" disabled={!!mode} onClick={bringBack}>Bring back the continued text</button>}</Explained>
          : <Explained action="ngram.draw.bring_back_prompt">{control => <button {...control} className="button" disabled={!!mode} onClick={bringBack}>Bring back that prompt</button>}</Explained>}</div>}
      <Explained id="ngram.counts.candidate">{control => <label>Candidate token ID<input {...control} type="number" min="0" max={model.vocab_size - 1} value={candidate} onChange={e => { setCandidate(e.target.value); setResult(undefined); setFailure(undefined); }} disabled={!!mode} /></label>}</Explained>
      <p>Leave blank for the likeliest token, or enter any ID from 0 to {model.vocab_size - 1}, including one absent from the chart.</p>
      <Explained action="ngram.counts.inspect">{control => <button {...control} className="button" disabled={!fitsPrompt || !validCandidate || !!mode} onClick={() => void inspect()}>Inspect counts</button>}</Explained>
      {mode === "inspect" && <p role="status">Looking up the saved row…</p>}
      {failure?.action === "inspect" && <ErrorState error={failure.cause} retry={() => void inspect(failure.draw)} />}
      {result && transcript && transcript.ids.length > limits.max_prompt_ids && <p>For this long sequence the lookup can submit up to {formatCount(limits.max_prompt_ids)} ending IDs. The complete history used by this model fits inside that ending.</p>}
      {result && <CountResult result={result} model={model} />}
      <ExplainPanel topic="ngram_probability" />
    </section>
    <section className="ngram-section" aria-labelledby="continue-heading"><h2 id="continue-heading">Continue the text</h2>
      <p>Draw a next token, append its ID, then use the new ending as the next history. This repeats patterns in the training text. Following instructions would require different training.</p>
      <WithLimits>{({ generation: { ngram: bounds } }) => <fieldset className="ngram-fields" disabled={!!mode}><legend>Sampling controls</legend>
        <Explained id="ngram.draw.seed">{control => <div className="field"><label htmlFor={ids.seed}>Seed</label><input {...control} id={ids.seed} type="number" step="1" value={seed} onChange={e => setSeed(e.target.value)}
          aria-invalid={!!problems?.seed || undefined} aria-describedby={describedBy(control, problems?.seed && `${ids.seed}-problem`)} />
          <FieldProblem id={`${ids.seed}-problem`} problem={problems?.seed ?? null} /></div>}</Explained>
        <Explained id="ngram.draw.temperature">{control => <div className="field"><label htmlFor={ids.temperature}>Temperature</label><input {...control} id={ids.temperature} type="number" min={Number(bounds.temperature.minimum)}
          max={bounds.temperature.maximum === null ? undefined : Number(bounds.temperature.maximum)} step="any" value={temperature} onChange={e => setTemperature(e.target.value)}
          aria-invalid={!!problems?.temperature || undefined} aria-describedby={describedBy(control, problems?.temperature && `${ids.temperature}-problem`)} />
          <FieldProblem id={`${ids.temperature}-problem`} problem={problems?.temperature ?? null} /></div>}</Explained>
        <Explained id="ngram.draw.top_k">{control => <div className="field"><label htmlFor={ids.topK}>Top-k</label><input {...control} id={ids.topK} type="number" min={Number(bounds.top_k.minimum)}
          max={bounds.top_k.maximum === null ? undefined : Number(bounds.top_k.maximum)} value={topK} onChange={e => setTopK(e.target.value)}
          aria-invalid={!!problems?.topK || undefined} aria-describedby={describedBy(control, problems?.topK && `${ids.topK}-problem`, keepsEvery && ids.topKNote)} />
          <FieldProblem id={`${ids.topK}-problem`} problem={problems?.topK ?? null} />
          {keepsEvery && <span className="field__help" id={ids.topKNote}>This model has {formatLimit(model.vocab_size)} tokens, so this keeps every token, as blank does.</span>}</div>}</Explained>
        <Explained id="ngram.draw.new_tokens">{control => <div className="field"><label htmlFor={ids.budget}>New tokens</label><input {...control} id={ids.budget} type="number" min={Number(bounds.max_new_tokens.minimum)}
          max={bounds.max_new_tokens.maximum === null ? undefined : Number(bounds.max_new_tokens.maximum)} value={budget} onChange={e => setBudget(e.target.value)}
          aria-invalid={!!problems?.budget || undefined} aria-describedby={describedBy(control, problems?.budget && `${ids.budget}-problem`)} />
          <FieldProblem id={`${ids.budget}-problem`} problem={problems?.budget ?? null} /></div>}</Explained>
      </fieldset>}</WithLimits>
      <p>At temperature 1 the draw uses the fitted chances unless top-k removes candidates. Lower temperatures favour likely tokens. Zero chooses a likeliest token. Leave top-k blank to keep all candidates. Each request starts its own sequence of random draws from the seed.</p>
      <p>The request limit is {formatCount(limits.max_new_tokens)} new tokens per request, bounding CPU work and the stream size. Try 1 first to see one decision. These controls leave the table and its held-back score unchanged.</p>
      <fieldset disabled={!!mode} className="ngram-consent">{consent.notice}</fieldset>
      <div className="ngram-actions"><Explained action="ngram.draw.continue">{control => <button {...control} ref={continueButton} className="button button--primary" disabled={!fitsPrompt || !validSampling || consent.blocked || !!mode} onClick={() => void generate()}>Continue text</button>}</Explained>
        {mode === "generate" && <Explained action="ngram.draw.stop">{control => <button {...control} className="button" onClick={stop}>Stop</button>}</Explained>}
      </div>
      <p role="status">{mode === "generate" ? `${count} tokens drawn in this batch…` : status}</p>
      {failure?.action === "generate" && <ErrorState error={failure.cause} retry={validSampling && !consent.blocked ? () => void generate() : undefined} />}
      {transcript && <div className="ngram-result"><h3>Decoded text</h3>
        <pre aria-label="Decoded text">{transcript.text}</pre>
        <details><summary>Exact token IDs ({transcript.ids.length})</summary><p>{transcript.ids.join(", ")}</p></details>
        {draw && <><Explained id="ngram.draw.which">{control => <label>Draw in the last batch<input {...control} type="number" min={1} max={draws.length} value={drawIndex + 1} onChange={e => {
          const index = Number(e.target.value) - 1; if (Number.isInteger(index) && index >= 0 && index < draws.length) setDrawIndex(index);
        }} /></label>}</Explained>
          <p>History {draw.history_ids.join(", ")} → {visibleText(draw.token.text)} (ID {draw.token.id}). Fitted chance {percentage(draw.fitted_probability)}, chance after sampling controls {percentage(draw.sampled_probability)}.</p>
          <Explained action="ngram.draw.inspect_draw">{control => <button {...control} className="button" disabled={!!mode} onClick={() => void inspect(draw)}>Inspect this draw’s counts</button>}</Explained></>}
        <Explained action="ngram.draw.reset">{control => <button {...control} className="button" onClick={() => edit(prompt)}>Return to the original prompt</button>}</Explained>
      </div>}
    </section>
  </>;
}
