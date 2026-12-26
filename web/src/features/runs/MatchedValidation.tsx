import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Explained } from "../../components/ControlHelp";
import { Link } from "react-router";
import { ApiError } from "../../api/client";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { TokenStrip } from "../../components/TokenStrip";
import { LearningFlow } from "../../components/LearningFlow";
import { guideHref } from "../../content/guideSlugs";
import { isStalePromptSource, scoreMatched, type MatchedScore } from "../microscope/prompt/promptApi";
import { describePiece, piecesForStrip } from "../microscope/prompt/promptPieces";
import { canReadSavedEvidence } from "../microscope/selection";
import { sameVocabulary, type ModelArm } from "./savedComparison";

const short = (value: number) => Number(value.toPrecision(6)).toString();
const chance = (nats: number) => {
  const probability = Math.exp(-nats);
  return probability > 0 ? `${short(100 * probability)}%` : "a chance below display precision";
};

function ValidationReceipt({ result }: { result: MatchedScore }) {
  const [focus, setFocus] = useState(1);
  const group = result.population;
  const selected = result.examples[focus - 1]!;
  const window = result.prefix.slice(focus - selected.history, focus + 1);
  const a = result.primary.mean_nats_per_target, b = result.comparison.mean_nats_per_target;
  return <div className="compare-section">
    <p>Each model scored the first {group.targets} next-token targets in the held-back split, using up to {group.max_history} earlier tokens.
      The models earn a smaller penalty when they give more probability to the expected next token.</p>
    <p>This bounded prefix has an average penalty measured in nats per target. <Link to={guideHref("docs/concepts/loss-and-gradients.md")}>Read how loss measures the next-token chance</Link>.</p>
    <div className="compare-model-grid">
      {([["A", result.primary], ["B", result.comparison]] as const).map(([side, arm]) => <section key={side}
        className="compare-model-card" aria-label={`Validation score ${side}`}>
        <h4>{side} · saved step {arm.source.step}</h4>
        <p><strong>{short(arm.mean_nats_per_target)} nats per target</strong></p>
        <p>Verified validation set <code>{arm.dataset_id}</code></p>
      </section>)}
    </div>
    <p>{a === b ? "The mean penalties are equal on these targets."
      : `${a < b ? "A" : "B"} gave this prefix a lower mean penalty. Other text and answer quality need their own checks.`}</p>
    <p>Choose a target. The highlighted token is the expected next token from the held-back text. Both models received only the earlier tokens.</p>
    <Explained id="runs.saved.target">
      {control => <label className="field"><span className="field__label">Validation target</span>
        <select {...control} className="field__input" value={focus} onChange={event => setFocus(Number(event.target.value))}>
          {result.examples.map(row => <option key={row.index} value={row.index}>{row.index} · {describePiece(row.target)}</option>)}
        </select>
      </label>}
    </Explained>
    <TokenStrip tokens={window} {...piecesForStrip(window)} selected={window.length - 1} label="Shared history and target" />
    <p>Target {focus} · {selected.history} preceding tokens.</p>
    <div className="compare-section">
      {([["A", result.primary, selected.primary_loss], ["B", result.comparison, selected.comparison_loss]] as const)
        .map(([side, arm, loss]) => <LearningFlow key={side} label={`Follow target ${focus} through model ${side}`} steps={[
          { label: `${side} · saved step ${arm.source.step}`, detail: `${selected.history} earlier tokens go into this model.`,
            why: "Use the saved weights; do not train.", visual: "layers" },
          { label: chance(loss), detail: `Chance assigned to ${describePiece(selected.target)}.`,
            why: "Check the token that really came next.", visual: "scores" },
          { label: `${short(loss)} nats`, detail: "Recorded loss; mathematically −ln(p).",
            why: "A larger chance gives a smaller penalty.", visual: "compare" },
        ]} />)}
    </div>
    <ul>
      <li>The arrows follow the calculation, not a training update. Neither model changes here.</li>
      <li>The chance is recovered from the measured loss. Displayed values are rounded; the table keeps the recorded losses.</li>
    </ul>
    <details><summary>Exact losses and source record</summary>
      <TableScroll label="Exact validation target losses">
        <table className="data-table">
          <caption>Exact validation target losses</caption>
          <thead><tr><th scope="col">Index</th><th scope="col">Actual target</th><th scope="col">History tokens</th>
            <th scope="col">A (nats)</th><th scope="col">B (nats)</th></tr></thead>
          <tbody>{result.examples.map(row => <tr key={row.index}><th scope="row">{row.index}</th><td>{describePiece(row.target)}</td>
            <td>{row.history}</td><td>{row.primary_loss}</td><td>{row.comparison_loss}</td></tr>)}</tbody>
        </table>
      </TableScroll>
      <pre>{JSON.stringify({ primary: result.primary, comparison: result.comparison, population: group }, null, 2)}</pre>
    </details>
  </div>;
}

export function MatchedValidation({ left, right, authorise, onFailure }: {
  left: ModelArm; right: ModelArm; authorise: () => boolean; onFailure: (error: unknown) => void;
}) {
  const id = useId();
  const buildA = left.observation.manifest.architecture, buildB = right.observation.manifest.architecture;
  const limit = Math.min(128, buildA.block_size, buildB.block_size);
  const [history, setHistory] = useState(String(Math.min(limit, 16)));
  const [targets, setTargets] = useState("16");
  const [result, setResult] = useState<MatchedScore>();
  const [error, setError] = useState<unknown>();
  const [busy, setBusy] = useState(false);
  const active = useRef<AbortController | null>(null);
  useEffect(() => () => active.current?.abort(), []);
  const blocked = !sameVocabulary(left, right) ? "These vocabularies define different target IDs. Use each model’s own validation evidence."
    : !buildA.use_causal_mask || !buildB.use_causal_mask
      ? "Both models need to limit attention to earlier tokens for this matched task." : undefined;

  function clear() {
    active.current?.abort();
    active.current = null;
    setBusy(false);
    setError(undefined);
    setResult(undefined);
  }

  async function compare(event: FormEvent) {
    event.preventDefault();
    if (blocked || !authorise()) return;
    clear();
    const controller = new AbortController();
    active.current = controller;
    const { signal } = controller;
    const accepts = () => active.current === controller && canReadSavedEvidence(authorise, signal);
    setBusy(true);
    try {
      const score = await scoreMatched(left.observation.selection, right.observation.selection,
        { history: Number(history), targets: Number(targets) }, left.observation.manifest.tokeniser.sha256, signal);
      if (accepts()) setResult(score);
    } catch (error) {
      if (!accepts()) return;
      setError(error);
      if (isStalePromptSource(error) || error instanceof ApiError && error.code === "private_training_data") onFailure(error);
    } finally {
      if (active.current === controller) {
        active.current = null;
        setBusy(false);
      }
    }
  }

  return <section className="compare-section" aria-labelledby={id}>
    <h3 id={id}>Check the same held-back targets</h3>
    <p>Use this when you want to compare prediction on one actual validation set. The lab checks both saved vocabulary and split records before running the models.</p>
    {blocked ? <p>{blocked}</p> : <form className="compare-section" onSubmit={event => void compare(event)}>
      <div className="compare-model-grid">
        <Explained id="runs.saved.history">
          {control => <label className="field"><span className="field__label">Maximum preceding tokens</span>
            <input {...control} type="number" className="field__input" min={1} max={limit} required value={history}
              onChange={event => { clear(); setHistory(event.target.value); }} /></label>}
        </Explained>
        <Explained id="runs.saved.targets">
          {control => <label className="field"><span className="field__label">Maximum held-back targets</span>
            <input {...control} type="number" className="field__input" min={1} max={32} required value={targets}
              onChange={event => { clear(); setTargets(event.target.value); }} /></label>}
        </Explained>
      </div>
      <div className="compare-model-links">
        <Explained action="runs.saved.score">
          {control => <button {...control} className="button button--primary" type="submit" disabled={busy}>Score the matched validation prefix</button>}
        </Explained>
        {busy && <Explained action="runs.saved.stop_scoring">
          {control => <button {...control} type="button" className="button" onClick={clear}>Stop scoring</button>}
        </Explained>}
      </div>
    </form>}
    {busy && <Loading label="Checking the saved validation IDs and scoring both models" />}
    {error !== undefined && <ErrorState error={error} />}
    {result && <ValidationReceipt result={result} />}
  </section>;
}
