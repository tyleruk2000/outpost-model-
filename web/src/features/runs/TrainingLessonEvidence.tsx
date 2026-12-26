import type { Ref } from "react";
import { TokenStrip, exactText } from "../../components/TokenStrip";
import { pieceName } from "../learning/index.trainingExample";
import type { LessonComparison, LessonEvaluation } from "./trainingLessonModel";

function percentage(probability: number): string {
  return `${Number((probability * 100).toPrecision(5))}%`;
}

function Chance({ value, rank, maximum, side }: { value: number; rank: number | null; maximum: number; side: string }) {
  return <div className="training-lesson__chance">
    <span className="training-lesson__track" aria-hidden="true">
      <span className={`training-lesson__bar training-lesson__bar--${side}`} style={{ inlineSize: `${value / maximum * 100}%` }} />
    </span>
    <strong className="num" data-probability={value}>{percentage(value)}</strong>
    <small>{rank === null ? "Outside the leading five" : `Rank ${rank}`}</small>
  </div>;
}

function ComparisonSummary({ result }: { result: LessonComparison }) {
  const { candidates, earlier, later, prompt } = result;
  const leaders = [
    { step: earlier.step, piece: candidates.find(candidate => candidate.earlier_rank === 1), side: "earlier_prob" },
    { step: later.step, piece: candidates.find(candidate => candidate.later_rank === 1), side: "later_prob" },
  ] as const;
  const [before, after] = leaders.map(leader => leader.piece);
  const savedSamples = [earlier, later].some(({ evaluation }) => evaluation.sample !== null && evaluation.sample_settings);
  return <div className="training-lesson__measurements">
    <div className="training-lesson__card">
      {before && after && <p>{before.id === after.id
        ? "The same token ranked first at both steps." : "A different token ranked first after training."}</p>}
      <table className="data-table teaching-table training-lesson__table">
        <caption>Most likely next token at each step</caption>
        <thead><tr><th scope="col">Save</th><th scope="col">Token</th><th scope="col">Chance</th></tr></thead>
        <tbody>{leaders.map(({ step, piece, side }) => <tr key={step}>
          <th scope="row">Step {step}</th>
          <td>{piece ? <><code>{pieceName(piece)}</code><small>ID {piece.id}</small></> : "Unavailable"}</td>
          <td>{piece ? percentage(piece[side]) : "Unavailable"}</td>
        </tr>)}</tbody>
      </table>
    </div>
    <div className="training-lesson__card">
      <table className="data-table teaching-table training-lesson__table training-lesson__scope">
        <caption>What stayed fixed and what was measured</caption>
        <tbody>
          <tr><th scope="row">Input</th><td>Both checkpoints read the same {prompt.retained_length} {prompt.retained_length === 1 ? "token" : "tokens"}.</td></tr>
          <tr><th scope="row">Model</th><td>The model layout and tokeniser stayed fixed. Step {later.step} includes {later.step - earlier.step} more weight updates.</td></tr>
          <tr><th scope="row">Prediction</th><td>Calculated now from your text using each set of saved weights.</td></tr>
          <tr><th scope="row">Loss</th><td>{result.loss_windows.matched
            ? "Recorded during training using matching windows from training and held-back text."
            : "Saved measurements where available. Matching windows could not be verified."}</td></tr>
          <tr><th scope="row">Samples</th><td>{savedSamples ? "Saved during evaluation with the starting text shown below." : "No samples with saved draw settings are available."}</td></tr>
        </tbody>
      </table>
    </div>
  </div>;
}

function Candidates({ candidates, earlier, later }: Pick<LessonComparison, "candidates"> & { earlier: number; later: number }) {
  const largest = Math.max(0, ...candidates.flatMap(candidate => [candidate.earlier_prob, candidate.later_prob]));
  const tick = 10 ** Math.floor(Math.log10(largest || 0.01)) / 2;
  const maximum = Math.min(1, Math.max(tick, Math.ceil(largest / tick) * tick));
  const unchangedChances = candidates.every(candidate => candidate.earlier_prob === candidate.later_prob);

  return <section className="training-lesson__card" aria-label="Next-token chances">
    <h4>Which token could come next?</h4>
    <p>{unchangedChances ? "The chances shown here stayed the same." : "Each row follows the same token in both checkpoints."}</p>
    <figure className="training-lesson__odds">
      <figcaption>Next-token chance · both columns use the same 0–{percentage(maximum)} scale</figcaption>
      <table className="data-table teaching-table training-lesson__table">
        <thead><tr>
          <th scope="col">Token</th>
          <th scope="col"><span className="training-lesson__key training-lesson__bar--earlier" />Step {earlier}</th>
          <th scope="col"><span className="training-lesson__key training-lesson__bar--later" />Step {later}</th>
        </tr></thead>
        <tbody>
          {candidates.map(candidate => <tr key={candidate.id} data-token-id={candidate.id}>
            <th scope="row"><code>{exactText(candidate.text)}</code><small>ID {candidate.id}</small></th>
            <td><Chance value={candidate.earlier_prob} rank={candidate.earlier_rank} maximum={maximum} side="earlier" /></td>
            <td><Chance value={candidate.later_prob} rank={candidate.later_rank} maximum={maximum} side="later" /></td>
          </tr>)}
        </tbody>
      </table>
    </figure>
    <p className="field__help">The chart includes the five leading tokens from each step. Each chance comes from all possible tokens, so the rows can add up to less than 100%.</p>
  </section>;
}

function Weight({ weight, earlier, later }: Pick<LessonComparison, "weight"> & { earlier: number; later: number }) {
  return <section className="training-lesson__card" aria-label="One weight before and after">
    <h4>Look inside one weight</h4>
    <p>The last input token uses row {weight.row} of the model’s lookup table. Follow one number in that row.</p>
    <code className="training-lesson__coordinate">{weight.name}[{weight.row}, {weight.column}]</code>
    <dl className="training-lesson__values">
      <div><dt>Step {earlier}</dt><dd data-value={weight.earlier}>{weight.earlier.toPrecision(7)}</dd></div>
      <div><dt>Step {later}</dt><dd data-value={weight.later}>{weight.later.toPrecision(7)}</dd></div>
      <div><dt>Change</dt><dd data-value={weight.delta}>{weight.delta > 0 ? "+" : ""}{weight.delta.toPrecision(7)}</dd></div>
    </dl>
    <p className="field__help">A weight is a number training can adjust. {weight.delta === 0 ? "This one stayed the same." : "This is one of many numbers that can move."} The model uses many weights together to make a prediction.</p>
  </section>;
}

function Losses({ earlier, later, loss_windows: windows }: Pick<LessonComparison, "earlier" | "later" | "loss_windows">) {
  const measures = [
    { label: "Training text", first: earlier.evaluation.train_loss, second: later.evaluation.train_loss },
    { label: "Held-back text", first: earlier.evaluation.val_loss, second: later.evaluation.val_loss },
  ];
  const heldBackRose = earlier.evaluation.val_loss !== null && later.evaluation.val_loss !== null
    && later.evaluation.val_loss > earlier.evaluation.val_loss;
  const recipe = windows.recipe;

  return <section className="training-lesson__card" aria-label="Measured loss at each step">
    <h4>How well did it predict the measured text?</h4>
    {windows.matched
      ? <p>Both steps used the same windows from each split. {heldBackRose && "Held-back loss rose on those examples, so the practice did not improve this held-back measurement."}</p>
      : <p>{windows.reason ?? "The records could not establish a shared evaluation."} These are the available measurements for each step.</p>}
    <table className="data-table teaching-table training-lesson__table">
      <thead><tr><th scope="col">Loss</th><th scope="col">Step {earlier.step}</th><th scope="col">Step {later.step}</th></tr></thead>
      <tbody>{measures.map(({ label, first, second }) => <tr key={label}>
        <th scope="row">{label}</th>
        {[first, second].map((value, index) => <td key={index} className="num" data-value={value ?? undefined}>
          {value === null ? "Unavailable" : value.toFixed(5)}
        </td>)}
      </tr>)}</tbody>
    </table>
    {measures.some(measure => measure.first === null || measure.second === null) &&
      <p className="field__help">Unavailable means this checkpoint has no usable record for that measurement.</p>}
    <p className="field__help">Lower loss means the model tended to give the actual next tokens a higher chance on the text measured.</p>
    {windows.matched && recipe && <details>
      <summary>How were the text windows matched?</summary>
      <p>For each split, both checkpoints used the same encoded text, window selection rule and seed ({recipe.seed}). Each measurement used {recipe.batches} batches of {recipe.batch_size} windows, with {recipe.block_size} input tokens in each. Loss is measured in nats per token.</p>
    </details>}
  </section>;
}

function Sample({ step, evaluation }: { step: number; evaluation: LessonEvaluation }) {
  const { sample, sample_settings: settings } = evaluation;
  return <section className="training-lesson__sample" aria-label={`Sample at step ${step}`}>
    <h5>Step {step}</h5>
    {sample !== null && settings ? <>
      <pre data-testid="training-lesson-sample">{sample}</pre>
      {sample === "" && <p className="field__help">This saved sample contains no visible text.</p>}
      <dl className="training-lesson__sample-settings">
        <div><dt>Starting text</dt><dd><code>{exactText(settings.prompt)}</code></dd></div>
        <div><dt>Draw settings</dt><dd>Temperature {settings.temperature} · seed {settings.seed} · {settings.top_k === null ? "all tokens" : `top ${settings.top_k}`}</dd></div>
        <div><dt>Length and device</dt><dd>Up to {settings.max_new_tokens} tokens · {settings.device} · cache {settings.use_cache ? "on" : "off"}</dd></div>
      </dl>
    </> : <p>No sample with recorded draw settings is available for this step.</p>}
  </section>;
}

export function TrainingLessonEvidence({ result, heading }: { result: LessonComparison; heading: Ref<HTMLHeadingElement> }) {
  const { prompt, inputs, earlier, later, candidates, weight } = result;
  const marks = Object.fromEntries(prompt.unknown.map(position => [position, "unknown" as const]));
  const replacement = [...prompt.tokens, ...candidates].some(piece => piece.text.includes("\uFFFD"));
  return <section className="training-lesson__evidence" aria-label="Comparison evidence">
    <header className="training-lesson__intro">
      <h3 tabIndex={-1} ref={heading}>Step {earlier.step} to step {later.step}</h3>
      <p>One prompt, two saved versions of the same model.</p>
    </header>
    <section className="training-lesson__card training-lesson__input-pieces" aria-label="Shared input tokens">
      <h4>Same input at both steps</h4>
      <TokenStrip tokens={prompt.tokens} selected={prompt.position} marks={marks} isPartial={() => false} label="Retained input tokens and IDs" />
      <div className="training-lesson__split" aria-hidden="true">
        <span>↳ Step {earlier.step}</span><span>↳ Step {later.step}</span>
      </div>
      <p className="field__help">
        Both versions read these {prompt.retained_length} tokens and predicted after the highlighted token.
        {prompt.dropped_prefix > 0 && ` ${prompt.dropped_prefix} earlier ${prompt.dropped_prefix === 1 ? "token was" : "tokens were"} dropped to fit the input window.`}
        {prompt.unknown.length > 0 && " The marked unknown tokens have no matching entry in this tokeniser."}
      </p>
      {replacement && <p className="field__help">The mark � can appear for an unknown token, a token containing part of a character or the literal character itself. Read the ID to tell them apart.</p>}
      <details>
        <summary>See the saved inputs</summary>
        <dl className="training-lesson__sample-settings">
          <div><dt>Run</dt><dd><code>{result.run_id}</code></dd></div>
          <div><dt>Dataset</dt><dd><code>{inputs.dataset_id}</code></dd></div>
          <div><dt>Tokeniser</dt><dd><code>{inputs.tokeniser_id}</code></dd></div>
        </dl>
      </details>
    </section>
    <ComparisonSummary result={result} />
    <Candidates candidates={candidates} earlier={earlier.step} later={later.step} />
    <div className="training-lesson__measurements">
      <Weight weight={weight} earlier={earlier.step} later={later.step} />
      <Losses earlier={earlier} later={later} loss_windows={result.loss_windows} />
    </div>
    <section className="training-lesson__card" aria-label="Saved samples at each step">
      <h4>Read the saved samples</h4>
      <div className="training-lesson__samples">
        <Sample step={earlier.step} evaluation={earlier.evaluation} />
        <Sample step={later.step} evaluation={later.evaluation} />
      </div>
      <p className="field__help">Each sample is one continuation drawn and saved during evaluation. It uses the starting text shown on its card. Try comparing the loss as well as the writing you see.</p>
    </section>
  </section>;
}
