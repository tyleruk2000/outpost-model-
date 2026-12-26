import { Link } from "react-router";
import type { RunEvalRow, RunStepRow } from "../../api/types";
import { formatCount, formatProbability } from "../../components/format";
import { guideHref } from "../../content/guideSlugs";
import { formatLoss } from "../../api/runQueries";

/**
 * What the run's loss measures, with its own numbers: the loss of a uniform guess over
 * the run's vocabulary, ln V, beside the first losses the run recorded; and the other
 * loss the lab trains with, in the embedding lab.
 */
export function LossComparison({ steps, evals, vocabSize, vocabLoading = false }: {
  steps: RunStepRow[]; evals: RunEvalRow[]; vocabSize: number | null;
  /** True while the run's tokeniser, and so its vocabulary size, is still being fetched. */
  vocabLoading?: boolean;
}) {
  const uniform = vocabSize ? Math.log(vocabSize) : null;
  const firstStep = steps[0];
  const firstEval = evals[0];
  const lastEval = evals.at(-1);
  // The loss as shown (three decimals), so the sums below can be checked by hand from it.
  const shown = lastEval ? Math.round(lastEval.val_loss * 1000) / 1000 : null;
  return <section className="loss-comparison" aria-labelledby="loss-comparison-title">
    <h3 id="loss-comparison-title">What this loss measures</h3>
    <p>This run trains with cross-entropy for next-token prediction. At every position of every window, the model gives each
      token in its vocabulary a probability; the penalty is minus the natural log of the probability it gave the token that actually
      came next. The loss is the mean of those penalties, in nats per token (<code>F.cross_entropy</code> in
      {" "}<code>server/modellab/model/gpt.py</code>, excerpt <code>loss</code>).</p>
    <dl className="loss-comparison__numbers">
      <div><dt>A uniform guess</dt><dd>{uniform === null && vocabLoading
        ? <span role="status">Loading the run's tokeniser to find its vocabulary size…</span>
        : uniform === null
        ? "The run's tokeniser is unavailable, so its vocabulary size, and ln V, are unknown."
        : <>ln {formatCount(vocabSize!)} = {formatLoss(uniform)} nats: the loss of giving each of the {formatCount(vocabSize!)} tokens the same chance. This is calculated, not measured.</>}</dd></div>
      <div><dt>First recorded batch loss</dt><dd>{firstStep
        ? <>{formatLoss(firstStep.loss)} nats: the practice batch of step {formatCount(firstStep.step)}, measured before that step's update.</>
        : "No training step has been recorded yet."}</dd></div>
      <div><dt>First evaluation</dt><dd>{firstEval
        ? <>{formatLoss(firstEval.train_loss)} on sampled practice text and {formatLoss(firstEval.val_loss)} on held-back text, at step {formatCount(firstEval.step)}.</>
        : "No evaluation has been recorded yet."}</dd></div>
    </dl>
    {lastEval && shown !== null && <div className="loss-comparison__by-hand">
      <h4>Turn the loss back into a chance</h4>
      <p>At step {formatCount(lastEval.step)} the validation loss was <span className="num">{formatLoss(shown)}</span>. Undo the minus and the log:
        {" "}e<sup>−{formatLoss(shown)}</sup> = <span className="num">{Math.exp(-shown).toFixed(3)}</span>, or {formatProbability(Math.exp(-shown))}. So on the
        held-back windows it measured, the model gave the token that really came next a probability of about {formatProbability(Math.exp(-shown))}
        {" "}on average (a <Link to={guideHref("docs/glossary.md", "geometric-mean-geometric-mean-probability")}>geometric mean</Link>: the logs are averaged, then turned back).
        {vocabSize ? <> A uniform guess gives each of the {formatCount(vocabSize)} tokens 1/{formatCount(vocabSize)} = <span className="num">{(1 / vocabSize).toFixed(3)}</span>.</> : null}
        {" "}The other way round, e<sup>{formatLoss(shown)}</sup> = <span className="num">{Math.exp(shown).toFixed(2)}</span> is the
        {" "}<Link to={guideHref("docs/glossary.md", "perplexity")}>perplexity</Link>: on that text the model was as unsure as if it chose evenly among
        {" "}about {Math.exp(shown).toFixed(1)} tokens.</p>
    </div>}
    <p>Compare the first losses with ln V. The model starts from small random weights (standard deviation 0.02, <code>_init_weights</code> in <code>gpt.py</code>),
      so its first probabilities are spread almost evenly and its first loss is expected to be close to ln V.
      A run that starts from saved weights, as fine-tuning does, did not start from random weights, so this comparison does not apply to it. A loss under ln V means the model now gives
      the actual next tokens more than an equal share on that text.</p>
    <p>Cross-entropy is not the only loss in the lab. The <Link to="/embeddings">Embeddings</Link> lab trains a passage encoder
      with a contrastive loss: it divides the cosine scores between each question and its allowed passages by a temperature, and the
      penalty is minus the log of the probability share that falls on the question's useful passages
      (<code>masked_contrastive_loss</code> in <code>server/modellab/training/embedding_math.py</code>).
      {" "}<Link to="/guides/embedding-training#6-turn-scores-into-a-penalty-then-change-the-weights">Read how that loss is calculated</Link>.</p>
  </section>;
}
