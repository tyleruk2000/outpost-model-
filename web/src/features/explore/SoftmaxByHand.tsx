/**
 * Next-token odds, worked by hand: the two likeliest tokens' raw scores (logits) and
 * their chances, so a person can check softmax with a calculator. Softmax gives token
 * i the share e^z_i / Σ e^z_j (`model/sampling.py` `adjust`), so the ratio of two
 * chances is e to the gap between their scores, and temperature T divides that gap.
 */

import { formatCount, formatProbability } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { TableScroll } from "../../components/TableScroll";
import { spokenText } from "../../components/TokenStrip";
import type { Candidate } from "../../api/types";
import { GREEDY_BELOW, softmaxByHand } from "./odds";

const scores = new Intl.NumberFormat("en-GB", { minimumFractionDigits: 4, maximumFractionDigits: 4 });
const ratios = new Intl.NumberFormat("en-GB", { minimumSignificantDigits: 3, maximumSignificantDigits: 3 });
const temperatures = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 2 });
/** Below this a probability rounded to 4 places (`inspect/service.py` `DECIMALS`) is too coarse to divide by. */
const CHECKABLE = 0.01;

export function SoftmaxByHand({ raw, adjusted, temperature, topK, vocabSize }: {
  /** `topK` as sent to the server: null or 0 keeps every token. */
  raw: Candidate[]; adjusted: Candidate[]; temperature: number; topK: number | null; vocabSize: number;
}) {
  const hand = softmaxByHand(raw, adjusted);
  if (!hand) return null;
  const { first, second, gap } = hand;
  const t = temperatures.format(temperature);
  const settings = temperature !== 1 || first.adjusted !== first.prob || second.adjusted !== second.prob;
  let tempered = null;
  if (temperature < GREEDY_BELOW) {
    tempered = <>At temperature 0 nothing is divided: the top score takes all the probability.</>;
  } else if (topK === 1) {
    // Only top-k 1 removes the second likeliest. A chance shown as 0 otherwise is one
    // rounded to 4 places (`inspect/service.py` `DECIMALS`), not one top-k removed.
    tempered = <>Top-k left <code>{spokenText(second.text)}</code> out, so after the settings its chance is 0.</>;
  } else if (temperature !== 1 && first.adjusted !== undefined && second.adjusted !== undefined) {
    const widened = Math.exp(gap / temperature);
    tempered = (
      <>
        At temperature {t} the gap is divided by {t} first: <span className="num">e<sup>{scores.format(gap)} ÷ {t}</sup> = {ratios.format(widened)}</span>
        {second.adjusted >= CHECKABLE ? (
          <>, and the chances after the settings give <span className="num">{formatProbability(first.adjusted)} ÷ {formatProbability(second.adjusted)} = {ratios.format(first.adjusted / second.adjusted)}</span>.</>
        ) : "."}
      </>
    );
  }
  return (
    <section className="odds-hand" aria-label="Scores to chances, by hand">
      <h3 className="explore-panel__subtitle">Scores to chances, by hand</h3>
      <p className="explore-panel__note">
        The model's last layer gives each of its {formatCount(vocabSize)} tokens a score, called a <GlossaryTerm term="logit" />. <GlossaryTerm term="softmax">Softmax</GlossaryTerm> turns the scores into chances that add up to
        100%: each token's chance is e to its score, divided by the total of e to every score. So only the gap between two scores sets how their
        chances compare.
      </p>
      <TableScroll label="The two likeliest tokens' scores and chances">
        <table className="data-table odds-hand__table">
          <thead>
            <tr>
              <th scope="col">Token</th>
              <th scope="col">Score (logit)</th>
              <th scope="col">The model's own chance</th>
              {settings ? <th scope="col">After temperature and top-k</th> : null}
            </tr>
          </thead>
          <tbody>
            {[first, second].map((one) => (
              <tr key={one.id}>
                <th scope="row"><code>{spokenText(one.text)}</code></th>
                <td className="num">{scores.format(one.logit)}</td>
                <td className="num">{formatProbability(one.prob)}</td>
                {settings ? <td className="num">{one.adjusted === undefined ? "–" : formatProbability(one.adjusted)}</td> : null}
              </tr>
            ))}
          </tbody>
        </table>
      </TableScroll>
      <p className="odds-hand__sum">
        Gap: <span className="num">{scores.format(first.logit)} − {scores.format(second.logit)} = {scores.format(gap)}</span>.{" "}
        <span className="num">e<sup>{scores.format(gap)}</sup> = {ratios.format(hand.fromScores)}</span>
        {second.prob >= CHECKABLE ? (
          <>, and <span className="num">{formatProbability(first.prob)} ÷ {formatProbability(second.prob)} = {ratios.format(hand.fromChances)}</span>: the same, up to rounding.</>
        ) : <>: <code>{spokenText(first.text)}</code> is that many times likelier.</>}
        {tempered ? <> {tempered}</> : null}
      </p>
    </section>
  );
}
