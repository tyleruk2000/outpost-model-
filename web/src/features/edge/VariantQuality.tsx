/**
 * Section 6: quality by variant, against the 32-bit model on the same held-back windows,
 * and each variant's greedy reply token by token, the first token that differs from the
 * 32-bit reply outlined and named in words (not by colour alone).
 */
import { useQuery } from "@tanstack/react-query";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { formatCount } from "../../components/format";
import { partNumber } from "../../components/partNumbers";
import { TableScroll } from "../../components/TableScroll";
import { vocabQuery, type Bench, type MeasuredQuality, type RecordedCheck, type VocabToken } from "./edgeApi";

/** A loss or score to six significant figures, as the bench recorded it. */
export const figure = (value: number) => Number(value.toPrecision(6)).toString();

/** How the 32-bit loss compares with the run's record: an exact match where the bound is 0, else the difference and the bound. */
export function recordedComparison(check: RecordedCheck): string {
  if (check.difference === undefined || check.tolerance === undefined) return "not compared";
  if (check.tolerance === 0) return check.difference === 0
    ? "the same number exactly, as an exact match was required"
    : `a difference of ${figure(check.difference)} where an exact match was required`;
  return `a difference of ${figure(check.difference)}, ${check.within ? "within" : "outside"} the tolerance of ${figure(check.tolerance)}`;
}

export const UNAVAILABLE = "Not available: the held-back text this run trained against is no longer in the lab.";

function tokenText(id: number, vocab: VocabToken[] | undefined): string {
  const text = vocab?.[id]?.text;
  return text === undefined ? `#${id}` : text.replace(/\n/g, "⏎");
}

/** One greedy reply, token by token; `first` is the first position that differs from the 32-bit reply. */
export function Reply({ ids, first, vocab, label }: { ids: number[]; first: number | null | undefined; vocab?: VocabToken[]; label: string }) {
  return <ol className="edge-tokens" aria-label={label}>
    {ids.map((id, index) => <li key={index} className={index === first ? "edge-tokens__first-difference" : first != null && index > first ? "edge-tokens__after" : undefined}>
      {index === first && <span className="visually-hidden">First difference: </span>}{tokenText(id, vocab)}
    </li>)}
  </ol>;
}

/** `recordedVocab`: a recorded bench carries its run's vocabulary, since the run is not in this lab. */
export function VariantQuality({ bench, recordedVocab }: { bench: Bench; recordedVocab?: VocabToken[] }) {
  const run = bench.runs[0]!;
  const quality = bench.quality[run.run_id];
  const read = useQuery({ ...vocabQuery(run.run_id, run.step), enabled: !recordedVocab });
  const vocab = recordedVocab ? { data: recordedVocab, isError: false } : read;
  return <section className="edge-section" aria-labelledby="edge-quality-heading">
    <h2 id="edge-quality-heading">Quality by variant</h2>
    {!quality || "unavailable" in quality ? <p role="status">{quality && "unavailable" in quality ? quality.unavailable : UNAVAILABLE} The speed sections still stand.</p>
      : <Measured bench={bench} quality={quality} vocab={vocab.data} vocabMissing={vocab.isError} />}
  </section>;
}

function Measured({ bench, quality, vocab, vocabMissing }: { bench: Bench; quality: MeasuredQuality; vocab?: VocabToken[]; vocabMissing: boolean }) {
  const check = quality.recorded_check;
  const f32 = quality.variants.f32;
  return <>
    <p>Each variant was measured against the 32-bit model in its own process on the {bench.settings.quality_device === "cpu" ? "CPU" : bench.settings.quality_device}, on the same {formatCount(quality.windows.batches)} <GlossaryTerm term="Batch">batches</GlossaryTerm> of {formatCount(quality.windows.batch_size)} windows of {formatCount(quality.windows.context)} tokens from the run’s own held-back text: its <GlossaryTerm term="Held-back loss">held-back loss</GlossaryTerm> (lower is better), its <GlossaryTerm term="Top-token agreement">top-token agreement</GlossaryTerm> with the 32-bit model, and the largest difference in any next-token score (<GlossaryTerm term="Logit">logit</GlossaryTerm>). A difference in the fourth decimal place of one small model’s loss is one measurement and may not show in the replies, so the replies are below.</p>
    {check && (check.recorded_validation_loss === null
      ? <p className="edge-caption">{check.reason}</p>
      : <p className="edge-caption">The 32-bit loss, {f32?.held_back_loss === undefined ? "not measured" : figure(f32.held_back_loss)}, against the run’s own recorded validation loss at this step, {figure(check.recorded_validation_loss)}: {recordedComparison(check)} ({check.tolerance_basis}).</p>)}
    <TableScroll label="Quality by variant, table">
      <table className="data-table teaching-table">
        <caption>Quality by variant, against the 32-bit model on the same windows (measured)</caption>
        <thead><tr><th scope="col">Variant</th><th scope="col">Held-back loss</th><th scope="col">Top-token agreement</th><th scope="col">Largest score difference</th><th scope="col">Greedy reply</th></tr></thead>
        <tbody>{bench.variants.map(variant => {
          const row = quality.variants[variant.id];
          if (!row) return <tr key={variant.id}><th scope="row">{variant.label}</th><td colSpan={4}>{variant.reason ?? "Not measured."}</td></tr>;
          if (row.unavailable) return <tr key={variant.id}><th scope="row">{variant.label}</th><td colSpan={4}>{row.unavailable}</td></tr>;
          return <tr key={variant.id}>
            <th scope="row">{variant.label}</th>
            <td className="edge-figure">{row.held_back_loss === undefined ? "—" : figure(row.held_back_loss)}</td>
            <td className="edge-figure">{row.top_token_agreement === undefined ? "—" : `${figure(row.top_token_agreement)} (${formatCount(row.agreeing ?? 0)} of ${formatCount(row.positions ?? 0)})`}</td>
            <td className="edge-figure">{row.max_score_difference === undefined ? "—" : figure(row.max_score_difference)}</td>
            <td>{variant.id === "f32" ? "The reference" : row.first_difference == null ? "The same as 32-bit" : `First differs at token position ${partNumber(row.first_difference)} (from 0)`}</td>
          </tr>;
        })}</tbody>
      </table>
    </TableScroll>
    <h3>The greedy replies</h3>
    <p>Each variant continued the same prompt for {bench.settings.max_new_tokens} tokens, always taking the most likely token. {vocabMissing ? "The run’s tokeniser could not be read, so tokens are shown by their number." : "Each token is shown as the run’s tokeniser writes it; ⏎ is a new line."} The first token that differs from the 32-bit reply is outlined and named.</p>
    <ul className="edge-part" aria-label="Greedy replies">
      {bench.variants.map(variant => {
        const row = quality.variants[variant.id];
        if (!row?.greedy_ids) return null;
        return <li key={variant.id}>
          <p className="edge-label">{variant.label}: {variant.id === "f32" ? "the reference" : row.first_difference == null ? "the same as 32-bit" : `first differs at token position ${partNumber(row.first_difference)} (from 0)`}</p>
          <Reply ids={row.greedy_ids} first={variant.id === "f32" ? null : row.first_difference} vocab={vocab} label={`${variant.label}’s greedy reply`} />
        </li>;
      })}
    </ul>
  </>;
}
