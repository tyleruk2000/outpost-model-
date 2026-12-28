/**
 * Section 3 of "Swap one activation": is this pair usable? Every check the server ran
 * (`server/modellab/interventions/pairs.py`), with its outcome as a word and a symbol, its
 * message and numbers in the server's own words, both prompts as the model's tokeniser cut
 * them with the changed positions outlined, and the two margins the "told apart" check
 * compares. Nothing here is worked out in the page.
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { TableScroll } from "../../components/TableScroll";
import { TokenStrip, type TokenMark } from "../../components/TokenStrip";
import type { Check, CheckReply, PromptTokens } from "./interventionsApi";
import { signed, three } from "./sentences";

export const CHECK_NAMES: Record<string, string> = {
  same_length: "Same length",
  within_limit: "Within the limit",
  something_changed: "Something changed",
  one_fact: "One fact",
  two_answers: "Two answers",
  clean_right: "The model gets the clean prompt right",
  told_apart: "The two answers are told apart",
  corrupted_prefers: "The corrupted run prefers its own answer",
  unknown_token: "Tokens the model knows",
};

const OUTCOMES: Record<string, { word: string; symbol: string }> = {
  passed: { word: "Passed", symbol: "✓" },
  failed: { word: "Failed", symbol: "✗" },
  caution: { word: "Caution", symbol: "!" },
  not_run: { word: "Not checked", symbol: "–" },
};

const outcome = (check: Check) => OUTCOMES[check.outcome] ?? { word: check.outcome, symbol: "?" };

function Strip({ title, tokens, changed }: { title: string; tokens: PromptTokens; changed: number[] }) {
  const marks: Record<number, TokenMark> = Object.fromEntries(changed.filter(position => position < tokens.ids.length).map(position => [position, "changed"]));
  return <div className="intervene-strip">
    <p className="intervene-caption">{title}: {tokens.ids.length} tokens{changed.length ? `, changed at ${changed.length === 1 ? "position" : "positions"} ${changed.join(", ")} (outlined)` : ""}</p>
    <TokenStrip tokens={tokens.ids.map((id, index) => ({ id, text: tokens.pieces[index] ?? "" }))} marks={marks} label={`${title} prompt’s tokens`} />
  </div>;
}

/** The checks' reply: the strips, the margins, every check, and what the person can do next. */
export function PairChecks({ reply }: { reply: CheckReply }) {
  const changed = reply.prompts.changed ?? [];
  const failed = reply.checks.filter(check => check.outcome === "failed");
  const lengths = reply.checks.find(check => check.name === "same_length");
  const first = typeof lengths?.numbers.first_difference === "number" ? lengths.numbers.first_difference : null;
  const toldApart = reply.checks.find(check => check.name === "told_apart");
  return <div className="intervene-part">
    <Strip title="Clean" tokens={reply.prompts.clean} changed={changed} />
    {reply.prompts.corrupted && <Strip title="Corrupted" tokens={reply.prompts.corrupted} changed={changed} />}
    {first !== null && <p>The two prompts first differ at position {first}.</p>}
    {reply.answers && <p>Answers: clean “{reply.answers.pieces[0]}”{reply.answers.chosen_by_model[0] ? " (chosen by the model)" : ""}, corrupted “{reply.answers.pieces[1]}”{reply.answers.chosen_by_model[1] ? " (chosen by the model)" : ""}. An empty answer box means the model’s top token after that prompt.</p>}
    {reply.margins && <p>
      The <GlossaryTerm term="Logit difference">margin</GlossaryTerm> is the clean answer’s score minus the corrupted answer’s score at the last position. Clean run: <strong className="intervene-num">{signed(reply.margins.clean)}</strong>. Corrupted run: <strong className="intervene-num">{signed(reply.margins.corrupted)}</strong>. Gap: <strong className="intervene-num">{three(reply.margins.gap)}</strong>, against a threshold of {String(toldApart?.numbers.threshold ?? 1)}. {toldApart?.explanation}
    </p>}
    <TableScroll label="Every check of this pair">
      <table className="data-table teaching-table">
        <caption>Every check of this pair, in the order the server ran them</caption>
        <thead><tr><th scope="col">Check</th><th scope="col">Outcome</th><th scope="col">What the server found</th></tr></thead>
        <tbody>{reply.checks.map(check => <tr key={check.name} data-outcome={check.outcome}>
          <th scope="row">{CHECK_NAMES[check.name] ?? check.name}</th>
          <td className="intervene-outcome"><span aria-hidden="true">{outcome(check).symbol} </span>{outcome(check).word}</td>
          <td>{check.message}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    {reply.usable
      ? <p role="status">The pair is usable: every check passed{reply.checks.some(check => check.outcome === "caution") ? ", with the cautions above" : ""}.</p>
      : <p role="alert">No map is drawn for this pair. {failed.length === 1 ? "This check failed" : `These ${failed.length} checks failed`}: {failed.map(check => CHECK_NAMES[check.name] ?? check.name).join("; ")}. Change the prompts or the answers as the table says, then check again.</p>}
  </div>;
}
