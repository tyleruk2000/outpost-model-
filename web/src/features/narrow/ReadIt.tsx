/**
 * Section 9: read it. Type a word and ask every arm of a trained run what it would offer
 * (`POST /api/narrow/runs/{id}/answer`; nothing is kept), with the three words the beam kept for
 * each GPT held to the list and their summed log-probabilities; then where the code is and the
 * Terminal commands that run the same checks offline.
 */
import { useMutation } from "@tanstack/react-query";
import { useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { answerWord, type Overview, type RunRecord } from "./narrowApi";
import { armName } from "./narrowWords";
import { Refusal, useFocusOn } from "./parts";

export function ReadItSection({ overview, run }: { overview: Overview; run: RunRecord | null }) {
  const [word, setWord] = useState("vattery");
  const ask = useMutation({ mutationFn: ({ id, typed }: { id: string; typed: string }) => answerWord(id, typed) });
  const focus = useFocusOn(ask.data ?? ask.error);
  const trained = run ? Object.keys(run.trained).length > 0 : false;
  const result = ask.data;
  return <div className="nm-stack">
    <p>Ask a trained run to correct one word. The GPT held to the list writes one letter at a time and may write only letters that keep a listed word (or nothing) possible; a <GlossaryTerm term="Beam">beam</GlossaryTerm> of 3 keeps the three likeliest so far. Free, it writes whatever it likes until the full stop.</p>
    {!run || !trained ? <Empty title="No trained run" hint="Train a run in Train the GPT; a seed that has finished can answer." />
      : <>
        <form className="nm-fields" onSubmit={event => { event.preventDefault(); ask.mutate({ id: run.id, typed: word }); }}>
          <Explained id="narrow.read.word">
            {control => <label><span>A typed word</span>
              <input {...control} type="text" maxLength={overview.limits.max_typed} autoComplete="off" spellCheck={false} value={word} onChange={event => setWord(event.target.value)} /></label>}
          </Explained>
          <div className="nm-actions">
            <Explained action="narrow.read.answer">
              {control => <button type="submit" className="button button--primary" {...control} disabled={ask.isPending || !word.trim()}>{ask.isPending ? "Asking…" : "Correct it"}</button>}
            </Explained>
          </div>
        </form>
        {ask.error ? <Refusal ref={focus} error={ask.error} /> : null}
        {result && <div className="nm-stack" ref={focus} tabIndex={-1} aria-label={`Each arm's offer for ${result.word}`}>
          <p>{result.triggers ? `“${result.word}” is in ${result.count === 0 ? "no passage" : "one passage"}, so the box would ask about it.`
            : `“${result.word}” would not be asked about: it is ${result.word.length < 3 ? "shorter than 3 letters" : `in ${result.count} passages`}.`}</p>
          {result.triggers && <TableScroll label={`Each arm's offer for ${result.word}`}>
            <table className="data-table teaching-table">
              <caption>Each arm’s offer for “{result.word}” (“nothing” when none)</caption>
              <thead><tr><th scope="col">Arm</th><th scope="col">Offer</th><th scope="col">The beam’s three, with summed log-probability</th></tr></thead>
              <tbody>{Object.entries(result.offers).map(([arm, offer]) => <tr key={arm}><th scope="row">{armName(arm)}</th><td>{offer ?? "nothing"}</td>
                <td>{result.beams[arm]?.map(([kept, score]) => `${kept === "" ? "(nothing)" : kept} ${score.toFixed(2)}`).join("; ") ?? ""}</td></tr>)}</tbody>
            </table>
          </TableScroll>}
        </div>}
      </>}
    <div className="nm-part">
      <h3>The code, and the same checks in Terminal</h3>
      <ul>
        <li><code>server/modellab/narrow/rule.py</code>: the rule and the prefix index.</li>
        <li><code>server/modellab/narrow/counted.py</code>: the counted corrector and the three-letter completer.</li>
        <li><code>server/modellab/narrow/train.py</code> and <code>answer.py</code>: training the GPT, and its answers held to the list and free.</li>
        <li><code>server/modellab/narrow/evaluate.py</code> and <code>scoring.py</code>: how each arm is scored and compared with the rule.</li>
        <li><code>server/modellab/narrow/reference.py</code>: the prompted local chat model’s fixed prompt and its measurement on the development slips.</li>
        <li>The guide, <code>docs/concepts/narrow-models.md</code>: every figure of the read and the reference measurement, with what each rests on.</li>
      </ul>
      <pre className="nm-quote">{"cd server\nuv run --offline pytest -q tests/test_narrow_core.py tests/test_narrow_final_record.py"}</pre>
      <p className="nm-caption">The second file recomputes every figure of the recorded read from what each arm offered on each item, kept on the server only.</p>
    </div>
  </div>;
}
