/**
 * Layers: how big the residual stream is after each stage, and the logit lens (the
 * model's top guesses had it stopped after each block), with the final answer traced
 * back through the stages so it shows where the answer forms.
 */

import { useQuery } from "@tanstack/react-query";
import type { Candidate, InspectLayers, Token } from "../../api/types";
import { BarList } from "../../components/BarList";
import { ReproduceThis, snippetPrompt } from "../../components/ReproduceThis";
import { formatRatio } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { exactText, spokenText, visibleText } from "../../components/TokenStrip";
import { formatCount } from "../../components/format";
import { answerForms, stageLabel } from "./lens";
import { formatPercent } from "./odds";
import { Panel, type StageProps } from "./Panel";
import { layersQuery } from "./queries";

/** Where the final answer forms, in a sentence. */
export function AnswerSentence({ chosen, answer: traced }: { chosen: Token | undefined; answer: InspectLayers["answer"] }) {
  const answer = traced.token;
  const stages = traced.trace;
  if (!answer) return <>No guesses to trace.</>;
  const finalProb = stages[stages.length - 1]?.prob ?? 0;
  const forms = answerForms(stages);
  const last = stages.length - 1;
  return (
    <>
      The model's answer after {chosen ? <code>{exactText(chosen.text)}</code> : "the chosen token"} is <code>{spokenText(answer.text)}</code>, at {formatPercent(finalProb)}.{" "}
      {forms === null
        ? null
        : forms === 0
          ? "It is already the top guess straight after the embeddings, and stays there."
          : forms === last
            ? "It becomes the top guess only after the last block."
            : `It is the top guess from ${stageLabel(forms)} onwards.`}
    </>
  );
}

/** The logit lens at one token: the top guesses after each stage, and the final answer's rank and probability at each. */
export function LensTable({ lens, answer: traced, vocabSize }: { lens: Candidate[][]; answer: InspectLayers["answer"]; vocabSize: number }) {
  const answer = traced.token;
  const stages = traced.trace;
  const last = lens.length - 1;
  return (
    <div className="table-scroll">
      <table className="data-table lens-table">
        <caption className="visually-hidden">The logit lens: the top five guesses for the next token after each stage</caption>
        <thead>
          <tr>
            <th scope="col">Stage</th>
            <th scope="col">Top 5 guesses</th>
            <th scope="col" className="data-table__num">
              Answer's rank
            </th>
            <th scope="col" className="data-table__num">
              Its probability
            </th>
          </tr>
        </thead>
        <tbody>
          {lens.map((guesses, stage) => {
            const trace = stages[stage];
            return (
              <tr key={stage} className={stage === last ? "lens-table__final" : undefined}>
                <th scope="row">
                  {stageLabel(stage)}
                  {stage === last ? <span className="lens-table__tag"> (the model's output)</span> : null}
                </th>
                <td>
                  <ol className="lens-table__guesses">
                    {guesses.map((guess) => (
                      <li key={guess.id} className={guess.id === answer?.id ? "lens-guess lens-guess--answer" : "lens-guess"}>
                        <span className="lens-guess__text">{visibleText(guess.text) || "∅"}</span> <span className="lens-guess__prob">{formatPercent(guess.prob)}</span>
                        {guess.id === answer?.id ? <span className="visually-hidden"> (the final answer)</span> : null}
                      </li>
                    ))}
                  </ol>
                </td>
                <td className="data-table__num">{trace ? `${formatCount(trace.rank)} of ${formatCount(vocabSize)}` : "–"}</td>
                <td className="data-table__num">{trace ? formatPercent(trace.prob) : "–"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function LayersPanel({ inputs, position, result }: StageProps) {
  const query = useQuery(layersQuery(inputs, position));
  const chosen = result.tokens[position];

  let content;
  if (query.isPending) content = <Loading label="Following the residual stream" />;
  else if (query.isError) content = <ErrorState error={query.error} retry={() => void query.refetch()} />;
  else if (!query.data.layers) content = <ErrorState error={new Error("The server did not send the layers.")} />;
  else {
    const { resid_norm: norms, lens, answer: traced } = query.data.layers;
    const answer = traced.token;
    const stages = traced.trace;
    content = (
      <>
        <div className="explore-two">
          <div className="explore-two__part">
            <h3 className="explore-panel__subtitle">Size of the residual stream</h3>
            <p className="explore-panel__note">Its length (norm) at the chosen token, and the average over the prompt's tokens.</p>
            <BarList
              items={norms.map((row, stage) => ({
                key: stage,
                label: stageLabel(stage),
                value: row[position] ?? 0,
                compare: row.length > 0 ? row.reduce((sum, value) => sum + value, 0) / row.length : 0,
              }))}
              label="Size of the residual stream after each stage"
              format={formatRatio}
              valueName="The chosen token"
              compareName="Average over the prompt"
            />
          </div>
          <div className="explore-two__part">
            <h3 className="explore-panel__subtitle">Where the answer forms</h3>
            <p className="explore-panel__text" aria-live="polite">
              <AnswerSentence chosen={chosen} answer={traced} />
            </p>
            <BarList
              items={stages.map((stage, index) => ({ key: index, label: stageLabel(index), value: stage.prob }))}
              label={`The probability of ${exactText(answer.text)} at each stage`}
              max={1}
              format={formatPercent}
            />
          </div>
        </div>
        <LensTable lens={lens} answer={traced} vocabSize={result.arch.vocab_size} />
      </>
    );
  }

  return (
    <Panel
      section="layers"
      title="Layers"
      lede="What each block adds to the residual stream, and what the model would guess if it stopped after it: the final norm and unembedding applied part-way through."
      topics={["residual_stream", "logit_lens"]}
    >
      {content}
      <ReproduceThis name="logit_lens" request={snippetPrompt(inputs, result.tokens, { position })} />
    </Panel>
  );
}
