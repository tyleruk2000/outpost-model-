/**
 * Embeddings: the chosen token's row of the token table, its position's row of the
 * position table, and their sum, lined up column for column; the tokens most like it;
 * and every token of the vocabulary on a 2-D map.
 */

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { BarList } from "../../components/BarList";
import { VisualReading } from "../../components/VisualReading";
import { formatCount } from "../../components/format";
import { Heatmap } from "../../components/Heatmap";
import { PythonForGpt, ReproduceThis, snippetPrompt } from "../../components/ReproduceThis";
import { ErrorState, Loading } from "../../components/StateViews";
import { exactText, visibleText } from "../../components/TokenStrip";
import { Panel, type StageProps } from "./Panel";
import { embeddingsQuery, NEIGHBOURS, neighboursQuery } from "./queries";
import { VocabMap } from "./VocabMap";

const STRIP_HEIGHT = 22;
const LARGEST = 3;

const signed = new Intl.NumberFormat("en-GB", { minimumFractionDigits: 3, maximumFractionDigits: 3, signDisplay: "negative" });

/** A component's value to three places, as the arithmetic is written. */
function three(value: number): string {
  return signed.format(value);
}

/** The indexes of the `n` components largest in size, largest first. */
export function largestComponents(vector: number[], n: number): number[] {
  return vector
    .map((value, index) => ({ value, index }))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
    .slice(0, n)
    .map((entry) => entry.index);
}

function describeLargest(vector: number[]): string {
  return `Largest: ${largestComponents(vector, LARGEST)
    .map((index) => `component ${index} (${three(vector[index] as number)})`)
    .join(", ")}.`;
}

export function EmbeddingsPanel({ inputs, position, result }: StageProps) {
  const embeddings = useQuery(embeddingsQuery(inputs));
  const token = result.tokens[position];
  const neighbours = useQuery({ ...neighboursQuery(inputs.runId, inputs.step, token?.id ?? 0), enabled: token !== undefined });
  const [hovered, setHovered] = useState<number | null>(null);
  const C = result.arch.n_embd;

  let vectors;
  let reading;
  if (embeddings.isPending) vectors = <Loading label="Looking up the embeddings" />;
  else if (embeddings.isError) vectors = <ErrorState error={embeddings.error} retry={() => void embeddings.refetch()} />;
  else if (!embeddings.data.embeddings || !token) vectors = <ErrorState error={new Error("The server did not send the embeddings.")} />;
  else {
    const { token: tokenRows, position: positionRows, sum: sumRows } = embeddings.data.embeddings;
    const tokenVector = tokenRows[position] ?? [];
    const positionVector = positionRows?.[position] ?? [];
    const sumVector = sumRows?.[position] ?? tokenVector;
    // One scale for all three strips, so the same colour means the same number in each.
    const size = Math.max(...[...tokenVector, ...positionVector, ...sumVector].map(Math.abs), 1e-6);
    const domain: [number, number] = [-size, size];
    const column = hovered ?? largestComponents(sumVector, 1)[0] ?? 0;
    if (tokenVector.length && (positionRows === null || (positionVector.length && sumRows?.[position]?.length))) reading = <VisualReading
      what="A token ID is an address in a saved table. Looking up its row supplies numbers the network can calculate with; the ID itself is not a meaning or a quantity."
      how={positionRows === null
        ? `This strip is the selected token row. Each square is one coordinate; blue is negative and red positive on the displayed scale from ${-size} to ${size}.`
        : `Each square is one coordinate. All three strips share the displayed signed scale from ${-size} to ${size}: blue is negative and red positive. Corresponding columns are added, not joined.`}
      why={positionRows === null
        ? "The first block needs numerical input. Here the token row supplies that input directly, without a learned position-row addition."
        : "The token row supplies a learned starting representation and the position row supplies information about where this occurrence sits. Their sum enters the first transformer block."}
      notice={positionRows === null ? `Coordinate ${column}: ${three(tokenVector[column] ?? 0)} from the saved token row.`
        : `Coordinate ${column}: ${three(tokenVector[column] ?? 0)} + ${three(positionVector[column] ?? 0)} = ${three(sumVector[column] ?? 0)} (display rounded to three places).`}
      source={`Selected model ${inputs.runId}, saved step ${inputs.step}; input position ${position}, token ID ${token.id}.`}
      limits="Training changes these saved rows. Looking them up during inference leaves the weights unchanged. Coordinates have no predefined labels such as animal or colour; a large value is not automatically useful."
    />;
    const strip = (name: string, vector: number[], compact = true) => (
      <div className="embedding-strip">
        <p className="embedding-strip__name">{name}</p>
        <Heatmap
          values={[vector]}
          rowLabels={[name]}
          colLabels={vector.map((_, index) => `component ${index}`)}
          scale="diverging"
          domain={domain}
          rowHeight={STRIP_HEIGHT}
          strongest={0}
          drawLabels={false}
          compact={compact}
          label={name}
          selected={{ col: column }}
          onHover={(cell) => setHovered(cell ? cell.col : null)}
          formatValue={three}
          note={<span>{describeLargest(vector)}</span>}
        />
      </div>
    );
    vectors = positionRows === null ? (
      <div className="embedding-sum">
        <p className="explore-panel__text">
          Token id <span className="num">{token.id}</span> <code>{exactText(token.text)}</code>: its row of the token table, <span className="num">{C}</span> numbers.
        </p>
        <p className="note">
          This model has no learned position table, so nothing is added for where the token stands: the token's row is what enters the first layer. Such a model
          learns order some other way, or not at all.
        </p>
        {strip("Token embedding", tokenVector, false)}
      </div>
    ) : (
      <div className="embedding-sum">
        <p className="explore-panel__text">
          Token id <span className="num">{token.id}</span> <code>{exactText(token.text)}</code> at position <span className="num">{position}</span>: its row of the
          token table plus row <span className="num">{position}</span> of the position table, <span className="num">{C}</span> numbers each, added one by one. The
          sum is what enters block 0, the first.
        </p>
        {strip("Token embedding", tokenVector)}
        <p className="embedding-sum__op" aria-hidden="true">
          +
        </p>
        {strip(`Position ${position} embedding`, positionVector)}
        <p className="embedding-sum__op" aria-hidden="true">
          =
        </p>
        {strip("Sum: the residual stream's start", sumVector, false)}
        <p className="embedding-sum__arithmetic" aria-live="polite">
          Component <span className="num">{column}</span>: <span className="num">{three(tokenVector[column] ?? 0)}</span> +{" "}
          <span className="num">{three(positionVector[column] ?? 0)}</span> = <span className="num">{three(sumVector[column] ?? 0)}</span>
          {hovered === null ? " (the largest; hover over a strip to read another)" : ""}
        </p>
      </div>
    );
  }

  let similar;
  if (!token) similar = null;
  else if (neighbours.isPending) similar = <Loading label="Finding the nearest tokens" />;
  else if (neighbours.isError) similar = <ErrorState error={neighbours.error} retry={() => void neighbours.refetch()} />;
  else
    similar = (
      <BarList
        items={neighbours.data.map((neighbour) => ({ key: neighbour.id, label: visibleText(neighbour.text) || "∅", value: neighbour.similarity }))}
        label={`The ${NEIGHBOURS} tokens most like ${exactText(token.text)}`}
        max={1}
        format={three}
        empty="No other tokens to compare with."
      />
    );

  return (
    <Panel
      section="embeddings"
      title="Embeddings"
      lede={`Each token id becomes a vector of ${formatCount(C)} numbers: its row of the token table. The vectors are only numbers; what they mean is whatever training made useful.`}
      topics={["embeddings", "position"]}
    >
      {reading}
      {vectors}
      {result.arch.kind === "gpt" ? <ReproduceThis name="embeddings" request={snippetPrompt(inputs, result.tokens, { position })} /> : <PythonForGpt />}
      <div className="explore-two">
        <div className="explore-two__part">
          <h3 className="explore-panel__subtitle">Nearest neighbours{token ? <> of <code>{exactText(token.text)}</code></> : null}</h3>
          <p className="explore-panel__note">Cosine similarity of rows of the token table: 1 is the same direction, 0 perpendicular, −1 opposite. This compares numerical directions, not certainty that two tokens mean the same thing.</p>
          {similar}
          {result.arch.kind === "gpt" ? <ReproduceThis name="neighbours" request={snippetPrompt(inputs, result.tokens, { position })} /> : null}
        </div>
        <div className="explore-two__part">
          <h3 className="explore-panel__subtitle">The vocabulary map</h3>
          <VocabMap runId={inputs.runId} step={inputs.step} tokens={result.tokens} position={position} />
          {result.arch.kind === "gpt" ? <ReproduceThis name="vocab_map" request={snippetPrompt(inputs, result.tokens, { position })} /> : null}
        </div>
      </div>
    </Panel>
  );
}
