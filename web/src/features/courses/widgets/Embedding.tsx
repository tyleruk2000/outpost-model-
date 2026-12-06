/**
 * A token's row of the embedding table in the person's own model: type some text, it is
 * cut with the newest run's tokeniser (`POST /api/runs/{id}/encode`), choose one of its
 * tokens, and the lab reads that ID's row (`POST /api/inspect` with `embeddings`, the
 * token part) and the tokens whose rows point most nearly the same way
 * (`POST /api/runs/{id}/neighbours`, cosine similarity), from the run's latest saved step.
 */
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import type { RunInfo } from "../../../api/types";
import { Explained } from "../../../components/ControlHelp";
import { partNumber } from "../../../components/partNumbers";
import { ErrorState, Loading } from "../../../components/StateViews";
import { allTokens, embeddingRows, nearest } from "../labData";
import { savedAt, shownToken } from "./Odds";

/** How many numbers of a row are drawn: all of a Tiny model's; a wider model's are cut, and the caption says so. */
export const ROW_SHOWN = 64;
const NEIGHBOURS = 5;

/** A component's colour step, −4 to 4, against the largest size in its row. */
export function shade(value: number, largest: number): number {
  if (!(largest > 0)) return 0;
  const step = Math.round((value / largest) * 4);
  return Math.max(-4, Math.min(4, step));
}

/** A value to `digits` decimals with a true minus sign; one that rounds to 0 is written 0, never −0. */
const signed = (value: number, digits = 2) => {
  const text = value.toFixed(digits);
  return Number(text) === 0 ? (0).toFixed(digits) : text.replace("-", "−");
};

export function EmbeddingWidget({ run, text: start }: { run: RunInfo; text: string }) {
  const [text, setText] = useState(start);
  const [settled, setSettled] = useState(start);
  const [chosen, setChosen] = useState(0);
  useEffect(() => {
    const timer = window.setTimeout(() => { setSettled(text); setChosen(0); }, 300);
    return () => window.clearTimeout(timer);
  }, [text]);
  const tokens = useQuery({
    queryKey: ["courses", "embedding", "tokens", run.id, run.step, settled] as const,
    queryFn: ({ signal }) => allTokens(run, settled, signal),
    enabled: settled.trim() !== "",
    staleTime: Infinity,
    retry: false,
    placeholderData: keepPreviousData,
  });
  const pieces = tokens.data?.tokens.slice(0, 12) ?? [];
  const token = pieces[Math.min(chosen, pieces.length - 1)];
  return <figure className="course-widget course-embedding">
    <Explained id="courses.embedding.text">
      {control => <label className="field">
        <span className="field__label">Text to look up</span>
        <input {...control} className="field__input" type="text" maxLength={40} autoComplete="off" spellCheck={false}
          value={text} onChange={event => setText(event.target.value)} />
      </label>}
    </Explained>
    {settled.trim() === "" ? <p className="course-widget__note">Type a word to see its row.</p>
      : tokens.isPending ? <Loading label="Cutting it with your run's tokeniser" />
      : tokens.isError ? <ErrorState error={tokens.error} retry={() => void tokens.refetch()} />
      : <>
        {pieces.length > 1 && <div className="course-embedding__pieces" role="group" aria-label="Its tokens: choose one">
          {pieces.map((piece, index) => <button key={index} type="button" className="button button--small" data-no-explain="selection"
            aria-pressed={piece === token} onClick={() => setChosen(index)}>{shownToken(piece.text)} <span className="num">{piece.id}</span></button>)}
        </div>}
        {token && <Row run={run} id={token.id} text={token.text} />}
      </>}
  </figure>;
}

function Row({ run, id, text }: { run: RunInfo; id: number; text: string }) {
  const row = useQuery({
    queryKey: ["courses", "embedding", "row", run.id, run.step, id] as const,
    queryFn: ({ signal }) => embeddingRows(run, [id], signal),
    staleTime: Infinity,
    retry: false,
  });
  const near = useQuery({
    queryKey: ["courses", "embedding", "near", run.id, run.step, id] as const,
    queryFn: ({ signal }) => nearest(run, id, NEIGHBOURS, signal),
    staleTime: Infinity,
    retry: false,
  });
  if (row.isPending) return <Loading label="Reading its row from your model" />;
  if (row.isError) return <ErrorState error={row.error} retry={() => void row.refetch()} />;
  const numbers = row.data.embeddings?.token[0] ?? [];
  const shown = numbers.slice(0, ROW_SHOWN);
  const largest = Math.max(0, ...numbers.map(Math.abs));
  return <>
    <p className="course-embedding__title">Token {shownToken(text)}, ID <span className="num">{id}</span>: row <span className="num">{id}</span> of the table, <span className="num">{numbers.length}</span> numbers.</p>
    <ol className="course-embedding__row" aria-label={`The ${numbers.length} numbers of row ${id}`}>
      {shown.map((value, index) => <li key={index} className="course-embedding__cell num" data-shade={shade(value, largest)} title={`Component ${partNumber(index)}: ${signed(value, 4)}`}>{signed(value)}</li>)}
    </ol>
    <p className="course-widget__note">Each cell is one learned number; colour shows its sign and size (blue below 0, red above, against the largest in the row, {signed(largest)}).
      {numbers.length > shown.length ? ` The first ${shown.length} of ${numbers.length} are drawn.` : ""}</p>
    {near.isPending ? <Loading label="Finding its nearest rows" /> : near.isError ? <ErrorState error={near.error} retry={() => void near.refetch()} />
      : <div className="course-embedding__near">
        <p className="course-embedding__near-title">The {near.data.length} rows that point most nearly the same way (cosine similarity, 1 is the same direction):</p>
        <ol className="course-embedding__near-list">
          {near.data.map(item => <li key={item.id}><span className="course-token">{shownToken(item.text)}</span> <span className="num">ID {item.id}</span> <span className="num">{signed(item.similarity, 3)}</span></li>)}
        </ol>
      </div>}
    <p className="course-feedback__source">{savedAt(run)}</p>
  </>;
}
