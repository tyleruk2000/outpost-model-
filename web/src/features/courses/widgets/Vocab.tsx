/**
 * Look up a token ID in the person's own tokeniser: its whole vocabulary
 * (`GET /api/tokenisers/{id}/vocab`, every token in ID order) and, for a byte-pair
 * tokeniser, the joins it learned (`GET /api/tokenisers/{id}/merges`), so an ID from 256
 * shows the two pieces it was made of and when fitting learned it.
 */
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import type { TokeniserInfo } from "../../../api/types";
import { Explained } from "../../../components/ControlHelp";
import { ErrorState, Loading } from "../../../components/StateViews";
import { mergesQuery, vocabQuery } from "../../../api/tokeniserQueries";
import { TOKENISER_TYPES } from "../labData";
import { shownToken } from "./Odds";

/** `notRuns`: the tokeniser is the lesson's own and the newest run reads another, so the caption says so. */
export function VocabWidget({ tokeniser, start, notRuns = false }: { tokeniser: TokeniserInfo; start: number; notRuns?: boolean }) {
  const vocab = useQuery(vocabQuery(tokeniser.id));
  const merges = useQuery({ ...mergesQuery(tokeniser.id), enabled: tokeniser.type === "bpe" });
  const [typed, setTyped] = useState(String(start));
  if (vocab.isPending || (tokeniser.type === "bpe" && merges.isPending)) return <Loading label="Reading your tokeniser's vocabulary" />;
  if (vocab.isError) return <ErrorState error={vocab.error} retry={() => void vocab.refetch()} />;
  if (merges.isError) return <ErrorState error={merges.error} retry={() => void merges.refetch()} />;
  const size = vocab.data.length;
  const id = /^\s*\d+\s*$/.test(typed) ? Number(typed) : null;
  const token = id === null ? undefined : vocab.data[id];
  const join = id === null ? undefined : merges.data?.find(merge => merge.new.id === id);
  return <figure className="course-widget course-vocab">
    <Explained id="courses.vocab.id">
      {control => <label className="field">
        <span className="field__label">Token ID to look up</span>
        <input {...control} className="field__input course-vocab__input" type="text" inputMode="numeric" autoComplete="off" spellCheck={false}
          maxLength={7} value={typed} onChange={event => setTyped(event.target.value)} />
      </label>}
    </Explained>
    <p className="course-vocab__answer" role="status">
      {id === null ? "Type a whole number, such as 97."
        : token ? <>ID <span className="num">{id}</span> is <span className="course-token course-vocab__piece">{shownToken(token.text)}</span>
          {tokeniser.type === "bpe" ? id < 256 ? ", a single byte." : join ? <>, join number <span className="num">{join.index + 1}</span> that fitting learned: {shownToken(join.left.text)} + {shownToken(join.right.text)}, side by side <span className="num">{join.count.toLocaleString("en-GB")}</span> times in the text when it was chosen.</> : "." : "."}</>
        : <>Your tokeniser has no ID <span className="num">{id.toLocaleString("en-GB")}</span>: its IDs run from 0 to <span className="num">{(size - 1).toLocaleString("en-GB")}</span>.</>}
    </p>
    <figcaption>Read from your {TOKENISER_TYPES[tokeniser.type] ?? tokeniser.type} tokeniser, with a vocabulary of {size.toLocaleString("en-GB")}. <Link to={`/tokenisers/${tokeniser.id}`}>Open it</Link> to see every entry.
      {notRuns ? " It is the tokeniser you made in this course. Your newest run reads a different tokeniser, so its IDs name other tokens." : ""}</figcaption>
  </figure>;
}
