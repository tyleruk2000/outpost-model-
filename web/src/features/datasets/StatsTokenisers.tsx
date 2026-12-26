/**
 * Statistics, connected to the next step: what a tokeniser made from this dataset does
 * with the counts above. Every number here is measured: the distinct characters are the
 * dataset's own count, the vocabulary size is the saved tokeniser's, and the pieces are
 * what the lab's `/encode` returned for each word.
 */

import { useQueries, useQuery } from "@tanstack/react-query";
import { useId } from "react";
import { Link } from "react-router";
import type { DatasetInfo, DatasetStats, TokeniserInfo } from "../../api/types";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ErrorState, Loading } from "../../components/StateViews";
import { TokenStrip } from "../../components/TokenStrip";
import { shortId } from "../../components/recordNames";
import { encodeQuery, tokenisersQuery, vocabQuery } from "../../api/tokeniserQueries";

/** How many of the commonest words are cut into pieces: enough to compare, few enough to read. */
const WORDS_SHOWN = 10;

/** Enough of a character vocabulary to see what it holds; prose rarely needs more. */
const CHARACTERS_SHOWN = 200;

function CharacterVocabulary({ stats, tokeniser }: { stats: DatasetStats; tokeniser: TokeniserInfo }) {
  const vocabulary = useQuery(vocabQuery(tokeniser.id));
  // `tokenisers/char.py`: one id per distinct character of the training text, plus id 0
  // for any character it never saw.
  const known = tokeniser.vocab_size - 1;
  const counted = stats.distinct_chars;
  // Only the two totals are compared: equal totals need not be the same characters, and
  // a difference gives a lower bound, never which characters differ.
  const relation = known === counted
    ? "The two totals match: the training text the tokeniser read holds as many distinct characters as these counts."
    : known < counted
      ? `The training text the tokeniser read holds ${formatCount(counted - known)} fewer distinct characters than these counts, so at least ${formatCount(counted - known)} of the characters counted here have no id of their own and become the unknown token.`
      : `The training text the tokeniser read holds ${formatCount(known - counted)} more distinct ${known - counted === 1 ? "character" : "characters"} than these counts.`;
  const shown = vocabulary.data?.slice(0, CHARACTERS_SHOWN);
  return <div className="counts-to-tokeniser__part">
    <h4>Characters</h4>
    <p className="counts-to-tokeniser__sum">
      <span><span className="num">{formatCount(counted)}</span> distinct characters</span>
      <span aria-hidden="true">→</span>
      <span><span className="num">{formatCount(tokeniser.vocab_size)}</span> ids in character tokeniser <Link to={`/tokenisers/${encodeURIComponent(tokeniser.id)}`}>{shortId(tokeniser.id, "tokeniser")}</Link></span>
    </p>
    <p className="section__note">
      A character tokeniser gives each distinct character of the training text one id, and keeps one more
      id for any character it never saw: {formatCount(known)} + 1 = {formatCount(tokeniser.vocab_size)}. {relation}
    </p>
    {vocabulary.isPending ? <Loading label="Loading the vocabulary" /> : null}
    {vocabulary.isError ? <ErrorState error={vocabulary.error} retry={() => void vocabulary.refetch()} /> : null}
    {shown ? <>
      <TokenStrip tokens={shown} label="The character tokeniser's vocabulary" />
      <p className="section__note">
        {shown.length < vocabulary.data!.length ? `The first ${formatCount(shown.length)} of its ${formatCount(vocabulary.data!.length)} ids` : "Its whole vocabulary"}:
        each character above its id, with id 0 for the unknown token.
      </p>
    </> : null}
  </div>;
}

function WordPieces({ stats, tokeniser }: { stats: DatasetStats; tokeniser: TokeniserInfo }) {
  const words = stats.top_words.slice(0, WORDS_SHOWN);
  // A word in running text follows a space, and byte-pair reads each space with the
  // word after it (`tokenisers/bpe.py` CHUNK_PATTERN), so that is the form encoded.
  const encodings = useQueries({ queries: words.map(([word]) => encodeQuery(tokeniser.id, " " + word)) });
  const failed = encodings.find(query => query.isError);
  const done = encodings.every(query => query.data);
  const single = encodings.filter(query => query.data?.tokens.length === 1).length;
  const label = `The commonest words cut by byte-pair tokeniser ${shortId(tokeniser.id, "tokeniser")}`;
  return <div className="counts-to-tokeniser__part">
    <h4>Words</h4>
    <p className="section__note">
      Byte-pair tokeniser <Link to={`/tokenisers/${encodeURIComponent(tokeniser.id)}`}>{shortId(tokeniser.id, "tokeniser")}</Link>{" "}
      has {formatCount(tokeniser.vocab_size)} ids. It was trained on this dataset: again and again, it joined the pair of
      neighbouring tokens seen most often in the training text it read. Below, each of the {formatCount(words.length)} commonest
      words above is cut by it as it appears after a space, in lower case, so its first token starts with a space.
    </p>
    {words.length === 0 ? <p className="section__note">There are no counted words to cut.</p> : <>
      {failed ? <ErrorState error={failed.error} retry={() => { for (const query of encodings) if (query.isError) void query.refetch(); }} /> : null}
      <ol className="counts-to-tokeniser__words" aria-label={label}>
        {words.map(([word, count], index) => {
          const query = encodings[index]!;
          const tokens = query.data?.tokens;
          return <li key={word}>
            <span className="counts-to-tokeniser__word">{word}</span>
            <span className="counts-to-tokeniser__count num">{formatCount(count)}×</span>
            <span className="counts-to-tokeniser__pieces">
              {tokens ? <><TokenStrip tokens={tokens} label={`Tokens of ${word}`} />
                <span className="counts-to-tokeniser__tally">{tokens.length} {tokens.length === 1 ? "token" : "tokens"}</span></> :
                query.isError ? "Not cut" : <Loading label={`Cutting ${word}`} />}
            </span>
          </li>;
        })}
      </ol>
      {done ? <p className="section__note">{formatCount(single)} of these {formatCount(words.length)} commonest words {single === 1 ? "is" : "are"} a single token.</p> : null}
    </>}
  </div>;
}

export function CountsToTokeniser({ dataset, stats }: { dataset: DatasetInfo; stats: DatasetStats }) {
  const titleId = useId();
  const list = useQuery(tokenisersQuery);
  const made = (list.data ?? []).filter(item => item.dataset_id === dataset.id && item.status === "ready");
  // The list is newest first, so each is the newest of its kind.
  const characters = made.find(item => item.type === "char");
  const bytePair = made.find(item => item.type === "bpe");
  return <section className="section counts-to-tokeniser" aria-labelledby={titleId}>
    <h3 id={titleId} className="section__title">From these counts to a tokeniser</h3>
    <p className="section__note">
      A <GlossaryTerm term="Tokeniser">tokeniser</GlossaryTerm> cuts text into the tokens a model reads, and
      its <GlossaryTerm term="Vocabulary">vocabulary</GlossaryTerm> is the list of tokens it knows. These come
      from the newest character and byte-pair tokenisers made from this dataset.
    </p>
    {list.isPending ? <Loading label="Loading the tokenisers made from this dataset" /> : null}
    {list.isError ? <ErrorState error={list.error} retry={() => void list.refetch()} /> : null}
    {list.data && !characters && !bytePair ? <p className="section__note">
      No character or byte-pair tokeniser has been made from this dataset yet.{" "}
      <Link to={`/tokenisers?dataset=${encodeURIComponent(dataset.id)}`}>Make one on Tokenisers</Link> to compare its vocabulary with these counts.
    </p> : null}
    {characters || bytePair ? <div className="explain-pair">
      {characters ? <CharacterVocabulary stats={stats} tokeniser={characters} /> : null}
      {bytePair ? <WordPieces stats={stats} tokeniser={bytePair} /> : null}
    </div> : null}
  </section>;
}
