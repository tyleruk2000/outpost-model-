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
import { encodeQuery, tokenisersQuery, vocabQuery } from "../tokenisers/queries";

/** How many of the commonest words are cut into pieces: enough to compare, few enough to read. */
const WORDS_SHOWN = 10;

const shortId = (id: string) => id.slice(0, 6);

/** Enough of a character vocabulary to see what it holds; prose rarely needs more. */
const CHARACTERS_SHOWN = 200;

function CharacterVocabulary({ stats, tokeniser }: { stats: DatasetStats; tokeniser: TokeniserInfo }) {
  const vocabulary = useQuery(vocabQuery(tokeniser.id));
  // `tokenisers/char.py`: one id per distinct character of the training text, plus id 0
  // for any character it never saw.
  const known = tokeniser.vocab_size - 1;
  const counted = stats.distinct_chars;
  const relation = known === counted
    ? "Every distinct character counted here has its own id."
    : known < counted
      ? `${formatCount(counted - known)} of the ${formatCount(counted)} distinct characters counted here have no id of their own: they are not in the training text the tokeniser read, so it turns each into the unknown token.`
      : `The training text the tokeniser read holds ${formatCount(known - counted)} distinct ${known - counted === 1 ? "character" : "characters"} that these counts do not.`;
  const shown = vocabulary.data?.slice(0, CHARACTERS_SHOWN);
  return <div className="counts-to-tokeniser__part">
    <h4>Characters</h4>
    <p className="counts-to-tokeniser__sum">
      <span><span className="num">{formatCount(counted)}</span> distinct characters</span>
      <span aria-hidden="true">→</span>
      <span><span className="num">{formatCount(tokeniser.vocab_size)}</span> ids in character tokeniser <Link to={`/tokenisers/${encodeURIComponent(tokeniser.id)}`}>{shortId(tokeniser.id)}</Link></span>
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
        Its whole vocabulary{shown.length < vocabulary.data!.length ? `, the first ${formatCount(shown.length)} of ${formatCount(vocabulary.data!.length)} ids` : ""}:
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
  const label = `The commonest words cut by byte-pair tokeniser ${shortId(tokeniser.id)}`;
  return <div className="counts-to-tokeniser__part">
    <h4>Words</h4>
    <p className="section__note">
      Byte-pair tokeniser <Link to={`/tokenisers/${encodeURIComponent(tokeniser.id)}`}>{shortId(tokeniser.id)}</Link>,
      with {formatCount(tokeniser.vocab_size)} entries, was trained on this dataset: it merged the commonest
      neighbouring pieces of the training text it read first. Below, each of the commonest words above is cut by it as it
      appears after a space, in lower case, so its first piece starts with a space.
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
              {tokens ? <><TokenStrip tokens={tokens} label={`Pieces of ${word}`} />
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
      A <GlossaryTerm term="Tokeniser">tokeniser</GlossaryTerm> cuts text into the pieces a model reads, and
      its <GlossaryTerm term="Vocabulary">vocabulary</GlossaryTerm> is the list of pieces it knows. These come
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
