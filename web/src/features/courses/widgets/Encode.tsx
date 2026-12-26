/**
 * A small encode box on the person's tokeniser: type text, and a quarter of a second
 * after typing stops the lab's server cuts it with the saved tokeniser
 * (`POST /api/tokenisers/{id}/encode`, the query the Tokenisers screen uses), shown with
 * the shared `TokenStrip`. The full box, with its origin tools, is on the tokeniser's page.
 */
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Link } from "react-router";
import type { TokeniserInfo } from "../../../api/types";
import { Explained } from "../../../components/ControlHelp";
import { ErrorState, Loading } from "../../../components/StateViews";
import { TokenStrip } from "../../../components/TokenStrip";
import { encodeQuery } from "../../../api/tokeniserQueries";
import { TOKENISER_TYPES } from "../labData";

/** The longest text this box sends: far under the server's limit for tokeniser text. */
export const ENCODE_CHARACTERS = 200;

export function Encode({ tokeniser, text: start }: { tokeniser: TokeniserInfo; text: string }) {
  const [text, setText] = useState(start);
  const [settled, setSettled] = useState(start);
  useEffect(() => {
    const timer = window.setTimeout(() => setSettled(text), 250);
    return () => window.clearTimeout(timer);
  }, [text]);
  const encoded = useQuery({ ...encodeQuery(tokeniser.id, settled), enabled: settled !== "", placeholderData: keepPreviousData });
  return <figure className="course-widget course-encode">
    <Explained id="courses.encode.text">
      {control => <label className="field">
        <span className="field__label">Text to cut into tokens</span>
        <input {...control} className="field__input" type="text" maxLength={ENCODE_CHARACTERS} autoComplete="off" spellCheck={false}
          value={text} onChange={event => setText(event.target.value)} />
      </label>}
    </Explained>
    {settled === "" ? null : encoded.isPending ? <Loading label="Cutting it into tokens" />
      : encoded.isError ? <ErrorState error={encoded.error} retry={() => void encoded.refetch()} />
      : <>
        <TokenStrip tokens={encoded.data.tokens} label={`“${encoded.data.text}” as tokens, each with its ID`} />
        <p className="course-widget__note">{[...encoded.data.text].length} characters, {encoded.data.tokens.length} tokens.</p>
      </>}
    <figcaption>Cut by your {TOKENISER_TYPES[tokeniser.type] ?? tokeniser.type} tokeniser, with a vocabulary of {tokeniser.vocab_size.toLocaleString("en-GB")}, on this computer. ␣ marks a space. <Link to={`/tokenisers/${tokeniser.id}`}>Open it</Link> for the full encode box.</figcaption>
  </figure>;
}
