/**
 * A text box whose text is shown as tokens, re-encoded by the server as the person
 * types (after a short pause), with the count of characters and tokens.
 */

import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useId, useState } from "react";
import { charCount, formatCount, formatRatio } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { exactText, type TokenMark, TokenStrip } from "../../components/TokenStrip";
import { encodeQuery } from "./queries";

export interface EncodeBoxProps {
  tokeniserId: string;
  /** What is in the box now. */
  text: string;
  /** The text once typing has paused: the one sent to be encoded. */
  settledText: string;
  onTextChange: (text: string) => void;
}

export function EncodeBox({ tokeniserId, text, settledText, onTextChange }: EncodeBoxProps) {
  const encoded = useQuery({ ...encodeQuery(tokeniserId, settledText), enabled: settledText !== "", placeholderData: keepPreviousData });
  // The chosen token belongs to the text it was chosen in: once the answer for new text
  // arrives, index i would be a different token, so the choice lapses.
  const [selection, setSelection] = useState<{ text: string; index: number } | null>(null);
  const boxId = useId();

  const data = settledText === "" ? undefined : encoded.data;
  const selected = selection && data && selection.text === data.text ? selection.index : undefined;
  // Still showing the answer for earlier text: typing has not paused, or the new answer is on its way.
  const updating = data !== undefined && (text !== data.text || encoded.isPlaceholderData);
  const tokens = data?.tokens ?? [];
  const marks: Record<number, TokenMark> = {};
  for (const position of data?.unknown ?? []) marks[position] = "unknown";
  const chosen = selected !== undefined ? tokens[selected] : undefined;
  const chars = data ? charCount(data.text) : 0;

  let result;
  if (settledText === "") result = <p className="section__note">Type some text to see its tokens.</p>;
  else if (encoded.isError) result = <ErrorState error={encoded.error} retry={() => void encoded.refetch()} />;
  else if (!data) result = <Loading label="Cutting the text into tokens" />;
  else
    result = (
      <>
        {/* Announced as the counts change, once typing pauses (the text is debounced). */}
        <p className="counts" aria-live="polite" aria-atomic="true">
          <span className="num">{formatCount(chars)}</span> characters · <span className="num">{formatCount(tokens.length)}</span> tokens
          {tokens.length > 0 ? (
            <>
              {" · "}
              <span className="num">{formatRatio(chars / tokens.length)}</span> characters per token
            </>
          ) : null}
          {data.unknown.length > 0 ? (
            <>
              {" · "}
              <span className="counts__unknown">
                <span className="num">{formatCount(data.unknown.length)}</span> unknown
              </span>
            </>
          ) : null}
          {updating ? <span className="counts__updating"> · updating…</span> : null}
        </p>
        <div className={updating ? "encode__result encode__result--stale" : "encode__result"} aria-busy={updating}>
          <TokenStrip
            tokens={tokens}
            marks={marks}
            selected={selected}
            onSelect={(index) => setSelection({ text: data.text, index })}
            label="Tokens of the text"
          />
        </div>
        <p className="section__note">Each coloured piece is one token. Spaces and line breaks have visible marks so you can find them. Characters per token describes this text’s packing into pieces; a larger value does not show that a model understands it better.</p>
        <p className="token-detail" aria-live="polite">
          {chosen ? (
            <>
              Token <span className="num">{(selected ?? 0) + 1}</span> of <span className="num">{tokens.length}</span>: id{" "}
              <span className="num">{chosen.id}</span>, text <code>{exactText(chosen.text)}</code>
              {marks[selected ?? -1] === "unknown" ? ", the unknown token: this character was not in the training text" : null}
            </>
          ) : (
            "Choose a token to see its id and exact text."
          )}
        </p>
      </>
    );

  return (
    <section className="section" aria-labelledby={`${boxId}-title`}>
      <h2 className="section__title" id={`${boxId}-title`}>
        Try it
      </h2>
      <p className="section__note">First experiment: type “hello hello”, then add a space or change one letter. Watch the pieces and their count change. Choose a piece to see its id; repeated identical pieces use the same id. This only cuts up your text; it does not ask a model to write anything.</p>
      <label className="field">
        <span className="field__label">Text to tokenise</span>
        <textarea
          className="field__input encode__box"
          value={text}
          rows={3}
          spellCheck={false}
          onChange={(event) => onTextChange(event.target.value)}
        />
      </label>
      {result}
    </section>
  );
}
