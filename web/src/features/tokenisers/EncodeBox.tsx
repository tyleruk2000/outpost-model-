/**
 * A text box whose text is shown as tokens, re-encoded by the server as the person
 * types (after a short pause), with the count of characters and tokens.
 */

import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useId, useState } from "react";
import { charCount, formatCount, formatRatio } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { type TokenMark, TokenStrip } from "../../components/TokenStrip";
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
  const [selected, setSelected] = useState<number | undefined>(undefined);
  const boxId = useId();

  const data = settledText === "" ? undefined : encoded.data;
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
        <p className="counts" aria-live="polite">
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
        </p>
        <TokenStrip tokens={tokens} marks={marks} selected={selected} onSelect={setSelected} label="Tokens of the text" />
        <p className="token-detail" aria-live="polite">
          {chosen ? (
            <>
              Token <span className="num">{(selected ?? 0) + 1}</span> of <span className="num">{tokens.length}</span>: id{" "}
              <span className="num">{chosen.id}</span>, text <code>{JSON.stringify(chosen.text)}</code>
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
      <label className="field">
        <span className="field__label">Text to tokenise</span>
        <textarea
          className="field__input encode__box"
          value={text}
          rows={3}
          spellCheck={false}
          onChange={(event) => {
            onTextChange(event.target.value);
            setSelected(undefined);
          }}
        />
      </label>
      {result}
    </section>
  );
}
