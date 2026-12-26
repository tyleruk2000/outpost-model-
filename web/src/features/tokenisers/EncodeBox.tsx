/**
 * A text box whose text is shown as tokens, re-encoded by the server as the person
 * types (after a short pause), with the count of characters and tokens.
 */

import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useId, useMemo, useState, type Ref } from "react";
import { Link } from "react-router";
import { useLimits } from "../../api/limits";
import type { TokeniserInfo } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { charCount, formatCount, formatRatio } from "../../components/format";
import { describedBy } from "../../components/GenerationSettings";
import { fitsTextLimit, TextLimitNote } from "../../components/TextLimitNote";
import { ErrorState, Loading } from "../../components/StateViews";
import { exactText, type TokenMark, TokenStrip } from "../../components/TokenStrip";
import { encodeQuery, originEncodeQuery, type Encoded, type RevisionEncoded } from "../../api/tokeniserQueries";
import { displayPiece, pieceIsPartial, type EncodedOriginPick, type RuleIndex } from "./tokeniserOriginModel";
import { partNumber, positionRange } from "../../components/partNumbers";

type NewTextPick = Extract<EncodedOriginPick, { kind: "newText" }>;

interface EncodeOrigin {
  read: number;
  revision: string | undefined;
  graph?: RuleIndex;
  selection?: NewTextPick;
  onPick: (pick: NewTextPick) => void;
  onInspect: () => void;
}

/** How to read a saved ID, from the server's fitting code (`server/modellab/tokenisers/`). */
function idRule(type: TokeniserInfo["type"]): string {
  if (type === "bpe") return "IDs 0 to 255 are single bytes. IDs from 256 are joined tokens, numbered in the order fitting learned them: 256 was the first join.";
  if (type === "char") return "ID 0 is kept for any character not seen in fitting. Known characters are numbered from 1 in Unicode code-point order, so capital letters come before small ones.";
  if (type === "word") return "ID 0 is the unknown token. Known tokens are numbered from 1, the most frequent in fitting first.";
  return "";
}

function hasRevision(data: Encoded | undefined): data is RevisionEncoded {
  return data !== undefined && "revision" in data && typeof data.revision === "string";
}

export interface EncodeBoxProps {
  tokeniser: TokeniserInfo;
  /** What is in the box now. */
  text: string;
  /** The text once typing has paused: the one sent to be encoded. */
  settledText: string;
  onTextChange: (text: string) => void;
  inputRef?: Ref<HTMLTextAreaElement>;
  starterLabel?: string;
  origin?: EncodeOrigin;
}

export function EncodeBox({ tokeniser, text, settledText, onTextChange, inputRef, starterLabel, origin }: EncodeBoxProps) {
  const boxId = useId();
  // The server takes at most this many bytes (`GET /api/limits`): longer text is not sent.
  const limits = useLimits();
  const textLimit = limits.data?.text.tokeniser_text;
  const sendable = (value: string) => textLimit !== undefined && fitsTextLimit(value, textLimit);
  const encoded = useQuery<Encoded>(origin
    ? { ...originEncodeQuery(tokeniser.id, text, boxId, origin.read), enabled: text === settledText && text !== "" && sendable(text), placeholderData: keepPreviousData }
    : { ...encodeQuery(tokeniser.id, settledText), enabled: settledText !== "" && sendable(settledText), placeholderData: keepPreviousData });
  // The chosen token belongs to the text it was chosen in: once the answer for new text
  // arrives, index i would be a different token, so the choice lapses.
  const [selection, setSelection] = useState<{ text: string; index: number } | null>(null);
  const asked = origin ? text : settledText;
  const data = settledText === "" || !sendable(asked) ? undefined : encoded.data;
  // Still showing the answer for earlier text: typing has not paused, or the new answer is on its way.
  const updating = data !== undefined && (text !== data.text || encoded.isPlaceholderData);
  const ownPick = origin?.selection?.encoded === data ? origin?.selection : undefined;
  const selected = origin
    ? !updating && ownPick?.revision === origin.revision ? ownPick?.index : undefined
    : selection?.text === data?.text ? selection?.index : undefined;
  const showPreviews = origin !== undefined;
  const tokens = useMemo(() => {
    if (!data) return [];
    return showPreviews ? data.tokens.map(displayPiece) : data.tokens;
  }, [data, showPreviews]);
  const marks: Record<number, TokenMark> = {};
  for (const position of data?.unknown ?? []) marks[position] = "unknown";
  const chosen = selected !== undefined ? tokens[selected] : undefined;
  const chars = data ? charCount(data.text) : 0;

  let result;
  if (asked === "") result = <p className="section__note">Type some text to see its tokens.</p>;
  else if (limits.isError) result = <ErrorState error={limits.error} retry={() => void limits.refetch()} />;
  else if (!textLimit) result = <Loading label="Reading the server's limits" />;
  else if (!sendable(asked)) result = <p className="section__note">This text is longer than the server takes, so it has not been sent. Shorten it to see its tokens.</p>;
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
            isPartial={origin ? token => hasRevision(data) && data.revision === origin.revision && pieceIsPartial(origin.graph, token) : undefined}
            onSelect={index => {
              if (updating) return;
              if (!origin) {
                setSelection({ text: data.text, index });
                return;
              }
              const token = data.tokens[index];
              if (hasRevision(data) && token) origin.onPick({
                kind: "newText", tokeniserId: tokeniser.id, revision: data.revision,
                token, encoded: data, index, unknown: data.unknown.includes(index),
              });
            }}
            explain="tokenisers.detail.new_text_piece"
            label="Tokens of the text"
          />
        </div>
        {origin && <p className="section__note">Each box is one token: its text above, its ID below. Neighbouring boxes alternate between two tints to show where one ends; a different look marks an unknown token, part of a character, or the box you chose. ␣ marks a space and ↵ a line break. {idRule(tokeniser.type)}</p>}
        {origin ? ownPick && !updating && <button className="button button--small" type="button" data-no-explain="navigation" onClick={origin.onInspect}>Read selected new-text token</button>
          : <>
        <p className="section__note">Each coloured block is one token: a piece of text, such as a word, part of a word or a single character, that the tokeniser has given a number. Spaces and line breaks have visible marks so you can find them. Characters per token describes this text’s packing into tokens; a larger value does not show that a model understands it better.</p>
        <p className="token-detail" aria-live="polite">
          {chosen ? (
            <>
              Token <span className="num">{partNumber(selected ?? 0)}</span> of <span className="num">{positionRange(tokens.length)}</span>: id{" "}
              <span className="num">{chosen.id}</span>, text <code>{exactText(chosen.text)}</code>
              {marks[selected ?? -1] === "unknown" ? ", the unknown token for a token outside the saved vocabulary" : null}
            </>
          ) : (
            "Choose a token to see its id and exact text."
          )}
        </p>
        </>}
      </>
    );

  return (
    <section className="section" aria-labelledby={`${boxId}-title`}>
      <h2 className="section__title" id={`${boxId}-title`}>
        Try it
      </h2>
      {origin ? <>
        <p className="section__note">New text uses the same saved IDs. Change the spelling or spacing, then choose a token to compare it.</p>
        {starterLabel && <p className="section__note">{starterLabel}</p>}
      </> : <>
      <p className="section__note">
        See the input a model would receive. This tokeniser learned from <Link to={`/datasets/${tokeniser.dataset_id}`}>its dataset’s training text</Link>.{" "}
        {tokeniser.type === "char"
          ? "It looks up each character you type in its saved vocabulary. Any unseen character gets the unknown ID."
          : tokeniser.type === "word"
            ? "It keeps each word together and looks up words, spaces and punctuation in its saved vocabulary. Missing tokens get the unknown ID."
            : "It starts with the bytes of whatever you type and applies its saved merges in the order it learned them."}
        {" "}These results come from this saved tokeniser. Typing here does not retrain the tokeniser or the language model, or ask the model for a reply.
      </p>
      <p className="section__note">Try “hello heloo”. Compare the two spellings and look for the space. Choose a token to see its ID. Identical tokens share an ID.</p>
      </>}
      <Explained id="tokenisers.detail.text" live={data ? <p>{formatCount(chars)} characters became {formatCount(tokens.length)} tokens{tokens.length > 0 ? `, ${formatRatio(chars / tokens.length)} characters per token` : ""}, measured on this computer for the text in the box.</p> : undefined}>
      {control => <><label className="field">
        <span className="field__label">Text to tokenise</span>
        <textarea
          {...control}
          ref={inputRef}
          className="field__input encode__box"
          value={text}
          rows={3}
          spellCheck={false}
          aria-describedby={describedBy(control, textLimit && `${boxId}-limit`)}
          onChange={(event) => onTextChange(event.target.value)}
        />
      </label>
      {textLimit && <TextLimitNote id={`${boxId}-limit`} text={text} limit={textLimit} />}</>}
      </Explained>
      {result}
    </section>
  );
}
