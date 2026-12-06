/** The tokeniser's own encode box (`features/tokenisers/EncodeBox`), on the person's tokeniser. */
import { useEffect, useState } from "react";
import type { TokeniserInfo } from "../../../api/types";
import { EncodeBox } from "../../tokenisers/EncodeBox";
import { TOKENISER_TYPES } from "../labData";

export function Encode({ tokeniser, text: start }: { tokeniser: TokeniserInfo; text: string }) {
  const [text, setText] = useState(start);
  const [settled, setSettled] = useState(start);
  useEffect(() => {
    const timer = window.setTimeout(() => setSettled(text), 250);
    return () => window.clearTimeout(timer);
  }, [text]);
  return <div className="course-widget course-encode">
    <p className="course-widget__note">Your {TOKENISER_TYPES[tokeniser.type] ?? tokeniser.type} tokeniser, with a vocabulary of {tokeniser.vocab_size.toLocaleString("en-GB")}.</p>
    <EncodeBox tokeniser={tokeniser} text={text} settledText={settled} onTextChange={setText} />
  </div>;
}
