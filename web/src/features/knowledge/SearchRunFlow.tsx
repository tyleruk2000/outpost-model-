/**
 * The steps one saved search ran, as a process flow (lab-e5i phase 6), drawn by `searchFlow`
 * from the receipt. A box's detail says what that step of the code does; the receipt's
 * timings table ("Question-time measurements") stays below as it was.
 */
import { useMemo, useState } from "react";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import { searchFlow, type SearchForFlow, type Step } from "./searchFlow";

const DOES: Record<Step, (minilm: boolean) => string> = {
  source_load_ms: () => "Reads the saved snapshot this search uses from the lab’s data folder, before the search itself starts.",
  asset_verification_ms: () => "Checks the MiniLM files against their recorded digests: the tokeniser’s files first, then, after the input is prepared, the model’s weights. The time is both parts added.",
  encoder_input_ms: () => "Checks the tokeniser, splits the question and every passage into tokens, and checks the whole job fits the worker’s limits.",
  model_load_ms: minilm => minilm ? "Builds the MiniLM model from the checked weights."
    : "Reads the encoder’s saved step from its run and checks it is the version you pinned.",
  encoding_question_ms: minilm => minilm ? "Runs MiniLM on the question’s tokens: one vector of 384 numbers. The passages wait until it is done."
    : "Splits the question into tokens and runs the encoder on them: one vector of 32 numbers. The passages wait until it is done.",
  encoding_passages_ms: minilm => minilm ? "Then runs MiniLM on the passages’ tokens, up to 32 groups of tokens at a time: one vector a passage."
    : "Then splits the passages into tokens and runs the encoder on them, up to 32 at a time: one vector a passage.",
  scoring_ms: () => "Compares each passage’s vector with the question’s (cosine, from −1 to 1) and ranks the passages by it.",
  projection_ms: () => "Fits the two-axis passage map to the passages’ vectors and places the question on it. The ranks do not use the map.",
};
const WORDS = "Counts the question’s words in each passage, weighs each word by how few passages hold it (from the counts saved with the snapshot), lets each repeat of a word add less than the one before and a longer passage count each word for less, and ranks the passages by the sum.";

export function SearchRunFlow({ search }: { search: SearchForFlow }) {
  const flow = useMemo(() => searchFlow(search), [search]);
  const [selected, setSelected] = useState<string | null>(null);
  const kind = search.retrieval.kind;
  const minilm = kind === "base_minilm";
  return <div className="kb-stack">
    <p className="section__note">{kind === "bm25"
      ? "Word search encodes nothing: it scores the passages straight from their words."
      : `The question is encoded first, then the passages, one after the other${minilm ? " in the separate MiniLM process, which uses one thread" : " in the lab’s own process"}; the two never run together. They meet at the scoring, which compares every passage’s vector with the question’s.`}</p>
    <ProcessFlow label="The steps this search ran" record={flow} selected={selected} onSelect={setSelected}
      detail={node => {
        const step = node.id as Step;
        return <p className="section__note">{kind === "bm25" && step === "scoring_ms" ? WORDS : DOES[step](minilm)}</p>;
      }} />
  </div>;
}
