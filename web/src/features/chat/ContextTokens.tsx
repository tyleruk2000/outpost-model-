/**
 * The exact tokens the model read for one reply: the prompt's ids, as the server gave
 * them, then every token the reply has written so far, split where the window starts.
 * The tokens before it are shown apart, as no longer visible to the model.
 *
 * The prompt event gives ids without their text, so the model's vocabulary is fetched
 * once (per checkpoint) to show each id as the token it is.
 */

import { useQuery } from "@tanstack/react-query";
import type { Token } from "../../api/types";
import { formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { type TokenMark, TokenStrip } from "../../components/TokenStrip";
import type { Reply } from "./conversation";
import { chatVocabQuery } from "./queries";

export interface ContextTokensProps {
  runId: string;
  checkpoint: number;
  reply: Reply;
  replyNumber: number;
  /** The model's context length, or null if the server did not say (then nothing is shown as dropped). */
  window: number | null;
}

function tokens(count: number): string {
  return `${formatCount(count)} ${count === 1 ? "token" : "tokens"}`;
}

/** The marks for the tokens the reply wrote, which start at `from` in `strip` of length `count`. */
function generatedMarks(from: number, count: number): Record<number, TokenMark> {
  const marks: Record<number, TokenMark> = {};
  for (let index = Math.max(0, from); index < count; index++) marks[index] = "generated";
  return marks;
}

export function ContextTokens({ runId, checkpoint, reply, replyNumber, window }: ContextTokensProps) {
  const vocab = useQuery(chatVocabQuery(runId, checkpoint));
  if (reply.promptIds === null) return <p className="chat-notice__text">The server did not send the token ids of this prompt, so only its text can be shown.</p>;
  if (vocab.isPending) return <Loading label="Loading the model's vocabulary" />;
  if (vocab.isError) return <ErrorState error={vocab.error} retry={() => void vocab.refetch()} />;

  const table = vocab.data;
  const named = (id: number): Token => table[id] ?? { id, text: "�" };
  const all: Token[] = [...reply.promptIds.map(named), ...reply.steps.map((step) => step.token)];
  const promptLength = reply.promptIds.length;
  const cut = window === null ? 0 : Math.max(0, all.length - window);
  const gone = all.slice(0, cut);
  const seen = all.slice(cut);
  return (
    <div className="chat-context-tokens">
      <p className="chat-prompt__caption">
        Every token the model reads for reply {formatCount(replyNumber)}, each with its id: the script, then the reply's own tokens (marked generated) as it writes them. Spaces are drawn as ␣, new lines as ↵.
      </p>
      {gone.length > 0 ? (
        <div className="chat-context-tokens__part chat-context-tokens__part--gone">
          <h3 className="chat-context-tokens__title">
            Dropped: the first {tokens(gone.length)}, which the model cannot see
          </h3>
          <TokenStrip tokens={gone} marks={generatedMarks(promptLength, gone.length)} label={`Dropped tokens of reply ${formatCount(replyNumber)}`} />
        </div>
      ) : null}
      <div className="chat-context-tokens__part">
        <h3 className="chat-context-tokens__title">
          {window === null ? `Every token sent: ${tokens(seen.length)}` : `In the window: ${tokens(seen.length)} of ${formatCount(window)}`}
        </h3>
        <TokenStrip tokens={seen} marks={generatedMarks(promptLength - cut, seen.length)} label={`Tokens the model reads for reply ${formatCount(replyNumber)}`} />
      </div>
    </div>
  );
}
