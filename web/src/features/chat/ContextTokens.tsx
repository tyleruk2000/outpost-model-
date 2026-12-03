/**
 * The exact tokens the model read for one reply, at its latest step: the prompt's ids,
 * as the server gave them, then the reply's tokens written before that step, split
 * where the window starts (the tokens before it are shown apart, as no longer visible
 * to the model); and apart again, the token written by that step.
 *
 * The prompt event gives ids without their text, so the model's vocabulary is fetched
 * once (per checkpoint) to show each id as the token it is.
 */

import { useQuery } from "@tanstack/react-query";
import type { Token } from "../../api/types";
import { formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { type TokenMark, TokenStrip } from "../../components/TokenStrip";
import type { ReplyContext } from "./context";
import type { Reply } from "./conversation";
import { chatVocabQuery } from "./queries";

export interface ContextTokensProps {
  runId: string;
  checkpoint: number;
  reply: Reply;
  replyNumber: number;
  /** What the latest step read (`contextOf`), or null if the server did not say (then nothing is shown as dropped). */
  context: ReplyContext | null;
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

export function ContextTokens({ runId, checkpoint, reply, replyNumber, context }: ContextTokensProps) {
  const vocab = useQuery({ ...chatVocabQuery(runId, checkpoint), enabled: reply.promptIds !== null });
  if (reply.promptIds === null) return <p className="chat-notice__text">The server did not send the token ids of this prompt, so only its text can be shown.</p>;
  if (vocab.isPending) return <Loading label="Loading the model's vocabulary" />;
  if (vocab.isError) return <ErrorState error={vocab.error} retry={() => void vocab.refetch()} />;

  const table = vocab.data;
  const named = (id: number): Token => table[id] ?? { id, text: "�" };
  // Include all earlier tokens before taking the part of the sequence that fit.
  const readWritten = Math.max(0, reply.steps.length - 1);
  const all: Token[] = [...reply.promptIds.map(named), ...reply.steps.slice(0, readWritten).map((step) => step.token)];
  const unread = reply.steps.slice(readWritten).map((step) => step.token);
  const promptLength = reply.promptIds.length;
  const window = context?.window ?? null;
  const cut = context?.dropped ?? 0;
  const gone = all.slice(0, cut);
  const seen = all.slice(cut);
  const streaming = reply.status === "streaming";
  return (
    <div className="chat-context-tokens">
      <p className="chat-prompt__caption">
        {window === null ? "The server recorded these tokens but did not report where the window starts." : "The window holds the tokens for the prediction shown above. Each token shows its ID."} Spaces are drawn as ␣ and new lines as ↵.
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
          {window === null ? `Recorded input before cropping: ${tokens(seen.length)}` : `In the window: ${tokens(seen.length)} of ${formatCount(window)}`}
        </h3>
        <TokenStrip tokens={seen} marks={generatedMarks(promptLength - cut, seen.length)} label={window === null ? `Recorded input tokens for reply ${formatCount(replyNumber)}` : `Tokens the model reads for reply ${formatCount(replyNumber)}`} />
      </div>
      {unread.length > 0 ? (
        <div className="chat-context-tokens__part">
          <h3 className="chat-context-tokens__title">{streaming ? "Token just written by this step" : "Final token of this reply"}</h3>
          <TokenStrip tokens={unread} marks={generatedMarks(0, unread.length)} label={`Written at the latest step of reply ${formatCount(replyNumber)}`} />
        </div>
      ) : null}
    </div>
  );
}
