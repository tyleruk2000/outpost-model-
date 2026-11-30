/**
 * Beside the conversation: the token chosen in a reply (the latest, as it streams,
 * until another is chosen), the candidates it was drawn from with it marked, where it
 * ranked, and a link to that exact point in Explore's step-through.
 */

import { useId } from "react";
import { ChatPointLink } from "./ChatPointLink";
import { BarList } from "../../components/BarList";
import { formatCount, formatProbability } from "../../components/format";
import { exactText, visibleText } from "../../components/TokenStrip";
import { rankOf, replyCount, type TokenRef, type Turn } from "./conversation";

export interface CandidatesPanelProps {
  runId: string;
  checkpoint: number;
  confirmed?: boolean;
  turns: Turn[];
  selection: TokenRef | null;
}

/** 2 → "2nd", 11 → "11th", 23 → "23rd". */
export function ordinal(n: number): string {
  const tens = n % 100;
  const suffix = tens >= 11 && tens <= 13 ? "th" : (["th", "st", "nd", "rd"][n % 10] ?? "th");
  return `${formatCount(n)}${suffix}`;
}

export function CandidatesPanel({ confirmed = false, runId, checkpoint, turns, selection }: CandidatesPanelProps) {
  const titleId = useId();
  const turn = selection ? turns[selection.turn] : undefined;
  const step = turn?.role === "model" && selection ? turn.reply.steps[selection.step] : undefined;

  let body;
  if (!selection || turn?.role !== "model" || !step) {
    body = <p className="chat-side__note">Each token of a reply was one draw from a list of candidates. Once a reply starts, the latest token's candidates show here; choose any token of a reply to see its own.</p>;
  } else {
    const replyNumber = replyCount(turns, selection.turn) + 1;
    const name = `token ${formatCount(step.index + 1)} of reply ${formatCount(replyNumber)}`;
    const rank = rankOf(step);
    const prob = rank === null ? null : (step.candidates[rank - 1]?.prob ?? null);
    const listed = step.candidates.length;
    body = (
      <>
        <h3 className="chat-side__subtitle">
          Token {formatCount(step.index + 1)} of reply {formatCount(replyNumber)}: <code>{exactText(step.token.text)}</code>
        </h3>
        <p className="chat-side__text">
          {rank === null || prob === null
            ? `Not among the ${formatCount(listed)} likeliest listed: the draw landed on one of the rest.`
            : rank === 1
              ? `Drawn at ${formatProbability(prob)}: the likeliest token.`
              : `Drawn at ${formatProbability(prob)}: the ${ordinal(rank)} likeliest, so not the model's favourite.`}
        </p>
        <BarList
          items={step.candidates.map((candidate) => ({ key: candidate.id, label: visibleText(candidate.text) || "∅", value: candidate.prob }))}
          label={`Candidates for ${name}`}
          max={step.candidates[0]?.prob ?? 1}
          format={formatProbability}
          selected={rank === null ? undefined : rank - 1}
        />
        <p className="chat-side__note">
          The {formatCount(listed)} likeliest tokens at this step, with the probabilities the draw was made from (after temperature and top-k). The marked one is the token taken.
        </p>
        <ChatPointLink confirmed={confirmed} className="button button--small chat-side__link" runId={runId} checkpoint={checkpoint} reply={turn.reply} index={selection.step} panel="step">
          Open this point in Explore
        </ChatPointLink>
        <p className="chat-side__note">
          {turn.reply.promptIds !== null
            ? "Explore's step-through, starting from exactly the tokens the model had read and written up to and including this one."
            : "Explore's step-through, with the script up to and including this token as its prompt. The original token ids are unavailable, so Explore cuts the text into tokens again, which can differ slightly from those the model read."}
        </p>
      </>
    );
  }

  return (
    <aside className="chat-side" aria-labelledby={titleId}>
      <h2 className="chat-side__title" id={titleId}>
        Candidates
      </h2>
      {body}
    </aside>
  );
}
