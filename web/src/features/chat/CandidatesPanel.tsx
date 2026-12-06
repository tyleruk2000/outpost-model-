/**
 * Beside the conversation: the token chosen in a reply (the latest, as it streams,
 * until another is chosen), the candidates it was drawn from with it marked, where it
 * ranked, and a link to that exact point in Explore's step-through.
 */

import { useId } from "react";
import { VisualReading } from "../../components/VisualReading";
import { Explained } from "../../components/ControlHelp";
import { BarList } from "../../components/BarList";
import { formatCount, formatProbability } from "../../components/format";
import { spokenText, visibleText } from "../../components/TokenStrip";
import { rankOf, replyCount, type TokenRef, type Turn } from "./conversation";
import { countNumber } from "../../components/partNumbers";

export interface CandidatesPanelProps {
  turns: Turn[];
  selection: TokenRef | null;
  onOpen: (token: TokenRef) => void;
}

/** 2 → "2nd", 11 → "11th", 23 → "23rd". */
export function ordinal(n: number): string {
  const tens = n % 100;
  const suffix = tens >= 11 && tens <= 13 ? "th" : (["th", "st", "nd", "rd"][n % 10] ?? "th");
  return `${formatCount(n)}${suffix}`;
}

export function CandidatesPanel({ turns, selection, onOpen }: CandidatesPanelProps) {
  const titleId = useId();
  const turn = selection ? turns[selection.turn] : undefined;
  const step = turn?.role === "model" && selection ? turn.reply.steps[selection.step] : undefined;

  let body;
  if (!selection || turn?.role !== "model" || !step) {
    body = <p className="chat-side__note">Each token of a reply was one draw from a list of candidates. Once a reply starts, the latest token's candidates show here; choose any token of a reply to see its own.</p>;
  } else {
    const replyNumber = replyCount(turns, selection.turn) + 1;
    const name = `token ${countNumber(step.index)} of reply ${formatCount(replyNumber)}`;
    const rank = rankOf(step);
    const prob = step.sampling_evidence?.prob ?? (rank === null ? null : (step.candidates[rank - 1]?.prob ?? null));
    const listed = step.candidates.length;
    body = (
      <>
        <h3 className="chat-side__subtitle">
          Token {countNumber(step.index)} of reply {formatCount(replyNumber)}: <code>{spokenText(step.token.text)}</code>
        </h3>
        <p className="chat-side__text">
          {step.sampling_evidence?.forced ? "This was a forced token: the choice was supplied explicitly, rather than drawn from these chances." : rank === null || prob === null
            ? `Not among the ${formatCount(listed)} likeliest listed: the draw landed on one of the rest.`
            : rank === 1
              ? `Drawn at ${formatProbability(prob)}: the likeliest token.`
              : `Drawn at ${formatProbability(prob)}: the ${ordinal(rank)} likeliest, so not the model's favourite.`}
        </p>
        {rank === null && prob !== null && <p>Chosen ID {step.token.id}: recorded chance {formatProbability(prob)}, outside this list.</p>}
        {!step.sampling_evidence?.forced && prob === 1 && step.sampling_evidence?.omitted_mass === 0 &&
          step.candidates.every(candidate => candidate.id === step.token.id || candidate.prob === 0) &&
          <p>All recorded probability was on this piece after the settings. The recorded distribution offers no alternative with positive probability.</p>}
        <VisualReading
          what="Possible next text pieces at this exact point in the reply. A probability is the chance assigned to a piece, not the chance that an answer is true."
          how={`Each row names one vocabulary piece. Bar length and its printed percentage show its chance after the generation settings; full width means 100%. ${rank === null ? "The chosen piece is outside this list." : "The marked row was taken."}`}
          why="Compare alternatives to see how the reply was built one piece at a time. A likely piece can still produce an incorrect sentence."
          notice={step.sampling_evidence?.omitted_mass !== undefined
            ? `${formatProbability(step.sampling_evidence.omitted_mass)} of the recorded probability is outside the listed candidates.`
            : "Older reply: probability outside the listed candidates was not recorded separately. Rounded visible percentages cannot recover it exactly."}
          source={<>Recorded {name}.{turn.reply.generation && <> Model <code>{turn.reply.generation.run_id}</code>{turn.reply.generation.step === null ? ", with no numbered saved step reported" : `, saved step ${turn.reply.generation.step}`}.</>} These are the original reply’s stored candidates, not a fresh prediction.</>}
          limits="Only the leading candidates are listed. Individual text pieces may be letters, word fragments or incomplete byte sequences. Reading this chart does not change the reply or train the model."
        />
        <BarList
          items={step.candidates.map((candidate) => ({ key: candidate.id, label: visibleText(candidate.text) || "∅", value: candidate.prob }))}
          label={`Candidates for ${name}`}
          max={1}
          format={formatProbability}
          selected={rank === null ? undefined : rank - 1}
        />
        <p className="chat-side__note">
          The {formatCount(listed)} likeliest tokens at this step, with the probabilities after temperature and top-k. {rank === null ? "The selected token is not in this list." : "The marked one is the token taken."}
        </p>
        <Explained action="chat.candidates.open">
          {control => <button type="button" className="button button--small chat-side__link" {...control} onClick={() => onOpen(selection)}>
            Open this point in Explore
          </button>}
        </Explained>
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
