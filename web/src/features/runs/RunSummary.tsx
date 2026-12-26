/**
 * The run at a glance, first on its page: what was trained, on what text, for how many
 * updates and how long, the first and latest loss beside a uniform guess (ln V), and
 * whether it finished. Every number here is also on the page below with its chart and
 * explanation; this strip only answers "what am I looking at?" first.
 */

import { GlossaryTerm } from "../../components/GlossaryTerm";
import type { RunEvalRow, RunInfo, RunStepRow } from "../../api/types";
import { formatCount } from "../../components/format";
import { SummaryStrip, type SummaryItem } from "../../components/SummaryStrip";
import { sessionTime } from "./Hardware";
import { describeShape, formatLoss, isActive, trainedOnName } from "../../api/runQueries";
import { queueStart, queueWords } from "./RunList";
import { RunStatusWord } from "./RunStatusWord";
import { useNarrowScreen } from "../../components/useNarrowScreen";

const NOTHING = () => undefined;

export interface RunSummaryProps {
  run: RunInfo;
  /** The model kind's name from `/api/kinds`; null until it is known. */
  kindName: string | null;
  steps: RunStepRow[];
  evals: RunEvalRow[];
  /** The tokeniser's vocabulary size; null when unknown. */
  vocabSize: number | null;
  vocabLoading: boolean;
  /** The run names a tokeniser the lab no longer has (its record answered 404). */
  tokeniserMissing?: boolean;
}

function statusLine(run: RunInfo): string {
  if (run.status === "queued") {
    if (!run.queue_position) return "Waiting for its turn to train.";
    const place = queueWords(run.queue_position);
    return `${place.charAt(0).toUpperCase()}${place.slice(1)}: it ${queueStart(run.queue_position)}.`;
  }
  if (run.status === "paused") return `Paused after update ${formatCount(run.step)} of ${formatCount(run.total_steps)}. Nothing changes until you press Resume.`;
  if (isActive(run)) return "The numbers on this page change as it trains.";
  return `Ended at update ${formatCount(run.step)} of ${formatCount(run.total_steps)}.`;
}

/**
 * The hardware summary's time: each training session's clock time, added up when the
 * session ends (`_record_summary` in `training/worker.py`). A pause waits inside its
 * session, so it counts; the time between stopping and carrying on does not.
 */
function trainingTime(run: RunInfo): string {
  const summary = run.hardware_summary;
  if (!summary) return isActive(run) ? "Training time is recorded when this session ends." : "Training time was not recorded for this run.";
  const time = sessionTime(summary);
  const said = time.charAt(0).toLowerCase() + time.slice(1);
  if (isActive(run)) return `Training time before this session: ${said}. This session's time is added when it ends.`;
  return `Training time: ${said}, every session added up. A pause counts; the time between stopping and carrying on does not.`;
}

export function RunSummary({ run, kindName, steps, evals, vocabSize, vocabLoading, tokeniserMissing = false }: RunSummaryProps) {
  // On a phone the full strip is about 550 px tall and pushes the loss curve out of the
  // first screen. There it shows only the updates and the two losses (what was trained,
  // and on what, are in the title's line; the status is in the run header below it).
  const narrow = useNarrowScreen(NOTHING);
  const config = run.config;
  const shape = describeShape(config);
  const dataset = trainedOnName(config);
  const first = steps[0];
  const latest = steps.at(-1);
  const held = evals.filter((row) => Number.isFinite(row.val_loss)).at(-1);
  const uniform = vocabSize ? Math.log(vocabSize) : null;
  const uniformLine = uniform !== null
    ? <> A <GlossaryTerm term="Uniform level">uniform guess</GlossaryTerm> over {formatCount(vocabSize!)} tokens scores{" "}
      <GlossaryTerm term="Natural logarithm">ln</GlossaryTerm> {formatCount(vocabSize!)} = {formatLoss(uniform)}.</> : null;

  const items: SummaryItem[] = [
    { label: "Trained", value: kindName ?? run.kind, detail: shape || null },
    {
      label: "On",
      // The title's line above links the dataset; here it is named once more, as plain text.
      value: dataset ?? "Not recorded for this run",
      detail: vocabSize ? <>Its <GlossaryTerm term="Tokeniser">tokeniser</GlossaryTerm> has a vocabulary of {formatCount(vocabSize)} <GlossaryTerm term="Token">tokens</GlossaryTerm>.</>
        : vocabLoading ? "Loading the vocabulary size…"
        : tokeniserMissing ? <>Its <GlossaryTerm term="Tokeniser">tokeniser</GlossaryTerm> {String(config.tokeniser_id)} is no longer in the lab, so its vocabulary size is not shown here. {
          // A step saved with input evidence carries the tokeniser's bytes; an older one is opened with the lab's (gpt_kind.py load).
          "input_evidence" in config ? "Each saved step keeps its own copy of the tokeniser, so Explore and Chat still open them."
            : "This run's saved steps were made before each kept its own copy of the tokeniser, so Explore and Chat cannot open them without it."}</>
        : <>The <GlossaryTerm term="Tokeniser">tokeniser</GlossaryTerm>’s vocabulary size is unknown.</>,
    },
    {
      label: "For",
      value: `${formatCount(run.step)} of ${formatCount(run.total_steps)} updates`,
      key: true,
      detail: trainingTime(run),
    },
    {
      label: "Loss",
      value: first && latest ? `${formatLoss(first.loss)} → ${formatLoss(latest.loss)}` : "No update recorded yet",
      key: true,
      detail: first && latest
        ? <><GlossaryTerm term="Nat">Nats</GlossaryTerm> per token on the practice <GlossaryTerm term="Batch">batch</GlossaryTerm> at step {formatCount(first.step)} and at step {formatCount(latest.step)}; lower is better.{uniformLine}</>
        : uniformLine,
    },
  ];
  if (held) items.push({
    label: "Held-back text",
    value: formatLoss(held.val_loss),
    key: true,
    detail: <><GlossaryTerm term="Loss">Loss</GlossaryTerm> at step {formatCount(held.step)} on text kept out of training: a check on text the model never learned from.</>,
  });
  items.push({ label: "Status", value: <RunStatusWord status={run.status} />, detail: statusLine(run) });
  return <SummaryStrip label="This run at a glance" items={items} compact={narrow} />;
}
