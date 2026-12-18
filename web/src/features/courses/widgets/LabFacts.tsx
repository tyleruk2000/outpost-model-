/** The tokeniser and run the course's live views use, a line each, with links to them. */
import { Link } from "react-router";
import { contextLength, TOKENISER_TYPES, type CourseLab } from "../labData";

export function LabFacts({ lab }: { lab: CourseLab }) {
  const { tokeniser, run } = lab;
  return <figure className="course-widget"><dl className="course-facts">
    <div><dt>Your tokeniser</dt><dd>{tokeniser
      ? <><Link to={`/tokenisers/${tokeniser.id}`}>{TOKENISER_TYPES[tokeniser.type] ?? tokeniser.type}</Link>, vocabulary V = <span className="num">{tokeniser.vocab_size.toLocaleString("en-GB")}</span></>
      : "none yet"}</dd></div>
    <div><dt>{lab.scratch ? "Your newest run trained from scratch" : "Your newest run"}</dt><dd>{run
      ? <><Link to={`/runs/${run.id}`}>{run.step.toLocaleString("en-GB")} of {run.total_steps.toLocaleString("en-GB")} updates</Link>, context length <span className="num">{contextLength(run)}</span> tokens{Number(run.config.batch_size) > 0
        ? <>, batches of <span className="num">{Number(run.config.batch_size).toLocaleString("en-GB")}</span> windows</> : null}</>
      : "none yet"}</dd></div>
  </dl><figcaption>{lab.tokeniserIsRuns === false
    ? "The tokeniser this lesson uses is the one you made in it. This run reads a different tokeniser, so its IDs and V differ from these."
    : lab.scratch
      ? "The tokeniser and model these lessons read: your newest run trained from scratch (a finished one first, not a fine-tune), and its own tokeniser."
      : "The tokeniser and model the live views in these lessons use: your newest run with a saved step, and its own tokeniser."}</figcaption></figure>;
}
