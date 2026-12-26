import { Link } from "react-router";
import { ContextHelp } from "../../components/ContextHelp";
import { guideHref } from "../../content/guideSlugs";
import type { SourceSplit } from "../tokenisers/tokeniserOriginModel";

export const splitMeaning: Record<SourceSplit, string> = {
  train: "Training text supplies practice examples. During training, prediction errors guide changes to the model’s learned weights, its adjustable numbers.",
  val: "Validation text is held back to check the model’s predictions without updating the weights.",
};

export function DatasetSplitHelp({ term }: { term: string }) {
  return <ContextHelp term={term}>
    <p><strong>Why hold some text back?</strong> A model can get better at predicting text it repeatedly sees.
      Predictions on held-back text check whether the patterns carry over to other examples.</p>
    <p><strong>How to compare them.</strong> The lab uses the chosen tokeniser to turn both splits into token IDs.
      Runs shows a measure of how much probability the model assigns to the actual next tokens in each split.
      On the same held-back text, lower validation loss means the model gave those tokens higher probabilities overall.
      Checking factual accuracy or usefulness takes separate tests.</p>
    <p>Real projects can hold back whole documents or newer examples when they need to check performance on new sources.
      Open <strong>Pipeline</strong> on the dataset to inspect the split history the lab has saved.</p>
    <p><Link to={guideHref("docs/real-world/data-workflow.md", "split-by-what-would-actually-be-new")}>How projects choose a split</Link>
      {" · "}<Link to={guideHref("docs/concepts/loss-and-gradients.md", "the-idea")}>What loss measures</Link></p>
  </ContextHelp>;
}
