/** Explain only the history present in the saved dataset record. */
import { Link } from "react-router";
import type { DatasetInfo } from "../../api/types";
import { formatCount } from "../../components/format";
import { datasetIsReady } from "./queries";

export function DatasetStory({ dataset }: { dataset: DatasetInfo }) {
  if (!datasetIsReady(dataset)) return null;
  const sources = dataset.sources ?? [];
  const imported = sources.some((source) => source.type === "export" || source.imported_from);
  const sample = sources.length > 0 && sources.every((source) => source.type === "sample");
  const steps = dataset.cleaning?.steps;
  const origin = imported
    ? "This dataset includes text imported from a saved dataset. The source records below may describe its earlier origins; they do not mean those sources were fetched again."
    : sample ? "This dataset comes from the lab’s built-in sample: short prose supplied with the app for a first experiment."
      : sources.length > 1 ? `This dataset combines ${formatCount(sources.length)} recorded sources. See their names and details below.`
        : sources.length === 1 ? `This dataset was made from the recorded source “${sources[0]!.label}”. See its details below.`
          : dataset.source_dir ? `The saved source folder is ${dataset.source_dir}. Other source history was not recorded.`
            : "The source history was not recorded. Its name alone cannot tell us where this text came from.";
  return <section className="section dataset-story" aria-labelledby="dataset-story-title">
    <h2 className="section__title" id="dataset-story-title">How this dataset got here</h2>
    <p>A dataset is the collection of text a model can practise on. Making one prepares text; it does not train a language model.</p>
    <ol className="dataset-story__steps" aria-label="From source text to a training dataset">
      <li><h3>1 · Choose input</h3><p>{origin}</p></li>
      <li><h3>2 · Read text</h3><p>The saved file list contains {formatCount(dataset.files.length)} {dataset.files.length === 1 ? "entry" : "entries"}. Readers take text from the chosen sources; the preview below shows the saved result.</p></li>
      <li><h3>3 · Prepare text</h3><p>{steps == null
        ? "Cleaning history was not recorded, so this page cannot say whether optional cleaning changed the text."
        : steps.length === 0 ? "No optional cleaning steps were applied in this build. Source readers may still extract or normalise text; imported text may have been prepared earlier."
          : `Recorded cleaning steps, in order: ${steps.map((step) => step.label || step.name).join(" → ")}. Open Pipeline to inspect their counts and examples.`}</p></li>
      <li><h3>4 · Split</h3><p>Training text is for practice. Validation text is held back for checks. The totals and any recorded split rule are below.</p></li>
      <li><h3>5 · Save</h3><p>The dataset is ready on this machine. Pipeline shows its saved files. It contains text, not a trained model.</p></li>
      <li><h3>6 · Turn text into numbers</h3><p>A tokeniser assigns numbers to text pieces so the model can use them.</p><Link to={`/tokenisers?dataset=${encodeURIComponent(dataset.id)}`}>Make a tokeniser</Link></li>
    </ol>
    <p className="section__note">In a real project, you also check whether you may use the sources, whether they represent the task, and whether the held-back text is too similar to the practice text. A split alone cannot establish that.</p>
  </section>;
}
