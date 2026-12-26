/** Explain only the history present in the saved dataset record. */
import { Link } from "react-router";
import type { DatasetInfo } from "../../api/types";
import { formatCount } from "../../components/format";
import { LearningFlow } from "../../components/LearningFlow";
import { datasetIsReady } from "../../api/datasetQueries";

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
  const originLabel = imported ? "Includes imported text" : sample ? "Built-in sample"
    : sources.length === 1 ? sources[0]!.label
      : sources.length > 1 ? `${formatCount(sources.length)} recorded sources`
      : dataset.source_dir ? "Saved source folder" : "Source history unavailable";
  const fileCount = `${formatCount(dataset.files.length)} saved file ${dataset.files.length === 1 ? "entry" : "entries"}`;
  const cleaning = steps == null
    ? "Cleaning history was not recorded, so this page cannot say whether optional cleaning changed the text."
    : steps.length === 0 ? "No optional cleaning steps were applied in this build. Source readers may still extract or normalise text; imported text may have been prepared earlier."
      : `Recorded cleaning steps, in order: ${steps.map((step) => step.label || step.name).join(" → ")}. Open Pipeline to inspect their counts and examples.`;
  return <section className="section dataset-story" aria-labelledby="dataset-story-title">
    <h2 className="section__title" id="dataset-story-title">How this dataset got here</h2>
    <LearningFlow label="From source text to a training dataset" steps={[
      { visual: "text", label: "Source", detail: originLabel, why: "" },
      { visual: "lookup", label: "Read", detail: fileCount, why: "" },
      { visual: "adjust", label: "Prepare", detail: steps == null ? "Cleaning history unavailable" : steps.length
        ? `${formatCount(steps.length)} recorded cleaning ${steps.length === 1 ? "step" : "steps"}` : "No optional cleaning", why: "" },
      { visual: "split", label: "Split and save", why: "",
        detail: typeof dataset.train_chars === "number" && typeof dataset.val_chars === "number"
          ? `${formatCount(dataset.train_chars)} practice and ${formatCount(dataset.val_chars)} held-back characters`
          : "Practice text and held-back text" },
    ]} />
    <div><Link className="button" to={`/datasets/${encodeURIComponent(dataset.id)}?view=data`}>Read the saved text</Link></div>
    <details className="dataset-story__history">
      <summary>Read the build history</summary>
      <div className="dataset-story__detail">
        <p>A dataset is the collection of text a model can practise on. Later, training uses this prepared text to adjust the model.</p>
        <p><strong>Source.</strong> {origin}</p>
        <p><strong>Reading.</strong> Readers take text from the chosen sources. The preview below shows the saved result.</p>
        <p><strong>Preparation.</strong> {cleaning}</p>
        <p><strong>Saved text.</strong> Pipeline shows the files. The saved training and validation totals are below.</p>
        <p>In a real project, check whether you may use the sources, whether they represent the task, and whether the held-back text is too similar to the practice text.</p>
      </div>
    </details>
  </section>;
}
