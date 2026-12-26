import { useId, type ReactNode } from "react";
import { Link } from "react-router";
import type { DatasetInfo, SparkDatasetReceipt } from "../../api/types";
import { formatCount } from "../../components/format";
import { guideHref } from "../../content/guideSlugs";
import { hubSplitRule, importedSplitHistory } from "./DatasetSplitNote";
import "./processor.css";

const sha256 = /^[a-f0-9]{64}$/;
// This is the rule emitted by records.SPLIT_RULE. A fraction alone leaves the selection unknown.
const ordinaryRule = "The last 10% of each document, by characters, is held back for validation.";

function validReceipt(receipt: DatasetInfo["processor_receipt"]): receipt is SparkDatasetReceipt {
  if (receipt?.schema_version !== 1 || receipt.engine !== "spark") return false;
  return typeof receipt.engine_version === "string" && receipt.engine_version.trim().length > 0 &&
    [receipt.documents, receipt.train_chars, receipt.validation_chars].every(count => Number.isSafeInteger(count) && count >= 0) &&
    Number.isFinite(receipt.elapsed_seconds) && receipt.elapsed_seconds >= 0 &&
    [receipt.source_sha256, receipt.output_sha256].every(digest => typeof digest === "string" && sha256.test(digest));
}

function SparkReceipt({ receipt }: { receipt: SparkDatasetReceipt }) {
  const id = useId();
  return <section className="processor-flow__receipt" aria-labelledby={id}>
    <h4 id={id}>Saved Spark receipt</h4>
    <dl className="pipeline__facts">
      <div><dt>Engine</dt><dd>Apache Spark {receipt.engine_version}</dd></div>
      <div><dt>Retained documents</dt><dd className="num">{formatCount(receipt.documents)}</dd></div>
      <div><dt>Training characters</dt><dd className="num">{formatCount(receipt.train_chars)}</dd></div>
      <div><dt>Validation characters</dt><dd className="num">{formatCount(receipt.validation_chars)}</dd></div>
      <div><dt>Spark stage</dt><dd className="num">{receipt.elapsed_seconds} s</dd></div>
    </dl>
    <p className="section__note">These counts exclude the separators the lab adds between documents when writing the records.
      The time covers the Spark stage only. The whole build also includes reading, cleaning and writing.
      CPU, GPU and memory use are separate measurements.</p>
    <details>
      <summary>Source and output digests</summary>
      <dl className="pipeline__hashes">
        <div><dt>Prepared input SHA-256</dt><dd><code>{receipt.source_sha256}</code></dd></div>
        <div><dt>Split output SHA-256</dt><dd><code>{receipt.output_sha256}</code></dd></div>
      </dl>
    </details>
  </section>;
}

function preparationSplit(dataset: DatasetInfo, spark: boolean, hasSparkReceipt: boolean) {
  const rule = dataset.split_rule;
  if (dataset.converted) return {
    title: "Keep both saved splits",
    note: "Conversion kept the saved training and validation text and wrote it as records.",
    detail: "Existing training and validation text went straight into the corresponding records. Where original document boundaries could not be recovered, the converter stored a whole split as one document.",
    example: "If old files already kept 75 practice characters and 25 for checking, conversion preserves that text on each side.",
  };
  if (rule?.stored_split_rows === true) return {
    title: "Keep imported splits",
    note: "The lab kept the imported training and validation rows. Any new documents were split separately with Python.",
    detail: "Imported rows keep their existing split labels. For new documents, Python uses the final tenth of each prepared document by character count, rounded down.",
    example: "An imported validation row stays with validation. If a new 100-character note is added, its final 10 characters go to validation too.",
  };
  const imported = importedSplitHistory(dataset);
  if (imported === "kept") return {
    title: "Keep imported split points",
    note: "This build used the imported documents’ saved split points. Any new documents were split separately with Python.",
    detail: "An imported document keeps the amount of text assigned to each split in the export. Python splits any new documents using the final tenth by character count, rounded down.",
    example: "If an imported note already had 75 practice characters and 25 for checking, those parts keep their existing assignments.",
  };
  if (!hasSparkReceipt && imported !== "unknown" && rule?.hub_unit === "row" && rule.rule.startsWith(`${ordinaryRule} `) &&
      rule.unit === "document" && rule.validation_fraction === 0.1 && rule.seed === null) return {
    title: "Split with Python, Hub rows whole",
    note: null,
    detail: "Python holds back the final tenth of each prepared document by character count, rounded down. A Hugging Face Hub split is different: each row is a document of its own, and the last rows go to validation whole, from the row boundary nearest the start of the last tenth of the rows’ characters. With two rows or more, at least one row trains and one is held back. A split of one row goes to training.",
    example: "A Hub split of 20 rows of equal length supplies its first 18 rows for practice and its last 2 rows for checking.",
  };
  if (hasSparkReceipt || (imported !== "unknown" && rule?.rule === ordinaryRule &&
      rule.unit === "document" && rule.validation_fraction === 0.1 && rule.seed === null)) {
    const processor = spark ? "Spark" : "Python";
    const oldHub = !hasSparkReceipt && hubSplitRule(dataset, rule) === "split";
    return {
      title: `Split with ${processor}`,
      note: null,
      detail: `${processor} holds back the final tenth of each prepared document by character count, rounded down. The start of that document goes to training. With fewer than ten characters, the whole document goes to training.${oldHub ? " This dataset kept each Hugging Face Hub split as one document, so its held-back part is the end of the split’s text and can start partway through a row." : ""}`,
      example: "A prepared document of 100 characters supplies its first 90 for practice and the final 10 for checking.",
    };
  }
  return {
    title: "Inspect saved splits",
    note: imported === "unknown" ? "See the saved split totals under Records on disk."
      : rule?.rule ? "See the saved split rule and totals under Records on disk."
        : "The original split rule is unavailable. The saved training and validation text can still be inspected.",
    detail: imported === "unknown"
      ? "Cleaning history is unavailable, so the saved information cannot tell whether this build kept the imported split."
      : "The text is already assigned to training and validation. The current character counts cannot tell us how those assignments were made.",
    example: "Two datasets could both show 90 practice characters and 10 held back, even if one used whole documents and the other took portions.",
  };
}

function StageHelp({ group, title, children }: { group: string; title: string; children: ReactNode }) {
  return <details className="processor-flow__help" name={group}>
    <summary>{title}</summary>
    <div>{children}</div>
  </details>;
}

function PreparationSteps({ dataset, spark, hasSparkReceipt }: {
  dataset: DatasetInfo;
  spark: boolean;
  hasSparkReceipt: boolean;
}) {
  const group = useId();
  const split = preparationSplit(dataset, spark, hasSparkReceipt);
  const cleaningSteps = dataset.cleaning?.steps;
  return <>
    <ol className="processor-flow__steps" aria-label="Text preparation steps">
      <li><h4>Extract</h4><p>Read the text the lab can use from each source.</p></li>
      <li><h4>Clean</h4><p>Apply the chosen rules to decide what text to keep.</p></li>
      <li><h4>{split.title}</h4><p>Training supplies practice text. Validation holds text back for checking.</p></li>
      <li><h4>Save records</h4><p>Make the text available to the data viewer and tokenisers.</p></li>
    </ol>
    {split.note && <p className="section__note">{split.note}</p>}
    <div className="processor-flow__details">
      <StageHelp group={group} title="How extraction works">
        <p>The lab reads each supported source into plain text for cleaning. It decodes plain files, reads HTML text without tags, scripts or styles,
          and reads the existing text layer in PDFs. A scan without a text layer yields no text. Check the skip reason or reading error.</p>
        <p><strong>Illustrative example.</strong> An HTML heading written as <code>&lt;h1&gt;River level&lt;/h1&gt;</code> gives the words
          “River level” in the extracted text.</p>
        <p>Real projects check extracted samples for missing captions or reading-order errors before those errors become practice examples.
          See <strong>Source documents</strong> below for what was kept and <strong>Overview</strong> for any skip reasons.</p>
        <p><Link to={guideHref("docs/data-pipeline.md", "1-sources")}>Read about sources and extraction</Link></p>
      </StageHelp>
      <StageHelp group={group} title="How cleaning works">
        <p>Extracted documents go in. The selected rules work through parts of each document separated by blank lines.
          The text that remains goes to the split. Without any selected rules, the extracted text passes through unchanged.</p>
        <p>{cleaningSteps?.length ? "The Cleaning funnel below shows the recorded rules and their effects."
          : cleaningSteps ? "No cleaning rules were recorded for this dataset."
          : "Cleaning history is unavailable for this dataset."}</p>
        <p><strong>Illustrative example.</strong> With the exact-duplicate rule selected, a second copy of a paragraph can be dropped.
          A useful repeated instruction can disappear too.</p>
        <p>Real projects check before-and-after samples. Repeated material can dominate practice, while collapsing spaces can damage
          indentation in code. Check any recorded examples in <strong>Cleaning funnel</strong>.</p>
        <p><Link to={guideHref("docs/data-pipeline.md", "2-cleaning")}>Read about the cleaning rules</Link></p>
      </StageHelp>
      <StageHelp group={group} title="How splitting works">
        <p>{split.detail}</p>
        <p><strong>Illustrative example.</strong> {split.example}</p>
        <p>Validation gives the model held-back tokens to predict without updating its weights. Similar passages on both sides
          can make the check easier than the intended task. That is one form of data leakage.</p>
        <p>Real projects can hold back whole documents, put all versions of a manual on one side, or train on older material and check
          on newer material. Look at <strong>Records on disk</strong> for the saved totals or open <strong>View data</strong> to read either split.</p>
        <p><Link to={guideHref("docs/real-world/data-workflow.md", "split-by-what-would-actually-be-new")}>Read about whole-document, group and time splits</Link>
          {" · "}<Link to={guideHref("docs/data-pipeline.md", "3-records-the-dataset-on-disk")}>Read the lab’s ordinary split rule</Link></p>
      </StageHelp>
      <StageHelp group={group} title="How saving works">
        <p>The saved training and validation text is ready for browsing and later tokenisation. In the lab’s current record format,
          a row can keep the text, its split and where it came from. Some older records have less source detail.</p>
        <p><strong>Illustrative example.</strong> A saved row might hold “River level fell overnight” with the name of its notebook
          and the character position where the passage begins.</p>
        <p>Real projects save the links back to each source. Losing those links makes it harder to check a questionable example or repeat the preparation.
          See <strong>Records on disk</strong> for this dataset’s storage and <strong>View data</strong> for the text.</p>
        <p>Preparing a dataset leaves any existing model’s weights unchanged. The model learns later when you start a training run.</p>
        <p><Link to={guideHref("docs/data-pipeline.md", "3-records-the-dataset-on-disk")}>Read about the saved records</Link></p>
      </StageHelp>
    </div>
  </>;
}

export function PipelineProcessor({ dataset }: { dataset: DatasetInfo }) {
  const id = useId();
  const spark = dataset.processor === "spark";
  const receipt = dataset.processor_receipt;
  const hasSparkReceipt = spark && validReceipt(receipt);
  return <section className="pipeline__stage processor-flow" aria-labelledby={id}>
    <h3 id={id}>Text preparation</h3>
    <p>Saved processor <strong>{spark ? "Apache Spark (local)" : "Python (default)"}</strong></p>
    <PreparationSteps dataset={dataset} spark={spark} hasSparkReceipt={hasSparkReceipt} />
    {spark && (hasSparkReceipt ? <SparkReceipt receipt={receipt} /> :
      <p className="section__note">Spark receipt unavailable.</p>)}
  </section>;
}
