import { useId } from "react";
import type { DatasetInfo, SparkDatasetReceipt } from "../../api/types";
import { formatCount } from "../../components/format";
import "./processor.css";

const sha256 = /^[a-f0-9]{64}$/;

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

function PreparationSteps({ dataset, spark }: { dataset: DatasetInfo; spark: boolean }) {
  if (dataset.converted) return <p className="section__note">Conversion kept the saved training and validation text and wrote it as records.</p>;
  if (dataset.split_rule?.stored_split_rows === true) return <p className="section__note">
    The lab kept the imported training and validation rows. Any new documents were split separately with Python.
  </p>;
  const rule = dataset.split_rule?.rule;
  if (!spark && (typeof rule !== "string" || !rule.trim())) return <p className="section__note">
    The original split rule is unavailable. The saved training and validation text can still be inspected.
  </p>;
  return <>
    <ol className="processor-flow__steps" aria-label="Text preparation steps">
      <li><h4>Extract</h4><p>Read the text the lab can use from each source.</p></li>
      <li><h4>Clean</h4><p>Apply the chosen rules to decide what text to keep.</p></li>
      <li><h4>Split with {spark ? "Spark" : "Python"}</h4><p>Keep training text and hold back text for checking predictions.</p></li>
      <li><h4>Save records</h4><p>Make the text available to the data viewer and tokenisers.</p></li>
    </ol>
    <p className="section__note">Both processors feed the lab’s usual records. Training starts later, when you choose to start a run.</p>
  </>;
}

export function PipelineProcessor({ dataset }: { dataset: DatasetInfo }) {
  const id = useId();
  const spark = dataset.processor === "spark";
  const receipt = dataset.processor_receipt;
  return <section className="pipeline__stage processor-flow" aria-labelledby={id}>
    <h3 id={id}>Text preparation</h3>
    <p>Saved processor <strong>{spark ? "Apache Spark (local)" : "Python (default)"}</strong></p>
    <PreparationSteps dataset={dataset} spark={spark} />
    {spark && (validReceipt(receipt) ? <SparkReceipt receipt={receipt} /> :
      <p className="section__note">Spark receipt unavailable.</p>)}
  </section>;
}
