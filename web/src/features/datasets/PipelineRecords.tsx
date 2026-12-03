import { formatBytes, formatCount } from "../../components/format";
import type { DatasetInfo } from "../../api/types";
import { DatasetSplitNote } from "./DatasetSplitNote";
import type { ParquetStage } from "./pipelineTypes";

export function PipelineRecords({ dataset, stage }: { dataset: DatasetInfo; stage: ParquetStage }) {
  return (
    <>
      <p>Parquet files <span className="num">{formatCount(stage.files.length)}</span> · Size on disk <span className="num">{formatBytes(stage.bytes)}</span></p>
      <p className="section__note">These files hold the prepared training and validation text before tokenisation. Each row holds a passage from one document. File size measures stored bytes, while the split totals count characters, including separators between documents.</p>
      <DatasetSplitNote dataset={dataset} rule={stage.split_rule} showSeed />
      {Object.entries(stage.splits).map(([split, totals]) => {
        const example = stage.examples[split];
        const row = example?.row;
        return (
          <section key={split} className="pipeline__sample" aria-label={split + " records"}>
            <h4>{split === "train" ? "Training" : split === "validation" ? "Validation" : split} records</h4>
            <p>Rows <span className="num">{formatCount(totals.rows)}</span> · Characters <span className="num">{formatCount(totals.chars)}</span></p>
            {example && row ? (
              <>
                <p>First row in <code>{example.file}</code>. The source and document indexes start at zero. Source index 0 is the first source.
                  The start character counts from zero within the prepared document. The row supplies text for encoding.</p>
                <dl className="pipeline__facts">
                  <div><dt>Document</dt><dd><code>{row.doc}</code></dd></div>
                  <div><dt>Document index</dt><dd className="num">{row.doc_index}</dd></div>
                  <div><dt>Source index</dt><dd className="num">{row.source}</dd></div>
                  <div><dt>Start character</dt><dd className="num">{formatCount(row.position)}</dd></div>
                  <div><dt>Row characters</dt><dd className="num">{formatCount(row.chars)}</dd></div>
                </dl>
                {row.text ? <pre className="preview" tabIndex={0}>{row.text}</pre> : <p>This row holds empty text.</p>}
              </>
            ) : <p>No example row was recorded for this split.</p>}
          </section>
        );
      })}
      <details>
        <summary>Files and hashes</summary>
        <dl className="pipeline__hashes">
          {Object.entries(stage.splits).map(([split, totals]) => <div key={split}><dt>{split} text SHA-256</dt><dd><code>{totals.text_sha256}</code></dd></div>)}
          {stage.files.map((file) => (
            <div key={file.path}>
              <dt><code>{file.path}</code></dt>
              <dd>Split {file.split} · Rows <span className="num">{formatCount(file.rows)}</span> · <span className="num">{formatBytes(file.bytes)}</span><br />
                File SHA-256 <code>{file.sha256}</code>
              </dd>
            </div>
          ))}
        </dl>
      </details>
    </>
  );
}
