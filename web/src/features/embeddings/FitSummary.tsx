import type { EmbeddingInputEvidence } from "../../api/types";
import { formatCount } from "../../components/format";

export function FitSummary({ evidence }: { evidence: EmbeddingInputEvidence }) {
  return <div className="corpus-stack">
    <p>{formatCount(evidence.vocab_size)} entries in the fitted character table, including one padding entry and one unknown token.</p>
    <p>Fitted on all {evidence.splits.train.passages} Train passages and {evidence.eligible_training_queries} eligible Train questions before cutting inputs to their first 64 pieces.
      The updates can draw from {evidence.used_training_passages} of those passages.</p>
    <details>
      <summary>Exact fitted input identity</summary>
      <dl className="corpus-data">
        <dt>Corpus ID</dt><dd><code>{evidence.corpus_id}</code></dd>
        <dt>Character table SHA-256</dt><dd><code>{evidence.tokeniser_sha256}</code></dd>
        <dt>Fit record SHA-256</dt><dd><code>{evidence.fit_sha256}</code></dd>
        <dt>Training manifest SHA-256</dt><dd><code>{evidence.train_manifest_sha256}</code></dd>
      </dl>
    </details>
  </div>;
}

