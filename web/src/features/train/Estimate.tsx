/**
 * What the settings will train: the model's size and the device it will use, as the
 * server works them out (`POST /api/kinds/{id}/estimate`), the disk its checkpoints and
 * snapshots will take, what the steps come to against the training text (in epochs, or
 * times the text for random windows), and a rough guess at how long it takes.
 */

import { Link } from "react-router";
import { ApiError } from "../../api/client";
import type { Device, DiskEstimate, KindEstimate } from "../../api/types";
import { formatBytes, formatCount } from "../../components/format";
import { guideHref } from "../guides/guideSlugs";
import { estimateTrainingSeconds, formatDuration, type TrainingShape } from "./estimateHelpers";

export interface EstimateProps {
  /** The shape and run length, or null while a setting is not valid. */
  shape: TrainingShape | null;
  /** The chosen tokeniser's vocabulary size, if one is chosen. */
  vocabSize: number | null;
  /** The server's answer for the settings, once it has come. */
  estimate: KindEstimate | undefined;
  /** The server's refusal of the settings, if it refused them. */
  error: unknown;
  /** The device the run will use: the one chosen, or the server's answer for Auto; null until it is known. */
  device: Device | null;
  /** Why "auto" chose `device`, when the device is "auto". */
  autoNote?: string | null;
  /** True while `estimate` is the answer for the settings before the last change, and the new one is on its way. */
  updating?: boolean;
}

function plural(count: number, one: string, many: string): string {
  return `${formatCount(count)} ${count === 1 ? one : many}`;
}

function DiskLine({ disk }: { disk: DiskEstimate }) {
  const checkpoints = `${plural(disk.checkpoints, "checkpoint", "checkpoints")}, ${formatBytes(disk.checkpoint_bytes)}`;
  const snapshots = disk.snapshots > 0 ? `${plural(disk.snapshots, "snapshot", "snapshots")}, ${formatBytes(disk.snapshot_bytes)}` : "no snapshots";
  return (
    <p className="estimate__line" data-testid="estimate-disk">
      On disk: {checkpoints}; {snapshots}. <strong>{formatBytes(disk.total_bytes)}</strong> in all, besides the metrics, which are small beside them.
    </p>
  );
}

export function Estimate({ shape, vocabSize, estimate, error, device, autoNote = null, updating = false }: EstimateProps) {
  let body;
  if (vocabSize === null) body = <p className="estimate__note">Choose a tokeniser to see an estimate: its vocabulary sets the embedding's size.</p>;
  else if (!shape) body = <p className="estimate__note">Correct the settings marked to see an estimate.</p>;
  else if (error) {
    body = (
      <div className="estimate__refusal">
        <p>{error instanceof Error ? error.message : "The server could not estimate these settings."}</p>
        {error instanceof ApiError && error.hint ? <p className="estimate__note">{error.hint}</p> : null}
      </div>
    );
  } else if (!estimate) body = <p className="estimate__note">Working it out…</p>;
  else if (updating) {
    body = (
      <>
        <p className="estimate__note">Previous estimate</p>
        {estimate.parameters !== null && <p className="estimate__number"><span className="num">{formatCount(estimate.parameters)}</span> parameters</p>}
        {estimate.disk && <DiskLine disk={estimate.disk} />}
      </>
    );
  }
  else if (estimate.parameters === null) body = <p className="estimate__note">The server cannot yet say how big this model will be.</p>;
  else {
    const tokensPerStep = shape.batch_size * shape.block_size;
    body = (
      <>
        <p className="estimate__number">
          <span className="num">{formatCount(estimate.parameters)}</span> parameters
        </p>
        <p className="estimate__line">
          These are adjustable numbers inside the model, such as weights and biases. Training changes them as the model practises
          guessing the next piece of text. <Link to={guideHref("docs/concepts/parameters.md")}>What are parameters?</Link>
        </p>
        <p className="estimate__line">
          {shape.n_layer} {shape.n_layer === 1 ? "layer" : "layers"} of width {shape.n_embd}, a vocabulary of {formatCount(vocabSize)} tokens,
          reading up to {formatCount(shape.block_size)} tokens at once.
        </p>
        <p className="estimate__line">
          Each step learns from {formatCount(shape.batch_size)} × {formatCount(shape.block_size)} = {formatCount(tokensPerStep)} tokens;{" "}
          {formatCount(shape.steps)} steps see {formatCount(tokensPerStep * shape.steps)} in all.
        </p>
        {device ? (
          <p className="estimate__line">
            Training takes <strong>{formatDuration(estimateTrainingSeconds(shape, estimate.parameters, device))}</strong> on the {device}, as a rough
            guess from the model's size. The run shows its real speed in tokens per second.
          </p>
        ) : null}
        {estimate.data?.summary ? (
          <p className="estimate__line" data-testid="estimate-data">
            {estimate.data.summary}
          </p>
        ) : null}
        {autoNote ? <p className="estimate__line">{autoNote}</p> : null}
        {estimate.disk ? <DiskLine disk={estimate.disk} /> : null}
      </>
    );
  }
  return (
    <section className="estimate" data-testid="estimate" aria-label="What this will train">
      <div className="estimate__head">
        <h2 className="estimate__title">What this will train</h2>
        {/* Said in words as well as by the fading, so a screen reader hears it too. The
            live region is always there, so the words are announced when they appear. */}
        <span className="estimate__updating" role="status">
          {updating ? "Updating…" : ""}
        </span>
      </div>
      <div className={updating ? "estimate__body estimate__body--stale" : "estimate__body"} aria-busy={updating}>{body}</div>
    </section>
  );
}
