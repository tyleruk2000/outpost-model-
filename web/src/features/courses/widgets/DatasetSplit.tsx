/**
 * The dataset the person's run trained on (`GET /api/datasets/{id}`): its name, sources and
 * size before the split. How much the lab held back is the step's prediction to reveal
 * (`splitCountsView`): its own counts of training and validation characters, and the
 * opening of the held-back text (`GET /api/datasets/{id}/sample?split=val`).
 */
import { useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";
import type { DatasetInfo, RunInfo } from "../../../api/types";
import { ErrorState, Loading } from "../../../components/StateViews";
import { api } from "../../../api/client";
import { formatAnswer } from "../compute";
import { datasetQuery } from "../../../api/datasetQueries";

export const runDataset = (run: RunInfo) => String(run.config.dataset_id ?? "");
const total = (dataset: DatasetInfo) => dataset.train_chars + dataset.val_chars;

/** The first `chars` characters of the dataset's held-back text. */
export function heldBackStart(id: string, chars: number, signal?: AbortSignal) {
  return api.get<{ text: string; truncated: boolean }>(`/api/datasets/${encodeURIComponent(id)}/sample?split=val&chars=${chars}`, { signal });
}

export function DatasetSize({ run }: { run: RunInfo }) {
  const dataset = useQuery(datasetQuery(runDataset(run)));
  if (dataset.isPending) return <Loading label="Reading your run's dataset" />;
  if (dataset.isError) return <ErrorState error={dataset.error} retry={() => void dataset.refetch()} />;
  const data = dataset.data;
  const sources = data.sources?.length ?? data.files.length;
  return <figure className="course-widget">
    <dl className="course-facts">
      <div><dt>Dataset</dt><dd>{data.name}</dd></div>
      <div><dt>Documents</dt><dd className="num">{formatAnswer(sources)}</dd></div>
      <div><dt>Characters in all</dt><dd className="num">{formatAnswer(total(data))}</dd></div>
    </dl>
    <figcaption>The dataset your newest run trained from scratch used, as the lab holds it now.</figcaption>
  </figure>;
}

/** Training and held-back characters as one bar cut in two, with the counts written. */
export function SplitBar({ dataset }: { dataset: DatasetInfo }): ReactNode {
  const all = total(dataset);
  const share = all > 0 ? dataset.val_chars / all : 0;
  return <div className="course-split">
    <div className="course-split__bar" aria-hidden="true">
      <span className="course-split__train" style={{ inlineSize: `${(1 - share) * 100}%` }} />
      <span className="course-split__val" style={{ inlineSize: `${share * 100}%` }} />
    </div>
    <ul className="course-feedback__list">
      <li><span className="course-split__key course-split__key--train" aria-hidden="true" /> Training text: <span className="num">{formatAnswer(dataset.train_chars)}</span> characters</li>
      <li><span className="course-split__key course-split__key--val" aria-hidden="true" /> Held back for validation: <span className="num">{formatAnswer(dataset.val_chars)}</span> characters, <span className="num">{(share * 100).toFixed(1)}%</span> of <span className="num">{formatAnswer(all)}</span></li>
    </ul>
  </div>;
}
