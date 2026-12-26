import { Fragment } from "react";
import { Link } from "react-router";
import type { DatasetInfo } from "../../api/types";
import { formatCount } from "../../components/format";
import { datasetStateLabel } from "../../api/datasetQueries";

export function ReadyDatasetOption({ item }: { item: DatasetInfo }) {
  return <option value={item.id}>
    {item.name} (Ready{item.private ? ", private" : ""} · {formatCount(item.train_chars)} training characters)
  </option>;
}

/** Keep unready datasets out of a picker while giving each a way back to its build. */
export function UnavailableDatasets({ items, hasReady = true }: { items: DatasetInfo[]; hasReady?: boolean }) {
  if (!items.length) return null;
  return <span className="field__help">
    {hasReady && <>{items.length === 1 ? "1 more dataset is" : `${formatCount(items.length)} more datasets are`} not ready. </>}
    {items.map((item, i) => <Fragment key={item.id}>
      {i > 0 && " · "}
      <Link to={`/datasets/${encodeURIComponent(item.id)}`}>{item.name} ({datasetStateLabel(item)})</Link>
    </Fragment>)}
    {items.some(item => item.source_availability?.connected === false) &&
      <> Reconnect the original source drive or folder to use its dataset again. Open the dataset to see which source needs attention.</>}
  </span>;
}
