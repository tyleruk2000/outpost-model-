import type { DatasetInfo } from "../../api/types";

/** Conversion checks that both saved split texts survive. Its default rule in the
 * manifest cannot establish the original file boundaries (records.old_parts). */
export function DatasetSplitNote({ dataset, rule = dataset.split_rule, showSeed = false }: {
  dataset: DatasetInfo;
  rule?: DatasetInfo["split_rule"];
  showSeed?: boolean;
}) {
  if (dataset.converted) return <p className="section__note">
    Conversion preserved the training and validation text. Where the original document boundaries could not be recovered,
    the converter stored the whole split as one document.
  </p>;
  if (!rule) return <p className="section__note">
    The original split rule was not recorded. The character totals describe the saved training and validation text.
  </p>;
  return <p className="section__note">
    {rule.rule}{showSeed && !rule.stored_split_rows && <> Split seed <code>{rule.seed ?? "none"}</code>.</>}
  </p>;
}
