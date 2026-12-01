import type { DatasetInfo } from "../../api/types";

/** Imports can keep ordinary document cut points without setting stored_split_rows. */
export function importedSplitHistory(dataset: DatasetInfo): "kept" | "unknown" | null {
  if (dataset.processor === "spark" ||
      !dataset.sources?.some((source) => typeof source.imported_from === "string" && source.imported_from.trim())) {
    return null;
  }
  const steps = dataset.cleaning?.steps;
  if (!Array.isArray(steps)) return "unknown";
  return steps.length === 0 ? "kept" : null;
}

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
  const imported = rule?.stored_split_rows ? null : importedSplitHistory(dataset);
  if (imported === "kept") return <p className="section__note">
    The lab kept the split points from the imported documents. Any new documents were split separately with Python.
  </p>;
  if (imported === "unknown") return <p className="section__note">
    Cleaning history is unavailable, so the saved information cannot tell whether this build kept the imported split.
  </p>;
  if (!rule) return <p className="section__note">
    The original split rule was not recorded. The character totals describe the saved training and validation text.
  </p>;
  return <p className="section__note">
    {rule.rule}{showSeed && !rule.stored_split_rows && <> Split seed <code>{rule.seed ?? "none"}</code>.</>}
  </p>;
}
