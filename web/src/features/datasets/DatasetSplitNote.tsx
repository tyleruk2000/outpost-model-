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

/**
 * How a dataset's Hugging Face Hub splits were split (records.split_rule): "row" when
 * its rule records `hub_unit: "row"` (each row a document, the last rows held back
 * whole); "split" for a Hub dataset made before that record existed, which kept each
 * split as one document cut at its last tenth; null when it read no Hub split, or when
 * conversion, an import or Spark decided its split instead.
 */
export function hubSplitRule(dataset: DatasetInfo, rule = dataset.split_rule): "row" | "split" | null {
  if (rule?.hub_unit === "row") return "row";
  if (!dataset.sources?.some((source) => source.type === "hub" && !source.imported_from)) return null;
  if (dataset.converted || rule?.stored_split_rows || dataset.processor === "spark" || importedSplitHistory(dataset)) return null;
  return "split";
}

/** The label an old Hub dataset carries: the rule it was made with, and why its scores stand apart. */
export function OldHubRuleNote() {
  return <p className="note">
    <strong>Hub split as one document.</strong> This dataset was made before the lab read each Hugging Face Hub row as a
    document of its own, so it kept the split as one document and held back the last tenth of its text, which can start
    partway through a row. Its validation scores are not comparable with a dataset made from the same Hub split with whole
    rows held back, because the two hold back different text.
  </p>;
}

/** Conversion checks that both saved split texts survive. Its default rule in the
 * manifest cannot establish the original file boundaries (records.old_parts). */
export function DatasetSplitNote({ dataset, rule = dataset.split_rule, showSeed = false }: {
  dataset: DatasetInfo;
  rule?: DatasetInfo["split_rule"];
  showSeed?: boolean;
}) {
  return <>
    <SplitRuleText dataset={dataset} rule={rule} showSeed={showSeed} />
    {hubSplitRule(dataset, rule) === "split" && <OldHubRuleNote />}
  </>;
}

function SplitRuleText({ dataset, rule, showSeed }: {
  dataset: DatasetInfo;
  rule: DatasetInfo["split_rule"];
  showSeed: boolean;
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
