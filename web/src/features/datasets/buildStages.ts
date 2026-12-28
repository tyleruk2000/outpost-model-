/**
 * A dataset build's stages as the server records them (`build_report.py` `Stage`), in the order
 * `builds.py` runs them: sources, read, then Spark's split for the Spark processor only, then
 * publish. Their names and what each does, shared by the build report's table and its flow.
 */
import type { DatasetBuildReport } from "../../api/types";

export type BuildStage = DatasetBuildReport["stages"][number]["stage"];

/** The order `builds.py` `_build` records them in; "spark" only when the processor is Spark. */
export const BUILD_STAGES: readonly BuildStage[] = ["sources", "read", "spark", "publish"];

export const stageNames: Record<BuildStage, string> = { sources: "Collect sources", read: "Extract, clean and split", spark: "Split with Spark", publish: "Save records" };
export const stageMeaning: Record<BuildStage, string> = {
  sources: "Locate or prepare the selected sources so the reader can open them.",
  read: "Read usable text, apply the selected cleaning rules and prepare the saved splits.",
  spark: "Use the optional local Spark processor to split the prepared documents.",
  publish: "Flush the prepared files and publish the ready dataset.",
};

/** A stage's name for this build: with Spark, the read stage only extracts and cleans. */
export const stageName = (stage: BuildStage, processor: DatasetBuildReport["processor"]) =>
  processor === "spark" && stage === "read" ? "Extract and clean" : stageNames[stage];

/** What a stage did for this build, in words. */
export const stageWhat = (stage: BuildStage, processor: DatasetBuildReport["processor"]) =>
  processor === "spark" && stage === "read" ? "Read and clean documents before the Spark split."
    : stage === "spark" ? "Split documents with Spark, then turn its output into the lab’s prepared records." : stageMeaning[stage];
