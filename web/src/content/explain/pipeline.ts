import type { ExplainEntry, PipelineTopic } from "../explain";

export const entries: Record<PipelineTopic, ExplainEntry> = {
  data_pipeline: {
    title: "From a document to a record",
    body: [
      "Each source supplies documents. The lab counts the passages that enter and leave each chosen cleaning step. Each step keeps up to three examples. A long passage shows its first 200 characters and an ellipsis, so a change can fall beyond the excerpt.",
      "The lab splits the cleaned text and writes passages in rows. Parquet stores each column together, so a reader can ask for just the text. The source and document columns let you trace a passage back to the input. The position is measured in characters from the start of its document.",
      "Read the first training and validation rows. In an ordinary build the last tenth of each document is held back by character count, so even a single document can supply both splits. A conversation for fine-tuning can instead have a list of messages with roles. A chat template turns those turns into one sequence for the model.",
    ].join("\n\n"),
    excerpt: "dataset_record",
  },
  shards: {
    title: "From bytes to a training batch",
    body: [
      "A tokeniser gives each piece of text a number. The lab stores a split's numbers in order across binary files called shards. Each id takes two bytes for a vocabulary of up to 65,536 tokens, or four for a larger vocabulary. The least significant byte comes first.",
      "Read a row of the byte table from left to right. It shows the bytes taken from the file, the integer they encode and the corresponding token text if the tokeniser is available.",
      "The loader takes a window of token ids as inputs. Its targets start one token later, so each input position has a next token to predict. A batch stacks these windows into rows. Random windows may overlap. Epoch sampling shuffles non-overlapping input windows, changes the starting offset each pass and drops incomplete batches.",
    ].join("\n\n"),
    excerpt: "get_batch",
  },
  data_versioning: {
    title: "How a run identifies its data",
    body: [
      "The manifest records each split and how it was made. A file hash identifies the file's bytes. A split's text hash identifies its text in order, including the separators between documents.",
      "The dataset fingerprint combines the split text hashes, the cleaning steps and the split rule. Rewriting the same split texts as Parquet can preserve that fingerprint even when the files have different bytes.",
      "New runs record the fingerprint and the tokeniser hash. The record lets you check the training data later. Compare the hashes in Files and hashes before and after rebuilding a dataset.",
    ].join("\n\n"),
  },
};
