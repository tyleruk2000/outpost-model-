import { ResourceList } from "../../components/SeeElsewhere";
import type { ResourceLink } from "../../content/resources";

// These are the pages checked for docs/data-pipeline.md and the Task 37 report.
const entries: ResourceLink[] = [
  {
    title: "MosaicML Streaming", href: "https://github.com/mosaicml/streaming", checked: "2026-11-29",
    what: "A library for reading training data from cloud storage.",
    look: "See how a loader streams shards from object storage during training.",
    when: "Use it to explore how a dataset can be shared across machines.",
  },
  {
    title: "DataTrove", href: "https://github.com/huggingface/datatrove", checked: "2026-11-29",
    what: "A toolkit for processing text collections.",
    look: "Look at the filtering and duplicate-removal stages for large text collections.",
    when: "Use it to follow how a corpus is cleaned in pieces.",
  },
  {
    title: "Apache Arrow in Datasets", href: "https://huggingface.co/docs/datasets/about_arrow", checked: "2026-11-29",
    what: "An introduction to the format behind the Datasets library.",
    look: "Read how Hugging Face Datasets maps columnar data from disk.",
    when: "Use it to explore how readers access stored records.",
  },
  {
    title: "WebDataset", href: "https://github.com/webdataset/webdataset", checked: "2026-11-29",
    what: "A way to organise and read training samples in tar archives.",
    look: "See how readers take samples sequentially from numbered tar files.",
    when: "Use it to compare formats for images, audio and text.",
  },
  {
    title: "nanoGPT data preparation", href: "https://raw.githubusercontent.com/karpathy/nanoGPT/master/data/openwebtext/prepare.py", checked: "2026-11-29",
    what: "The script that prepares OpenWebText for nanoGPT.",
    look: "Find the code that writes token ids into a binary file using a NumPy memory map.",
    when: "Use it to compare how a training split becomes bytes on disk.",
  },
  {
    title: "DVC", href: "https://dvc.org/doc", checked: "2026-11-29",
    what: "A version control tool for data.",
    look: "Read how teams keep track of versions of their training data.",
    when: "Use it to trace a result back to the data behind it.",
  },
];

export function PipelineResources() {
  return (
    <aside className="elsewhere" aria-label="See elsewhere">
      <p className="elsewhere__heading">See elsewhere</p>
      <ResourceList entries={entries} compact />
    </aside>
  );
}
