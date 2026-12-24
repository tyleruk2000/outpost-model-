import type { Parent, Root, RootContent } from "mdast";
import glossary from "../../../../docs/glossary.md?raw";
import { outlineHeadings } from "./guideHeadings";

const aliases = new Map<string, string>();
for (const { title, id, level } of outlineHeadings(glossary)) {
  if (level !== 3) continue;
  const [name, rest] = title.split(/ \((?=[^()]*\)$)/);
  for (const entry of [name ?? "", ...(rest?.slice(0, -1).split(",") ?? [])]) {
    const term = entry.trim().toLowerCase();
    // One-letter variables otherwise link to ordinary words like “a” in prose.
    if (term.length > 1 && !aliases.has(term)) aliases.set(term, id);
  }
}
/** The heading id of the glossary entry a term is the name or an alias of, if any. */
export function glossaryAnchor(term: string): string | undefined {
  return aliases.get(term.trim().toLowerCase());
}

const alternatives = [...aliases.keys()].sort((a, b) => b.length - a.length)
  .map(term => term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|");
const pattern = new RegExp(`(?<![\\p{L}\\p{N}_-])(?:${alternatives})(?![\\p{L}\\p{N}_-])`, "giu");

/**
 * Glossary names that are also everyday words or name other things (an API key, a run
 * ID, a built-in sample dataset, a kind of anything). Each links only in the guides
 * listed, which use it in the glossary entry's sense; elsewhere only the entry's full
 * name links ("token ID", "model kind"). Each list was made by reading every guide's
 * first use of the word (lab-43k). A new guide links none of them until it is added.
 */
export const SENSE_GUIDES: Readonly<Record<string, readonly string[]>> = {
  // The attention key, against which a query is compared.
  key: [
    "docs/learning-path.md", "docs/follow-one-example.md", "docs/tiny-laboratory.md",
    "docs/concepts/attention.md", "docs/concepts/attention-in-numpy.md", "docs/concepts/following-one-token.md",
    "docs/concepts/kv-cache.md", "docs/concepts/model-tree.md", "docs/concepts/gpu-infrastructure.md",
    "docs/inspect-model-numbers.md", "docs/reproduce-by-hand.md", "docs/inspect-training-update.md",
    "exercises/04_one_attention_head/HINTS.md", "exercises/05_causal_mask/HINTS.md",
  ],
  // A sort of model the lab trains.
  kind: ["docs/adding-a-model-kind.md"],
  // Text the model writes.
  sample: [
    "README.md", "docs/fine-tune-your-model.md", "docs/concepts/loss-and-gradients.md",
    "docs/concepts/one-training-step.md", "docs/reproduce-by-hand.md", "docs/read-training-measurements.md",
    "docs/real-world/training.md",
  ],
  // A token's number in a vocabulary.
  id: [
    "README.md", "docs/learning-path.md", "docs/walkthrough.md", "docs/build-your-own.md", "docs/standard-tools.md",
    "docs/fine-tune-your-model.md", "docs/chat-model-fine-tuning.md", "docs/follow-one-example.md",
    "docs/tiny-laboratory.md", "docs/concepts/README.md", "docs/concepts/attention-in-numpy.md",
    "docs/concepts/surprise.md", "docs/chat-and-generation.md", "docs/follow-a-chat-decision.md",
    "docs/inspect-model-numbers.md", "docs/reproduce-by-hand.md", "docs/inspect-training-inputs.md",
    "docs/inspect-training-update.md", "docs/compare-tokenisers.md", "docs/count-saved-tokens.md",
    "docs/follow-a-prediction.md", "docs/replay-saved-models.md", "docs/embedding-training.md",
    "docs/pretrained-encoders.md", "docs/real-world/README.md",
    "exercises/01_char_tokeniser/HINTS.md", "exercises/02_bpe_merge_step/HINTS.md", "exercises/03_embeddings/HINTS.md",
    "exercises/09_full_model/HINTS.md", "exercises/10_loss/HINTS.md", "exercises/12_sampling/HINTS.md",
  ],
};

const senseGuides = new Map(Object.entries(SENSE_GUIDES));

/** Link a term on its first prose occurrence. Author links and code are left alone. */
export function linkGlossary(tree: Root, sourcePath: string): void {
  if (sourcePath === "docs/glossary.md") return;
  const seen = new Set<string>();
  const linkText = (value: string): RootContent[] => {
    let previous = 0;
    const children: RootContent[] = [];
    for (const match of value.matchAll(pattern)) {
      const term = match[0];
      const id = aliases.get(term.toLowerCase());
      if (!id || seen.has(id)) continue;
      const guides = senseGuides.get(term.toLowerCase());
      if (guides && !guides.includes(sourcePath)) continue;
      seen.add(id);
      if (previous < match.index) children.push({ type: "text", value: value.slice(previous, match.index) });
      children.push({
        type: "link",
        url: `${"../".repeat(sourcePath.split("/").length - 1)}docs/glossary.md#${encodeURIComponent(id)}`,
        children: [{ type: "text", value: term }],
      });
      previous = match.index + term.length;
    }
    if (previous < value.length) children.push({ type: "text", value: value.slice(previous) });
    return children;
  };
  const walk = (parent: Parent) => {
    parent.children = parent.children.flatMap(node => {
      if (node.type === "text") return linkText(node.value);
      if ("children" in node && node.type !== "heading" && node.type !== "link" && node.type !== "linkReference") walk(node);
      return [node];
    });
  };
  walk(tree);
}
