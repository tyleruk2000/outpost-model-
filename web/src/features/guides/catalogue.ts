import guideGroups from "./guideCatalogue.json";
import { guideSlug } from "../../content/guideSlugs";
import { guideTitle } from "../../content/guideHeadings";

const TEXTS = import.meta.glob<string>([
  "../../../../README.md",
  "../../../../CONTRIBUTING.md",
  "../../../../THIRD-PARTY.md",
  "../../../../docs/**/*.md",
  "!../../../../docs/superpowers/**",
  // Literal folders, not "**": the example folders hold local virtual environments
  // whose packages ship their own Markdown. server/tests/test_guides.py checks that every
  // reader Markdown file in the repository is listed in guideCatalogue.json;
  // catalogue.test.ts checks that every listed path is matched here.
  "../../../../examples/README.md",
  "../../../../examples/{standard_tools,classic_models,embeddings,embeddings/minilm,hub_models,data_tools/spark,data_tools/delta,data_tools/mlflow,data_tools/airflow}/README.md",
  "../../../../exercises/README.md",
  "../../../../exercises/*/HINTS.md",
  "../../../../runtime/{recorder,chat_tuning,chat_tuning_device,chat_notes,hub_models,mistral_lora}/README.md",
], { eager: true, query: "?raw", import: "default" });

export interface GuideEntry {
  sourcePath: string;
  slug: string;
  title: string;
  text: string;
  searchText: string;
}

const REPOSITORY = "../../../../";
export const readerPaths = Object.keys(TEXTS).map(path => path.slice(REPOSITORY.length));

export const catalogue = guideGroups.map(({ title, paths }) => ({
  title,
  entries: paths.flatMap((sourcePath): GuideEntry[] => {
    const text = TEXTS[REPOSITORY + sourcePath];
    if (text === undefined) return [];
    return [{
      sourcePath, text, slug: guideSlug(sourcePath), searchText: `${sourcePath} ${text}`.toLowerCase(),
      title: guideTitle(text) ?? sourcePath,
    }];
  }),
}));

const entries = catalogue.flatMap(group => group.entries);

export function findGuide(slug: string): GuideEntry | undefined {
  return entries.find(entry => entry.slug === slug);
}
