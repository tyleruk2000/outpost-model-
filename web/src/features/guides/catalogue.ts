import guideGroups from "./guideCatalogue.json";
import { guideSlug } from "./guideSlugs";
import { guideHeadings } from "./guideHeadings";

const TEXTS = import.meta.glob<string>([
  "../../../../README.md",
  "../../../../CONTRIBUTING.md",
  "../../../../THIRD-PARTY.md",
  "../../../../docs/**/*.md",
  "!../../../../docs/superpowers/**",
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
      title: guideHeadings(text).find(heading => heading.level === 1)?.title ?? sourcePath,
    }];
  }),
}));

const entries = catalogue.flatMap(group => group.entries);

export function findGuide(slug: string): GuideEntry | undefined {
  return entries.find(entry => entry.slug === slug);
}
