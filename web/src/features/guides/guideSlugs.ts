/** Build links without importing the catalogue's document contents. */
export function guideSlug(sourcePath: string): string {
  return sourcePath.replace(/^docs\//, "").replace(/\.md$/i, "").replace(/\/README$/i, "").toLowerCase().replaceAll("/", "-");
}

export function guideHref(sourcePath: string, anchor?: string): string {
  return `/guides/${encodeURIComponent(guideSlug(sourcePath))}${anchor ? `#${encodeURIComponent(anchor)}` : ""}`;
}

export const guideForScreen = {
  datasets: guideHref("docs/walkthrough.md", "1-datasets-the-text-to-learn-from"),
  tokenisers: guideHref("docs/walkthrough.md", "2-tokenisers-cutting-the-text-into-numbered-pieces"),
  train: guideHref("docs/walkthrough.md", "3-train-the-models-settings"),
  runs: guideHref("docs/walkthrough.md", "4-runs-watching-it-learn"),
  explore: guideHref("docs/walkthrough.md", "5-explore-inside-one-checkpoint"),
  chat: guideHref("docs/chat-and-generation.md"),
  learn: guideHref("docs/learning-path.md"),
  downloads: guideHref("docs/downloads-and-tasks.md"),
  storage: guideHref("docs/storage-and-timing.md"),
  map: guideHref("docs/the-stack.md"),
  patterns: guideHref("docs/engineering-patterns.md"),
  resources: guideHref("docs/resources.md"),
  guides: "/guides",
} as const;

export const guideForSettings = {
  chat: guideHref("docs/chat-and-generation.md", "call-the-chat-api"),
  network: guideHref("docs/running-on-another-machine.md"),
  reset: guideHref("docs/data-reset.md"),
  storage: guideHref("docs/storage-and-timing.md", "archive-restore-and-reset"),
} as const;
