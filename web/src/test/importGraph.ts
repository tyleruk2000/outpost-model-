// The web app's import graph, read from the source text. The boundary test
// (src/importBoundaries.test.ts) uses it to keep the dependency direction that
// docs/architecture.md states: features use the shared layers, the shared layers
// never use a feature, and one feature uses another only through its index (or a narrow
// entry beside it, `index.<topic>.ts`).
// It runs under Vitest and also directly under Node (`node src/test/importGraph.ts`),
// which prints the counts.
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, join, relative, resolve, sep } from "node:path";

export type Edge = {
  /** Importing file, relative to web/src, with forward slashes. */
  from: string;
  /** Imported file, relative to web/src. */
  to: string;
  /** The specifier as written. */
  specifier: string;
  kind: "static" | "dynamic" | "glob" | "mock";
};

const SOURCE = /\.(?:ts|tsx)$/;
const STYLESHEET = /\.css$/;
const EXTENSIONS = ["", ".ts", ".tsx", "/index.ts", "/index.tsx"];

/** The shared layers: features may use them; they may not use a feature. */
export const SHARED_LAYERS = ["api", "app", "components", "content"] as const;

function walk(folder: string, found: string[] = []): string[] {
  for (const name of readdirSync(folder)) {
    const path = join(folder, name);
    if (statSync(path).isDirectory()) walk(path, found);
    else if ((SOURCE.test(name) && !name.endsWith(".d.ts")) || STYLESHEET.test(name)) found.push(path);
  }
  return found;
}

function stripComments(text: string): string {
  // Removes block and line comments outside strings well enough for import lines:
  // a specifier never contains "//" or "/*" in this code base.
  return text
    .replace(/\/\*[\s\S]*?\*\//g, " ")
    .replace(/(^|[^:"'`\\])\/\/[^\n]*/g, "$1");
}

const PATTERNS: Array<[RegExp, Edge["kind"]]> = [
  [/(?:^|[\s;}])(?:import|export)\s[^;]*?\sfrom\s*["']([^"']+)["']/g, "static"],
  [/(?:^|[\s;}])import\s*["']([^"']+)["']/g, "static"],
  // A template literal without `${}` names one module as a quoted string does.
  [/\bimport\(\s*(?:"([^"]+)"|'([^']+)'|`([^`$]+)`)\s*\)/g, "dynamic"],
  [/\bvi\.(?:mock|doMock|unmock|importActual)(?:<[^>]*>)?\(\s*["']([^"']+)["']/g, "mock"],
];

/** `import.meta.glob(...)`: its first argument, a pattern or a list of them. */
const GLOB = /\bimport\.meta\.glob(?:<[^>]*>)?\(\s*(\[[\s\S]*?\]|"[^"]*"|'[^']*'|`[^`]*`)/g;
const QUOTED = /"([^"]*)"|'([^']*)'|`([^`]*)`/g;
const CSS_IMPORT = /@import\s+(?:url\(\s*)?["']([^"']+)["']/g;

function resolveSpecifier(fromFile: string, specifier: string): string | null {
  if (!specifier.startsWith(".")) return null;
  const bare = specifier.replace(/\?.*$/, "");
  const base = resolve(dirname(fromFile), bare);
  for (const extension of EXTENSIONS) {
    const candidate = base + extension;
    if (existsSync(candidate) && statSync(candidate).isFile()) return candidate;
  }
  return base;
}

export function importGraph(srcRoot: string): Edge[] {
  const edges: Edge[] = [];
  const name = (path: string) => relative(srcRoot, path).split(sep).join("/");
  const add = (file: string, specifier: string, kind: Edge["kind"]) => {
    const target = resolveSpecifier(file, specifier);
    if (target !== null) edges.push({ from: name(file), to: name(target), specifier, kind });
  };
  for (const file of walk(srcRoot)) {
    const source = readFileSync(file, "utf8");
    if (STYLESHEET.test(file)) {
      // A stylesheet has block comments only; "//" can be part of a URL.
      const text = source.replace(/\/\*[\s\S]*?\*\//g, " ");
      for (const match of text.matchAll(CSS_IMPORT)) add(file, match[1]!, "static");
      continue;
    }
    const text = stripComments(source);
    for (const [pattern, kind] of PATTERNS) {
      for (const match of text.matchAll(pattern)) add(file, (match[1] ?? match[2] ?? match[3])!, kind);
    }
    // Each pattern of a glob, with its wildcards kept: "../runs/*.ts" lands in features/runs.
    for (const glob of text.matchAll(GLOB)) {
      for (const match of glob[1]!.matchAll(QUOTED)) {
        const pattern = (match[1] ?? match[2] ?? match[3])!;
        if (!pattern.startsWith("!")) add(file, pattern, "glob");
      }
    }
  }
  return edges;
}

/** "features/<name>" for a feature file, else the top folder ("components", ...). */
export function areaOf(path: string): string {
  const parts = path.split("/");
  if (parts[0] === "features" && parts.length > 2) return `features/${parts[1]}`;
  return parts.length > 1 ? parts[0]! : "(root)";
}

export function isFeature(area: string): boolean {
  return area.startsWith("features/");
}

/**
 * A feature's public entry: features/<name>/index.ts(x), or a narrow entry beside it,
 * features/<name>/index.<topic>.ts(x), that loads only the few modules it names (lab-ne4).
 */
export function isFeatureIndex(path: string): boolean {
  return /^features\/[^/]+\/index(?:\.[A-Za-z]+)?\.tsx?$/.test(path);
}

export type Counts = {
  featuresImportingFeatures: number;
  featureToFeatureImports: number;
  mutualPairs: string[];
  sharedImportingFeatures: number;
  sharedToFeatureEdges: Edge[];
  crossFeatureNotIndex: number;
};

export function count(edges: Edge[], options: { includeTests: boolean }): Counts {
  const keep = (edge: Edge) =>
    options.includeTests || !(/\.test\.tsx?$/.test(edge.from) || edge.from.startsWith("test/"));
  const used = edges.filter(keep);
  const cross = used.filter(edge => {
    const a = areaOf(edge.from), b = areaOf(edge.to);
    return isFeature(a) && isFeature(b) && a !== b;
  });
  const pairs = new Set(cross.map(edge => `${areaOf(edge.from)} ${areaOf(edge.to)}`));
  const mutual = new Set<string>();
  for (const pair of pairs) {
    const [a, b] = pair.split(" ") as [string, string];
    if (pairs.has(`${b} ${a}`)) mutual.add([a, b].sort().join(" <-> "));
  }
  const shared = used.filter(edge =>
    (SHARED_LAYERS as readonly string[]).includes(areaOf(edge.from)) && isFeature(areaOf(edge.to)));
  return {
    featuresImportingFeatures: new Set(cross.map(edge => areaOf(edge.from))).size,
    featureToFeatureImports: cross.length,
    mutualPairs: [...mutual].sort(),
    sharedImportingFeatures: new Set(shared.map(edge => edge.from)).size,
    sharedToFeatureEdges: shared,
    crossFeatureNotIndex: cross.filter(edge => !isFeatureIndex(edge.to)).length,
  };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const srcRoot = resolve(dirname(new URL(import.meta.url).pathname), "..");
  const edges = importGraph(srcRoot);
  const verbose = process.argv.includes("--list");
  for (const includeTests of [false, true]) {
    const result = count(edges, { includeTests });
    console.log(includeTests ? "\nAll files, tests included" : "Product files (tests left out)");
    console.log(`  features importing other features: ${result.featuresImportingFeatures}`);
    console.log(`  feature-to-feature import statements: ${result.featureToFeatureImports}` +
      ` (${result.crossFeatureNotIndex} not through an index)`);
    console.log(`  mutual pairs: ${result.mutualPairs.length} ${result.mutualPairs.join(", ")}`);
    console.log(`  shared-layer files importing a feature: ${result.sharedImportingFeatures}` +
      ` (${result.sharedToFeatureEdges.length} imports)`);
    if (verbose) for (const edge of result.sharedToFeatureEdges) console.log(`    ${edge.from} -> ${edge.to}`);
  }
}
