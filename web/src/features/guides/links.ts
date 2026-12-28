import { matchPath } from "react-router";
import { navItems } from "../../app/nav";
import { findImage, findSource } from "./guideAssets";
import apiGetPaths from "./guideApiPaths.json";
import guideGroups from "./guideCatalogue.json";
import { guideHref, guideSlug } from "../../content/guideSlugs";

type GuideLink =
  | { kind: "route" | "api" | "external" | "asset"; href: string }
  | { kind: "unavailable"; postOnly?: boolean };

const UNAVAILABLE: GuideLink = { kind: "unavailable" };
const READER_PATHS = new Set(guideGroups.flatMap(group => group.paths));
const READER_SLUGS = new Set([...READER_PATHS].map(guideSlug));
const SCREEN_PATHS = [
  "/", ...navItems.map(item => item.path),
  "/knowledge/changed-note", "/knowledge/thinking", "/knowledge/thinking/steps", "/knowledge/learn-or-look-up", "/agents/team", "/agents/workflows", "/agents/browser", "/agents/gateway", "/learn/follow",
  "/ngram", "/ngram/:modelId", "/classic", "/classic/:view",
  "/embeddings/inspect", "/embeddings/evaluate", "/embeddings/:bundleId",
  "/datasets/:id", "/tokenisers/:id", "/train", "/train/lesson", "/train/experiments", "/train/fine-tune", "/train/chat-tuning", "/train/run-elsewhere",
  "/runs/compare", "/runs/:id", "/runs/:id/one-step", "/runs/:id/timeline",
  "/experiments/:id", "/downloads/:id",
];

// A document link can open a readable endpoint with GET. Operations that require
// a request body belong in commands, as in the chat API guide.
const API_READ_PATHS = [
  ...apiGetPaths.map(path => path.replace(/\{([^}]+)\}/g, ":$1")),
  // FastAPI's path parameter also accepts Hub IDs in owner/name form.
  "/api/hub/datasets/:owner/:id",
];
const POST_ONLY_PATHS = new Set([
  "/v1/chat/completions", "/api/settings/chat/completions", "/api/chat", "/api/generate", "/api/inspect",
  "/api/inspect/attribution", "/api/inspect/trace", "/api/inspect/surprise",
]);
const LAB_ORIGIN = "http://127.0.0.1:8321";
const INVALID_PART = /[\u0000-\u001f\u007f\\]/;

/** Resolve literal relative paths within the repository. Escapes only encode a filename's text. */
function relativePath(base: string, path: string): string | undefined {
  if (!path) return base;
  const parts = base.split("/").slice(0, -1);
  for (const part of path.split("/")) {
    if (part === ".") continue;
    if (part === "..") {
      if (parts.length === 0) return undefined;
      parts.pop();
      continue;
    }
    const name = decode(part);
    if (!name || name === "." || name === ".." || name.includes("/") || name.includes("%")) return undefined;
    parts.push(name);
  }
  return parts.join("/");
}

export function decode(raw: string): string | undefined {
  try {
    const text = decodeURIComponent(raw);
    return INVALID_PART.test(text) ? undefined : text;
  } catch {
    return undefined;
  }
}

export function resolveGuideLink(sourcePath: string, target: string | undefined, image = false): GuideLink {
  if (!target || INVALID_PART.test(target) || target.startsWith("//")) return UNAVAILABLE;

  // The default lab address works from GitHub. In the app, keep it on the lab
  // instance the person is already using, including across a tunnel.
  if (target === LAB_ORIGIN || ["/", "?", "#"].some(marker => target.startsWith(LAB_ORIGIN + marker))) {
    const destination = target.slice(LAB_ORIGIN.length);
    return image ? UNAVAILABLE : localDestination(destination.startsWith("/") ? destination : `/${destination}`);
  }
  if (target.startsWith("/")) return image ? UNAVAILABLE : localDestination(target);

  if (/^[a-z][a-z\d+.-]*:/i.test(target)) {
    if (image || !/^(https?:\/\/|mailto:)/i.test(target) || !URL.canParse(target)) return UNAVAILABLE;
    return { kind: "external", href: target };
  }

  const hash = target.indexOf("#");
  const rawPath = hash < 0 ? target : target.slice(0, hash);
  const anchor = hash < 0 ? "" : decode(target.slice(hash + 1));
  const path = relativePath(sourcePath, rawPath);
  if (!path || anchor === undefined) return UNAVAILABLE;

  const asset = findImage(path);
  if (asset) return { kind: "asset", href: asset };
  if (image) return UNAVAILABLE;
  if (READER_PATHS.has(path)) return { kind: "route", href: guideHref(path, anchor) };
  if (findSource(path)) {
    const href = path.split("/").map(encodeURIComponent).join("/");
    return { kind: "route", href: `/guides/source/${href}${anchor ? `#${encodeURIComponent(anchor)}` : ""}` };
  }
  return UNAVAILABLE;
}

function localDestination(target: string): GuideLink {
  const path = target.split(/[?#]/, 1)[0] ?? "";
  const segments = path.split("/").slice(1).map(decode);
  if (segments.some(segment => segment === undefined || segment === "." || segment === ".." || /[/#?%]/.test(segment))) {
    return UNAVAILABLE;
  }
  if (API_READ_PATHS.some(pattern => matchPath({ path: pattern, caseSensitive: true }, path))) {
    return { kind: "api", href: target };
  }
  if (POST_ONLY_PATHS.has(path)) return { kind: "unavailable", postOnly: true };
  if (SCREEN_PATHS.some(pattern => matchPath(pattern, path))) return { kind: "route", href: target };
  if (segments[0] === "guides" && segments[1] === "source" && findSource(segments.slice(2).join("/"))) {
    return { kind: "route", href: target };
  }
  if (segments[0] === "guides" && segments.length === 2 && READER_SLUGS.has(segments[1] ?? "")) {
    return { kind: "route", href: target };
  }
  return UNAVAILABLE;
}
