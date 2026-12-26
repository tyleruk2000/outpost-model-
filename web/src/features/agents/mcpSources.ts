/**
 * Words from other people's pages that the MCP and code mode tab quotes. The design
 * (docs/superpowers/specs/2026-12-26-mcp-both-sides-design.md, "Real world") took them
 * through a fetch tool that summarises. On 26 December 2026 (lab-lsz.7 phase 7) each page
 * was saved as it was served and each `quote` below was found in it character for
 * character (the specification's page with its markdown emphasis and line break removed),
 * so both are `verified`. A quotation not checked that way keeps `verified: false`, and the
 * tab then shows only `plain`: the point in the lab's own words, with no quotation marks
 * and no words attributed to anyone.
 */
export interface Quoted {
  id: string; label: string; href: string;
  /** The words as the design has them; shown in quotation marks only once verified. */
  quote: string;
  /** The same point in the lab's own words, shown while the quotation is not verified. */
  plain: string;
  verified: boolean; read: string | null;
}

export const QUOTED: Record<"annotations" | "codeMode", Quoted> = {
  annotations: {
    id: "annotations", label: "MCP specification 2026-07-28, Tools",
    href: "https://modelcontextprotocol.io/specification/2026-07-28/server/tools",
    quote: "For trust & safety and security, clients MUST consider tool annotations to be untrusted unless they come from trusted servers.",
    plain: "The MCP specification’s page on tools tells clients to treat annotations as untrusted unless the server is one they trust.",
    verified: true, read: "26 December 2026",
  },
  codeMode: {
    id: "code-mode", label: "Cloudflare, Code Mode", href: "https://blog.cloudflare.com/code-mode/",
    quote: "Convert the MCP tools into a TypeScript API, and then ask an LLM to write code that calls that API",
    plain: "Cloudflare’s blog post on code mode describes the same idea with TypeScript: the MCP tools become a TypeScript API, and the model writes code against it.",
    verified: true, read: "26 December 2026",
  },
};

/** A quotation once verified; until then the lab's own words, with the page named and the check still to do said. */
export function quotedText(q: Quoted): { text: string; quoted: boolean; note: string } {
  return q.verified
    ? { text: `“${q.quote}”`, quoted: true, note: `read ${q.read}` }
    : { text: q.plain, quoted: false, note: "the lab’s own words; the page has not yet been checked word for word" };
}
