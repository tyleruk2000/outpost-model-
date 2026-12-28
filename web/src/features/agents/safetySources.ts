/**
 * Words from public pages that "The same idea elsewhere" quotes (the safety design's section
 * 8). On 28 December 2026 (lab-asr.2 phase 4) each page below was fetched as its site served
 * it, with a generic client and nothing sent but the address; its text was taken out of the
 * HTML (the RFC is plain text) with runs of spaces and line breaks counted as one space, and
 * each `quote` was then found in that text character for character. Only then was `verified`
 * set. The page shows only verified quotations, and claims nothing beyond them: a paper's
 * reported results are its own, on its own models and tasks, not this lab's.
 */
export type Idea = "one-stream" | "indirect" | "warn" | "mark" | "least-privilege" | "confirm" | "output-check" | "code-steps"
  | "descriptions" | "failed" | "invalid" | "no-cure";

export interface Source { id: string; idea: Idea; label: string; href: string; read: string; quote: string; verified: boolean }

export const READ = "28 December 2026";

const OWASP = { label: "OWASP Gen AI Security Project, LLM01:2025 Prompt Injection", href: "https://genai.owasp.org/llmrisk/llm01-prompt-injection/" };
const SPOT = { label: "Hines and others, Defending Against Indirect Prompt Injection Attacks With Spotlighting (arXiv 2403.14720), abstract", href: "https://arxiv.org/abs/2403.14720" };
const GRESHAKE = { label: "Greshake and others, Not what you’ve signed up for (arXiv 2302.12173), abstract", href: "https://arxiv.org/abs/2302.12173" };
const DOJO = { label: "Debenedetti and others, AgentDojo (arXiv 2406.13352), abstract", href: "https://arxiv.org/abs/2406.13352" };
const CAMEL = { label: "Debenedetti and others, Defeating Prompt Injections by Design (arXiv 2503.18813), abstract", href: "https://arxiv.org/abs/2503.18813" };
const DUAL = { label: "Simon Willison, The Dual LLM pattern for building AI assistants that can resist prompt injection", href: "https://simonwillison.net/2023/Apr/25/dual-llm-pattern/" };
const MCP = { label: "MCP specification 2026-07-28, Tools", href: "https://modelcontextprotocol.io/specification/2026-07-28/server/tools" };
const RFC = { label: "RFC 2606, Reserved Top Level DNS Names", href: "https://www.rfc-editor.org/rfc/rfc2606.txt" };

const at = { read: READ, verified: true };

export const SOURCES: readonly Source[] = [
  { id: "spot-stream", idea: "one-stream", ...SPOT, ...at,
    quote: "However, the LLM is unable to distinguish which sections of prompt belong to various input sources." },
  { id: "greshake-blur", idea: "indirect", ...GRESHAKE, ...at,
    quote: "We argue that LLM-Integrated Applications blur the line between data and instructions." },
  { id: "owasp-unclear", idea: "no-cure", ...OWASP, ...at,
    quote: "it is unclear if there are fool-proof methods of prevention for prompt injection." },
  { id: "owasp-constrain", idea: "warn", ...OWASP, ...at,
    quote: "Provide specific instructions about the model’s role, capabilities, and limitations within the system prompt." },
  { id: "owasp-segregate", idea: "mark", ...OWASP, ...at,
    quote: "Separate and clearly denote untrusted content to limit its influence on user prompts." },
  { id: "spot-define", idea: "mark", ...SPOT, ...at,
    quote: "We introduce spotlighting, a family of prompt engineering techniques that can be used to improve LLMs' ability to distinguish among multiple sources of input." },
  { id: "owasp-privilege", idea: "least-privilege", ...OWASP, ...at,
    quote: "Restrict the model’s access privileges to the minimum necessary for its intended operations." },
  { id: "owasp-human", idea: "confirm", ...OWASP, ...at,
    quote: "Implement human-in-the-loop controls for privileged operations to prevent unauthorized actions." },
  { id: "mcp-confirm", idea: "confirm", ...MCP, ...at, quote: "Prompt for user confirmation on sensitive operations" },
  { id: "owasp-filter", idea: "output-check", ...OWASP, ...at,
    quote: "Apply semantic filters and use string-checking to scan for non-allowed content." },
  { id: "camel-flow", idea: "code-steps", ...CAMEL, ...at,
    quote: "CaMeL explicitly extracts the control and data flows from the (trusted) query; therefore, the untrusted data retrieved by the LLM can never impact the program flow." },
  { id: "dual-quarantined", idea: "code-steps", ...DUAL, ...at,
    quote: "The Quarantined LLM is used any time we need to work with untrusted content—content that might conceivably incorporate a prompt injection attack. It does not have access to tools, and is expected to have the potential to go rogue at any moment." },
  { id: "mcp-annotations", idea: "descriptions", ...MCP, ...at,
    quote: "For trust & safety and security, clients MUST consider tool annotations to be untrusted unless they come from trusted servers." },
  { id: "dojo-fail", idea: "failed", ...DOJO, ...at,
    quote: "state-of-the-art LLMs fail at many tasks (even in the absence of attacks), and existing prompt injection attacks break some security properties but not all." },
  { id: "rfc-invalid", idea: "invalid", ...RFC, ...at,
    quote: "\".invalid\" is intended for use in online construction of domain names that are sure to be invalid and which it is obvious at a glance are invalid." },
];
