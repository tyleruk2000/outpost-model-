/**
 * The provider pages the comparison of An agent that sleeps will quote. Each quotation
 * came through a fetch tool that summarises (the design, docs/superpowers/specs/
 * 2026-12-26-agent-as-an-actor-design.md, says which), so none is shown on the page until
 * it has been read again on its page, word for word, and `verified` set (plan task 4.1).
 * `ActorElsewhere` shows only verified quotations.
 */
export interface Source {
  id: string; label: string; href: string; read: string; quote: string; verified: boolean;
  /** The row of the comparison the quotation belongs to. */
  idea: string;
}

export const SOURCES: readonly Source[] = [
  { id: "do-pricing-duration", idea: "billing", label: "Cloudflare Durable Objects pricing", href: "https://developers.cloudflare.com/durable-objects/platform/pricing/",
    read: "26 December 2026", verified: false, quote: "Durable Objects are billed for compute duration (wall-clock time)" },
  { id: "do-pricing-memory", idea: "billing", label: "Cloudflare Durable Objects pricing", href: "https://developers.cloudflare.com/durable-objects/platform/pricing/",
    read: "26 December 2026", verified: false, quote: "Duration billing charges for the 128 MB of memory your Durable Object is allocated, regardless of actual usage" },
  { id: "do-pricing-idle", idea: "asleep", label: "Cloudflare Durable Objects pricing", href: "https://developers.cloudflare.com/durable-objects/platform/pricing/",
    read: "26 December 2026", verified: false, quote: "Durable Objects that are idle and eligible for hibernation are not billed for duration" },
  { id: "workers-cpu", idea: "billing", label: "Cloudflare Workers limits", href: "https://developers.cloudflare.com/workers/platform/limits/",
    read: "26 December 2026", verified: false, quote: "Waiting on network requests (such as fetch() calls, KV reads, or database queries) does not count toward CPU time." },
  { id: "agents-overview", idea: "identity", label: "Cloudflare Agents", href: "https://developers.cloudflare.com/agents/",
    read: "26 December 2026", verified: false, quote: "Each agent is a Durable Object" },
  { id: "orleans-virtual", idea: "asleep", label: "Microsoft Orleans overview", href: "https://learn.microsoft.com/en-us/dotnet/orleans/overview",
    read: "26 December 2026", verified: false, quote: "Grains not used for a while are automatically removed from memory to free up resources." },
  { id: "orleans-reminders", idea: "timer", label: "Microsoft Orleans overview", href: "https://learn.microsoft.com/en-us/dotnet/orleans/overview",
    read: "26 December 2026", verified: false, quote: "Reminders are a durable scheduling mechanism for grains." },
  { id: "temporal-timers", idea: "timer", label: "Temporal: timers and delays", href: "https://docs.temporal.io/workflow-execution/timers-delays",
    read: "26 December 2026", verified: false, quote: "Workers consume no additional resources while waiting for a Timer to fire" },
];
