/**
 * The provider pages the comparison of An agent that sleeps quotes. The design's
 * quotations came through a fetch tool that summarises; on 26 December 2026 each page was
 * fetched again as it is served (`curl -sL`), its text taken out of the HTML, and every
 * quotation below found in that text character for character before `verified` was set
 * (plan task 4.1). Where the design quoted part of a sentence, the whole sentence is
 * quoted here. `ActorElsewhere` shows only verified quotations.
 */
export interface Source {
  id: string; label: string; href: string; read: string; quote: string; verified: boolean;
  /** The row of the comparison the quotation belongs to. */
  idea: string;
}

const READ = "26 December 2026";
const DO_PRICING = { label: "Cloudflare Durable Objects pricing", href: "https://developers.cloudflare.com/durable-objects/platform/pricing/" };
const ORLEANS = { label: "Microsoft Orleans overview", href: "https://learn.microsoft.com/en-us/dotnet/orleans/overview" };

export const SOURCES: readonly Source[] = [
  { id: "do-pricing-duration", idea: "billing", ...DO_PRICING, read: READ, verified: true,
    quote: "Durable Objects are billed for compute duration (wall-clock time) while the Durable Object is actively running or is idle in memory but unable to hibernate." },
  { id: "do-pricing-memory", idea: "billing", ...DO_PRICING, read: READ, verified: true,
    quote: "Duration billing charges for the 128 MB of memory your Durable Object is allocated, regardless of actual usage." },
  { id: "do-pricing-pending", idea: "billing", ...DO_PRICING, read: READ, verified: true,
    quote: "Pending I/O operations keep an object in memory for up to 15 minutes each." },
  { id: "do-pricing-idle", idea: "asleep", ...DO_PRICING, read: READ, verified: true,
    quote: "Durable Objects that are idle and eligible for hibernation are not billed for duration, even before the runtime has hibernated them." },
  { id: "workers-cpu", idea: "billing", label: "Cloudflare Workers limits", href: "https://developers.cloudflare.com/workers/platform/limits/", read: READ, verified: true,
    quote: "Waiting on network requests (such as fetch() calls, KV reads, or database queries) does not count toward CPU time." },
  { id: "agents-overview", idea: "identity", label: "Cloudflare Agents", href: "https://developers.cloudflare.com/agents/", read: READ, verified: true,
    quote: "Each agent is a Durable Object, and routing sends each request to the right one." },
  { id: "orleans-virtual", idea: "asleep", ...ORLEANS, read: READ, verified: true,
    quote: "Grains not used for a while are automatically removed from memory to free up resources." },
  { id: "orleans-reminders", idea: "timer", ...ORLEANS, read: READ, verified: true,
    quote: "Reminders are a durable scheduling mechanism for grains." },
  { id: "temporal-timers", idea: "timer", label: "Temporal: timers and delays", href: "https://docs.temporal.io/workflow-execution/timers-delays", read: READ, verified: true,
    quote: "Workers consume no additional resources while waiting for a Timer to fire, so a single Worker can await millions of Timers concurrently." },
];

/**
 * The basis of the worked-out duration line: the pricing page's own examples work out
 * GB-s as seconds × 128 MB / 1 GB, for example "1,000,000 seconds * 128 MB / 1 GB =
 * 128,000 GB-s." (found character for character on the page read 26 December 2026), so
 * 128 MB is counted there as 0.128 GB.
 */
export const DURATION_BASIS = { ...DO_PRICING, read: READ, example: "1,000,000 seconds * 128 MB / 1 GB = 128,000 GB-s." } as const;
