/**
 * Words from other gateways' own documentation that "The same idea elsewhere" quotes
 * (the gateway design's decision 8: Cloudflare's AI Gateway and LiteLLM's proxy, an
 * open-source one). On 28 December 2026 (lab-4gh.8 phase 5) each page below was fetched as
 * its site served it, with a generic client and nothing sent but the address: Cloudflare's
 * in the Markdown form its documentation serves at `<page>index.md`, LiteLLM's as HTML with
 * its text taken out. Each `quote` was then found in that text character for character,
 * with runs of spaces and line breaks counted as one space and Markdown's link, bold and
 * code marks set aside (so "[web search](…)" reads "web search"). Only then was `verified`
 * set. A claim whose page could not be read is left out, not written from memory; an idea
 * a product's pages were not found to speak to is "Not stated in the pages read", which is
 * not a claim that the product lacks it.
 *
 * The page shows only verified quotations. Product names in the pages' own examples are
 * theirs; nothing here is a price, since the lab ships none.
 */
export type Product = "cloudflare" | "litellm";
export type Idea = "log" | "cache" | "key" | "semantic" | "rate" | "fallback" | "timeout" | "cost";

export interface Source {
  id: string; idea: Idea; product: Product; label: string; href: string; read: string; quote: string; verified: boolean;
}

export const READ = "28 December 2026";
export const PRODUCTS: Record<Product, string> = { cloudflare: "Cloudflare AI Gateway", litellm: "LiteLLM proxy" };

const cf = (path: string, label: string) => ({ product: "cloudflare" as const, label: `Cloudflare AI Gateway: ${label}`,
  href: `https://developers.cloudflare.com/ai-gateway/${path}` });
const ll = (path: string, label: string) => ({ product: "litellm" as const, label: `LiteLLM: ${label}`, href: `https://docs.litellm.ai/docs/${path}` });

const CF_LOG = cf("observability/logging/", "Logging");
const CF_CACHE = cf("features/caching/", "Caching");
const CF_RATE = cf("features/rate-limiting/", "Rate limiting");
const CF_FALLBACK = cf("configuration/fallbacks/", "Fallbacks");
const CF_TIMEOUT = cf("configuration/request-handling/", "Request handling");
const CF_COST = cf("observability/costs/", "Costs");
const LL_CACHE = ll("proxy/caching", "Caching");
const LL_BUDGETS = ll("proxy/budgets", "Budgets");
const LL_FALLBACK = ll("proxy/reliability", "Fallbacks (provider failover)");
const LL_TIMEOUT = ll("proxy/timeout", "Timeouts");

const at = { read: READ, verified: true };

export const SOURCES: readonly Source[] = [
  { id: "cf-log", idea: "log", ...CF_LOG, ...at,
    quote: "Each log can include the prompt, response, provider, timestamp, status, token usage, cost, duration, and user agent." },
  { id: "cf-cache", idea: "cache", ...CF_CACHE, ...at,
    quote: "When caching is enabled, AI Gateway can cache responses from your AI model providers, serving them directly from Cloudflare's cache for identical requests." },
  { id: "cf-ttl", idea: "cache", ...CF_CACHE, ...at, quote: "The minimum TTL is 60 seconds and the maximum TTL is one month." },
  { id: "cf-key", idea: "key", ...CF_CACHE, ...at,
    quote: "By default, AI Gateway constructs the cache key by concatenating the following and hashing the result with SHA-256:" },
  { id: "cf-exact", idea: "key", ...CF_CACHE, ...at, quote: "This means caching is based on exact match of the entire request." },
  { id: "cf-semantic", idea: "semantic", ...CF_CACHE, ...at,
    quote: "We plan on adding semantic search for caching in the future to improve cache hit rates." },
  { id: "cf-rate", idea: "rate", ...CF_RATE, ...at,
    quote: "You can define rate limits as the number of requests that get sent in a specific time frame." },
  { id: "cf-429", idea: "rate", ...CF_RATE, ...at,
    quote: "This means the server will respond with a 429 Too Many Requests status code and your request will not be processed." },
  { id: "cf-fallback", idea: "fallback", ...CF_FALLBACK, ...at,
    quote: "By default, Cloudflare triggers your fallback if a model request returns an error." },
  { id: "cf-fallback-timeout", idea: "fallback", ...CF_FALLBACK, ...at,
    quote: "Cloudflare can trigger your fallback provider in response to request errors or predetermined request timeouts." },
  { id: "cf-timeout", idea: "timeout", ...CF_TIMEOUT, ...at,
    quote: "A request timeout allows you to return an error or trigger a retry if a provider takes too long to respond." },
  { id: "cf-timeout-first", idea: "timeout", ...CF_TIMEOUT, ...at,
    quote: "The timeout is based on when the first part of the response comes back." },
  { id: "cf-cost", idea: "cost", ...CF_COST, ...at,
    quote: "The cost metric is an estimation based on the number of tokens sent and received in requests, plus usage fees for built-in provider tools (such as web search) where supported." },
  { id: "ll-cache", idea: "cache", ...LL_CACHE, ...at,
    quote: "When you make the same request twice, the cached response is returned instead of calling the LLM API again." },
  { id: "ll-key", idea: "key", ...LL_CACHE, ...at,
    quote: "Exact-match caches (redis, s3, gcs, local) key on a hash of the whole request, so any change to the conversation is a miss." },
  { id: "ll-semantic", idea: "semantic", ...LL_CACHE, ...at,
    quote: "Semantic caches embed the prompt and serve the closest match above a similarity threshold, which suits single-shot prompts and goes badly wrong on agentic traffic; read Semantic caching before turning one on." },
  { id: "ll-rate", idea: "rate", ...LL_BUDGETS, ...at,
    quote: "Budgets are separate from rate limits, which cap tokens and requests per minute." },
  { id: "ll-fallback", idea: "fallback", ...LL_FALLBACK, ...at,
    quote: "If a call fails after num_retries, LiteLLM falls back to another model group, so a failing model or provider automatically fails over to a healthy backup." },
  { id: "ll-timeout", idea: "timeout", ...LL_TIMEOUT, ...at, quote: "timeout → maximum time for the complete response." },
  { id: "ll-cost", idea: "cost", ...LL_BUDGETS, ...at, quote: "Spend comes from LiteLLM's cost tracking." },
];
