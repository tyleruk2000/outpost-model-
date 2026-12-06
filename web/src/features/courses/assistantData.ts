/**
 * What course 3 reads from the lab: the Agents lab's overview (its browser agent's
 * instructions, its shop's pages and saved runs; `GET /api/agents` reads local files
 * only) and the person's saved knowledge-base searches, found by their question.
 */
import { useQuery } from "@tanstack/react-query";
import { api } from "../../api/client";
import type { Overview } from "../agents/api";
import type { Catalogue, SearchReceipt, Snapshot } from "../knowledge/types";

export const agentsOverviewQuery = {
  queryKey: ["courses", "agents-overview"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<Overview>("/api/agents", { signal }),
};

/** Questions compared as a learner types them, as the server's check does (`checks_assistant.py same_question`). */
export const sameQuestion = (a: string, b: string) => {
  const tidy = (text: string) => text.replace(/\s+/g, " ").trim().replace(/\?+$/, "").trim().toLocaleLowerCase("en-GB");
  return tidy(a) === tidy(b);
};

/** A saved word search (BM25) of the person's for `question`, with its snapshot, or null when there is none. */
export async function findSearch(question: string, signal?: AbortSignal): Promise<{ search: SearchReceipt; snapshot: Snapshot } | null> {
  let after: string | null = null;
  for (let page = 0; page < 10; page += 1) {
    const query = new URLSearchParams({ limit: "50" });
    if (after) query.set("search_after", after);
    const catalogue: Catalogue = await api.get<Catalogue>(`/api/knowledge?${query}`, { signal });
    for (const item of catalogue.searches.items) {
      if ((item as { retrieval_kind?: string }).retrieval_kind !== "bm25" || (item as { unavailable?: boolean }).unavailable) continue;
      const search = await api.get<SearchReceipt>(`/api/knowledge/searches/${item.id}`, { signal });
      if (sameQuestion(search.question, question)) {
        const snapshot = await api.get<Snapshot>(`/api/knowledge/snapshots/${search.snapshot_id}`, { signal });
        return { search, snapshot };
      }
    }
    after = catalogue.searches.next;
    if (!after) break;
  }
  return null;
}

export function useSearchFor(question: string) {
  return useQuery({ queryKey: ["courses", "search", question] as const, queryFn: ({ signal }) => findSearch(question, signal), retry: false });
}
