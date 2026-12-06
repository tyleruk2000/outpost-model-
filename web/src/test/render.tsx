import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import type { ReactElement, ReactNode } from "react";
import { MemoryRouter } from "react-router";
import { limitsQuery } from "../api/limits";
import { LIMITS } from "./fakes";

/**
 * A query client for one test: no retries, nothing kept between tests. It already holds
 * the server's limits (`GET /api/limits`, which never change while a server runs), as a
 * running app has them after its first screen; a test of their loading or error states
 * passes `{ limits: false }`.
 */
export function testQueryClient({ limits = true } = {}): QueryClient {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: Infinity }, mutations: { retry: false } } });
  if (limits) client.setQueryData(limitsQuery.queryKey, LIMITS);
  return client;
}

/** Render `ui` inside a fresh query client and a router at `path`. */
export function renderWithApp(ui: ReactElement, { path = "/", client = testQueryClient() } = {}) {
  const result = render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );
  return { ...result, client };
}

/** A `wrapper` for Testing Library's `render`: a fresh query client, kept across rerenders. */
export function queryWrapper(client = testQueryClient()) {
  return function QueryWrapper({ children }: { children: ReactNode }) {
    return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
  };
}
