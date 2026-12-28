import { QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { testQueryClient } from "../../test/render";
import { useRun } from "./api";

const PATH = "/api/agents/runs/r1";

it("polls a running record, and stops once a read fails, until the person retries", async () => {
  let reads = 0;
  const calls = fakeFetch({
    [PATH]: () => {
      reads += 1;
      return reads === 1 ? { body: { id: "r1", state: "running" } }
        : reads === 2 ? { status: 500, body: { error: { code: "boom", message: "The record could not be read.", hint: null } } }
          : { body: { id: "r1", state: "completed" } };
    },
  });
  const client = testQueryClient();
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>;
  const { result } = renderHook(() => useRun("r1"), { wrapper });
  await waitFor(() => expect(result.current.isError).toBe(true), { timeout: 3000 });
  const after = calls.mock.calls.length;
  // The last good read still says running; a poll every 700 ms would read twice more here.
  await act(() => new Promise(resolve => setTimeout(resolve, 1600)));
  expect(calls.mock.calls.length).toBe(after);
  await act(() => result.current.refetch());
  await waitFor(() => expect(result.current.data?.state).toBe("completed"));
});
