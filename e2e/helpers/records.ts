/**
 * Making the suite's own datasets, tokenisers and runs through the lab's API, and
 * waiting for them, shared by the specs so a change to the create routes is made once.
 *
 * Each `create*` call posts the body it is given unchanged, fails with the server's
 * reply if the post is refused, and returns the record the post replied with. The
 * dataset and tokeniser calls then wait until the record reads "ready"; a run is waited
 * for separately with `waitForRun`, since some specs act while it trains.
 */

import { expect, type APIRequestContext } from "@playwright/test";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../../web/src/api/types";

type Body = Record<string, unknown>;

async function post<T>(request: APIRequestContext, path: string, data: Body): Promise<T> {
  const response = await request.post(path, { data });
  expect(response.ok(), await response.text()).toBeTruthy();
  return await response.json() as T;
}

/** Polls `path` until its record's status is `status`; returns the record as last read. */
export async function waitForStatus<T extends { status: string }>(
  request: APIRequestContext, path: string, status: string, timeout?: number,
): Promise<T> {
  let current!: T;
  await expect.poll(async () => {
    current = await (await request.get(path)).json() as T;
    return current.status;
  }, timeout === undefined ? {} : { timeout }).toBe(status);
  return current;
}

/** Posts a dataset and waits until it is ready. */
export async function createDataset(request: APIRequestContext, data: Body): Promise<DatasetInfo> {
  const dataset = await post<DatasetInfo>(request, "/api/datasets", data);
  await waitForStatus(request, `/api/datasets/${dataset.id}`, "ready");
  return dataset;
}

/** A dataset of one text source, private unless asked, the source titled `title`. */
export function createTextDataset(
  request: APIRequestContext, name: string, text: string, { title = name, isPrivate = true }: { title?: string; isPrivate?: boolean } = {},
): Promise<DatasetInfo> {
  return createDataset(request, { name, private: isPrivate, sources: [{ type: "text", title, text }] });
}

/** Posts a tokeniser fit (`dataset_id`, `type` and any options) and waits until it is ready. */
export async function fitTokeniser(
  request: APIRequestContext, data: Body & { dataset_id: string; type: string },
): Promise<TokeniserInfo> {
  const tokeniser = await post<TokeniserInfo>(request, "/api/tokenisers", data);
  await waitForStatus(request, `/api/tokenisers/${tokeniser.id}`, "ready");
  return tokeniser;
}

/** Starts a run of `kind` with `config`; does not wait for it. */
export function startRun(request: APIRequestContext, kind: string, config: Body): Promise<RunInfo> {
  return post<RunInfo>(request, "/api/runs", { kind, config });
}

/** Waits until run `id` reads `status` (finished unless named); returns the run as last read. */
export function waitForRun<T extends { status: string } = RunInfo>(
  request: APIRequestContext, id: string, { status = "finished", timeout }: { status?: string; timeout?: number } = {},
): Promise<T> {
  return waitForStatus<T>(request, `/api/runs/${id}`, status, timeout);
}
