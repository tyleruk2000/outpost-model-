import type { APIRequestContext } from "@playwright/test";

export async function until<T>(read: () => Promise<T>, done: (value: T) => boolean): Promise<T> {
  for (let i = 0; i < 200; i++) {
    const value = await read();
    if (done(value)) return value;
    await new Promise(resolve => setTimeout(resolve, 200));
  }
  throw new Error("Timed out waiting for the lab.");
}

/** A dataset, a character tokeniser and a bigram count model, made through the lab's own API. */
export async function countModel(request: APIRequestContext): Promise<string> {
  const text = "the cat sat on the mat. a dog ran to the cat and the hat sat on a mat. ".repeat(40);
  const dataset = await (await request.post("/api/datasets", { data: { name: "Classic fixture", private: false, sources: [{ type: "text", title: "Cats", text }] } })).json();
  await until(async () => (await request.get(`/api/datasets/${dataset.id}`)).json(), d => d.status === "ready");
  const tokeniser = await (await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } })).json();
  await until(async () => (await request.get(`/api/tokenisers/${tokeniser.id}`)).json(), t => t.status === "ready");
  const job = await (await request.post("/api/ngram/fit", { data: { dataset_id: dataset.id, tokeniser_id: tokeniser.id, order: 2 } })).json();
  await until(async () => (await request.get(`/api/ngram/jobs/${job.job_id}`)).json(), j => j.state !== "running");
  const { models } = await (await request.get("/api/ngram/models")).json();
  return models[0].id;
}
