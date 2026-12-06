import { describe, expect, it } from "vitest";
import { newest, newestDatasetAndTokeniser } from "./newest";

describe("newest", () => {
  it("picks the item made last, and nothing from an empty list", () => {
    expect(newest([{ id: "a", created_at: "2026-12-01T10:00:00Z" }, { id: "b", created_at: "2026-12-02T10:00:00Z" }])?.id).toBe("b");
    expect(newest([])).toBeUndefined();
  });

  it("prefers the newest dataset with a ready tokeniser, then that dataset's newest ready tokeniser", () => {
    const datasets = [{ id: "old", created_at: "2026-12-01" }, { id: "new", created_at: "2026-12-03" }];
    const tokenisers = [
      { id: "t1", dataset_id: "old", status: "ready", created_at: "2026-12-02" },
      { id: "t2", dataset_id: "new", status: "training", created_at: "2026-12-04" },
    ];
    expect(newestDatasetAndTokeniser(datasets, tokenisers)).toEqual({ dataset_id: "old", tokeniser_id: "t1" });
    expect(newestDatasetAndTokeniser(datasets, [])).toEqual({ dataset_id: "new" });
    expect(newestDatasetAndTokeniser([], tokenisers)).toEqual({});
  });
});
