/**
 * The gateway tab's arithmetic (gatewayMeasures.ts), alone: sums over the log's attempts,
 * what the cache's hits did not spend (estimated from each hit's own first miss), medians
 * shown only from 5 values, money only with both prices and a date, the field-level
 * difference of two bodies, the parallel-work reading and the bucket's steps. The lines are
 * the fixture's (made by the lab's routes against a fake Ollama), so the counts are the
 * fake's, not a real model's.
 */
import { describe, expect, it } from "vitest";
import fixture from "./gatewayFixture.json";
import type { LogLine } from "./gatewayApi";
import { bucketSteps, byId, differences, localToday, medianShown, money, notSpentByHits, parallelReading, priceProblem, priceReady, spentOver } from "./gatewayMeasures";

const lines = fixture.requests.requests as unknown as LogLine[];
/** A fixture line by its number of the day ("0009"): the ids carry the day the fixture was made. */
const one = (n: string) => structuredClone(lines.find(l => l.id.endsWith(`-${n}`))!);

describe("spentOver", () => {
  it("adds up what Ollama reported over every attempt that reached it, and counts those that reported nothing", () => {
    const spent = spentOver(lines);
    expect(spent.requests).toBe(10);
    // 0002, 0004, 0008 and the fallback's second attempt of 0009 each reported 61 read and 14 written.
    expect(spent.promptTokens).toBe(244);
    expect(spent.outputTokens).toBe(56);
    expect(spent.modelNs).toBe(4 * 1_790_000_000);
    expect(spent.reported).toBe(4);
    // 0009's timed-out first attempt and 0010's two failed attempts reported no counts.
    expect(spent.notReported).toBe(3);
    expect(spent.attempts).toBe(7);
  });

  it("does not count an attempt the lab refused itself as one that reached Ollama", () => {
    const line = one("0009");
    line.attempts[0]!.ended = "injected";
    const spent = spentOver([line]);
    expect(spent.attempts).toBe(1);
    expect(spent.notReported).toBe(0);
  });

  it("is all zero for no lines", () => {
    expect(spentOver([])).toEqual({ requests: 0, attempts: 0, reported: 0, notReported: 0, promptTokens: 0, outputTokens: 0, modelNs: 0 });
  });
});

describe("notSpentByHits", () => {
  it("takes each hit's cost from the latest earlier miss with its key that a model answered", () => {
    const estimate = notSpentByHits(lines, lines);
    expect(estimate).toEqual({ hits: 1, matched: 1, unmatched: 0, promptTokens: 61, outputTokens: 14, modelNs: 1_790_000_000 });
  });

  it("leaves out a hit whose first miss is no longer in the log, and says how many", () => {
    const hit = one("0003");
    expect(notSpentByHits([hit], [hit])).toEqual({ hits: 1, matched: 0, unmatched: 1, promptTokens: 0, outputTokens: 0, modelNs: 0 });
  });

  it("never takes a later line, or one that skipped the cache, as a hit's miss", () => {
    const hit = one("0003");
    const later = { ...one("0002"), id: `${one("0002").id.slice(0, 11)}0099` };
    const skipped = one("0008");  // same key, cache skip
    expect(notSpentByHits([hit], [hit, later, skipped]).matched).toBe(0);
  });

  it("orders ids by day and then by number, not as text", () => {
    expect(["g-20261227-10000", "g-20261227-9999", "g-20261226-0001"].sort(byId)).toEqual(["g-20261226-0001", "g-20261227-9999", "g-20261227-10000"]);
  });
});

describe("medianShown", () => {
  it("gives no median of fewer than 5 values", () => {
    expect(medianShown([0.2, 0.2, 0.3, 0.4])).toBeNull();
    expect(medianShown([])).toBeNull();
  });
  it("gives the median of 5 or more", () => {
    expect(medianShown([5, 1, 3, 2, 4])).toBe(3);
    expect(medianShown([1, 2, 3, 4, 5, 6])).toBe(3.5);
  });
});

describe("money", () => {
  const today = "2026-12-28";
  const price = { input: "3", output: "15", currency: "USD", date: "2026-12-28" };
  it("is the tokens times the person's price per million, only with both prices, the currency and the date", () => {
    expect(priceReady(price, today)).toBe(true);
    expect(priceProblem(price, today)).toBeNull();
    expect(money(1_000_000, 200_000, price, today)).toBeCloseTo(3 + 3, 10);
    expect(money(61, 14, price, today)).toBeCloseTo((61 * 3 + 14 * 15) / 1e6, 15);
    expect(priceReady({ ...price, date: "2025-01-31" }, today)).toBe(true);
  });
  it("is null with a price, the currency or the date missing, or a price that is not a number of zero or more", () => {
    for (const p of [{ ...price, date: "" }, { ...price, input: "" }, { ...price, output: " " }, { ...price, input: "-1" }, { ...price, output: "abc" },
      { ...price, currency: "" }, { ...price, currency: "  " }]) {
      expect(priceReady(p, today)).toBe(false);
      expect(money(10, 10, p, today)).toBeNull();
    }
  });
  it("refuses a date after today, and says why", () => {
    const later = { ...price, date: "2026-12-29" };
    expect(priceReady(later, today)).toBe(false);
    expect(money(10, 10, later, today)).toBeNull();
    expect(priceProblem(later, today)).toBe("The date you read the prices is after today, 2026-12-28: give the day you read them.");
    expect(priceProblem({ ...price, date: "2026-13-01" }, today)).toBe("Give the date you read the prices as a real date.");
  });
  it("says what is missing before anything else, and names a currency too long to be a price list's", () => {
    expect(priceProblem({ input: "", output: "", currency: "", date: "" }, today)).toBe("Type both prices (numbers of zero or more), their currency and the date you read them to see this");
    expect(priceProblem({ ...price, currency: "x".repeat(25) }, today)).toBe("Give the currency as the price list writes it, in at most 24 characters.");
  });
  it("is today's date in this computer's own time zone, as the date field writes it", () => {
    expect(localToday(new Date(2026, 0, 5, 23, 59))).toBe("2026-01-05");
  });
});

describe("differences", () => {
  const body = fixture.overview.example.body;
  it("names each field that differs in what goes in the key, and nothing for the same body", () => {
    expect(differences(body, structuredClone(body))).toEqual([]);
    const spaced = structuredClone(body);
    spaced.messages[1]!.content += " ";
    expect(differences(body, spaced)).toEqual(["messages[1].content"]);
    const seedless = structuredClone(body) as { options: Record<string, unknown> };
    delete seedless.options.seed;
    expect(differences(body, seedless)).toEqual(["options.seed"]);
  });
  it("leaves out stream, which is not in the key, and tells 1 from true", () => {
    expect(differences({ ...body, stream: false }, { ...body, stream: undefined })).toEqual([]);
    expect(differences({ ...body, think: false }, { ...body, think: 0 })).toEqual(["think"]);
    expect(differences({ ...body, model: "a" }, { ...body, model: "b" })).toEqual(["model"]);
  });
});

describe("parallelReading", () => {
  it("says some calls were computed at once only when Ollama's working time added up passes the span by more than a tenth", () => {
    expect(parallelReading(100, 120)).toBe(true);
    expect(parallelReading(100, 100)).toBe(false);
    expect(parallelReading(100, 105)).toBeNull();
    expect(parallelReading(null, 5)).toBeNull();
    expect(parallelReading(100, null)).toBeNull();
  });
});

describe("bucketSteps", () => {
  it("draws the level before and after each request at its arrival, in arrival order", () => {
    const rows = [
      { offset_ms: 0.4, bucket: { before: 2, after: 1, capacity: 3, refill_seconds: 10 } },
      { offset_ms: 0, bucket: { before: 3, after: 2, capacity: 3, refill_seconds: 10 } },
      { offset_ms: 0.9, bucket: { before: 0.0001, after: 0.0001, capacity: 3, refill_seconds: 10 } },
      { offset_ms: 1, bucket: null },
    ];
    expect(bucketSteps(rows)).toEqual([{ x: 0, y: 3 }, { x: 0, y: 2 }, { x: 0.4, y: 2 }, { x: 0.4, y: 1 }, { x: 0.9, y: 0.0001 }, { x: 0.9, y: 0.0001 }]);
  });
});
