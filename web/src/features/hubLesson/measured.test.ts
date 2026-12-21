/**
 * Ties every measured sentence the lesson shows to `runtime/hub_models/measurement.json`:
 * the numbers below are the record's, read here independently of `measured.ts`, so a
 * changed record fails this test until the page's wording is checked against it.
 */
import { expect, it } from "vitest";
import measurement from "../../../../runtime/hub_models/measurement.json";
import { classesNote, deadlineNote, EXAMPLE_MEMORY_GB, EXAMPLE_SECONDS, BUSIER_SECONDS, FIRST_RUN_SECONDS, HIGHEST_PEAK,
  MEASURED, REPRODUCED, runExpectations, weightsNote } from "./measured";

it("dates every sentence as the record does", () => {
  expect(measurement.label).toBe("Measured on the owner's Mac on 21 December 2026");
  expect(MEASURED).toBe("Measured on the owner’s Mac on 21 December 2026");
  for (const sentence of [runExpectations(), weightsNote(), classesNote(), deadlineNote()]) expect(sentence.startsWith(MEASURED)).toBe(true);
});

it("gives the example picture's times from the record's runs: about 3 to 4 s, up to 19 s busier, 17 s first", () => {
  // runs f1–f3, f12–f14 (series 2 and 3) and the review's v1–v5: 2.876 s to 3.923 s.
  const later = [...measurement.runs, ...measurement.independent_review.runs]
    .filter((run) => run.state === "finished" && run.picture === "example" && run.phrases.length === 3 && (!("series" in run) || run.series >= 2))
    .map((run) => run.seconds);
  expect([Math.min(...later), Math.max(...later)]).toEqual([2.876, 3.923]);
  expect(EXAMPLE_SECONDS).toEqual({ low: 3, high: 4 });
  expect(measurement.slowest_finished_run).toEqual({ name: "r6-exif6", seconds: 18.918 });
  expect(BUSIER_SECONDS).toBe(19);
  expect(measurement.runs[0]).toMatchObject({ name: "r1-example-3", seconds: 16.811, note: "first run after the download" });
  expect(FIRST_RUN_SECONDS).toBe(17);
  expect(runExpectations()).toContain("took about 3 to 4 seconds from starting the model process to its end while other work ran on the Mac, and runs took up to 19 seconds when the Mac was busier; the first run after the download took 17 seconds.");
  expect(runExpectations()).toContain("(macOS, 12 CPUs, 32 GiB of memory)");
  expect(deadlineNote()).toBe("Measured on the owner’s Mac on 21 December 2026, the first run after the download took 17 seconds, the slowest of the example picture’s runs; later runs of the example picture took about 3 to 4 seconds while other work ran.");
});

it("gives the memory from the record's sampled peaks", () => {
  expect(EXAMPLE_MEMORY_GB).toEqual({ low: 0.9, high: 1.2 });
  expect(measurement.independent_review.runs.find((run) => run.name === "v6-big-jpg-4")?.peak_sampled_rss_bytes).toBe(1_819_328_512);
  // 1,819,328,512 bytes is 1.82 GB: "at most" rounds up, as the range's high end does, so it is never below the record.
  expect(HIGHEST_PEAK).toEqual({ gb: 1.9, width: 4096, height: 4096, phrases: 4 });
  expect(runExpectations()).toContain("sampled peak memory was 0.9 to 1.2 GB for the example picture, and at most 1.9 GB, for a 4,096 × 4,096 picture with four phrases.");
});

it("says the weights are float32 and names the classes, from the record", () => {
  expect(measurement.weights.number_types).toEqual({ I64: { tensors: 2, values: 274 }, F32: { tensors: 462, values: 150_747_746 } });
  expect(weightsNote()).toBe("Measured on the owner’s Mac on 21 December 2026, from the file’s header: 150,747,746 numbers stored as float32, in 462 tensors, and 274 stored as int64, in 2 (the text and vision position ids).");
  expect(measurement.classes).toEqual({ tokenizer: "CLIPTokenizerFast", image_processor: "ViTImageProcessor" });
  expect(classesNote()).toBe("Measured on the owner’s Mac on 21 December 2026, with transformers 4.57.6: from these files the library built a `CLIPTokenizerFast` for the phrases and a `ViTImageProcessor` for the picture.");
});

it("says the commands reproduced the lab's table only because the record says so", () => {
  expect(measurement.reproduce.table_equal_to_the_labs).toBe(true);
  expect(REPRODUCED).toBe(true);
});
