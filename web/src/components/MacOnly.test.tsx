import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { fakeFetch } from "../test/fakes";
import { renderWithApp } from "../test/render";
import { MacOnly } from "./MacOnly";

const system = (operating_system: string | undefined, container = false) => fakeFetch({
  "/api/system": { body: { device: "cpu", devices: ["cpu"], torch_version: "2", threads: 1, operating_system, container } },
});

describe("a macOS-only feature on another system (lab-9bu)", () => {
  it("says it cannot run in the Docker container, and why", async () => {
    system("Linux", true);
    renderWithApp(<MacOnly feature="The ONNX export check" why="the export runs under macOS’s sandbox-exec." />);
    expect(await screen.findByRole("heading", { name: "Not available on this computer" })).toBeVisible();
    expect(screen.getByText(/This lab is running on Linux, inside a Docker container\. The ONNX export check runs only on macOS: the export runs under macOS’s sandbox-exec\. This does not affect the rest of the lab\./)).toBeVisible();
  });

  it("says nothing on macOS, or before the system is known", async () => {
    const fetch = system("Darwin");
    renderWithApp(<MacOnly feature="X" why="y." />);
    // Give an answer one second to appear; none should.
    await screen.findByTestId("never", {}, { timeout: 1000 }).catch(() => undefined);
    expect(fetch).toHaveBeenCalled();
    expect(screen.queryByRole("heading", { name: "Not available on this computer" })).toBeNull();
  });
});
