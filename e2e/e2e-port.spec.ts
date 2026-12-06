import { expect, test } from "@playwright/test";
import { e2ePort } from "./e2e-port.mjs";

// The harness once started a server on 8321, the owner's lab, when MODELLAB_E2E_PORT was
// set to an empty string. These need no browser and no server.
test("an empty or unset port setting takes a spare port, never the owner's", () => {
  expect(e2ePort(undefined, () => 40123)).toBe("40123");
  expect(e2ePort("", () => 40123)).toBe("40123");
  expect(e2ePort("  ", () => "40124")).toBe("40124");
  expect(e2ePort("8742", () => { throw new Error("not asked"); })).toBe("8742");
});

test("an unreadable, out-of-range or owner's port is refused with what to do", () => {
  const spare = () => 40123;
  expect(() => e2ePort("8321", spare)).toThrow(/owner's own lab \(8321\)/);
  expect(() => e2ePort("8399", spare)).toThrow(/try-out copy \(8399\)/);
  expect(() => e2ePort("abc", spare)).toThrow(/not a port number/);
  expect(() => e2ePort("8321x", spare)).toThrow(/not a port number/);
  expect(() => e2ePort("-1", spare)).toThrow(/not a port number/);
  expect(() => e2ePort("80", spare)).toThrow(/outside 1024 to 65535/);
  expect(() => e2ePort("70000", spare)).toThrow(/outside 1024 to 65535/);
});

test("the suite's server refuses an empty PORT instead of falling back to 8321", () => {
  expect(() => e2ePort("", () => { throw new Error("PORT is empty"); }, "PORT")).toThrow("PORT is empty");
});
