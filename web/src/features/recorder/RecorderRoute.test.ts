import { matchRoutes } from "react-router";
import { expect, it } from "vitest";
import { appRoutes, navItems } from "../../app/routes";

it("opens the Outpost recorder from the shared navigation and keeps saved capture links on the same screen", () => {
  expect(navItems).toContainEqual(expect.objectContaining({
    path: "/recorder", label: "Outpost recorder", utility: true,
  }));
  const route = matchRoutes(appRoutes, "/recorder?session=saved")?.at(-1)?.route;
  expect(route?.path).toBe("recorder");
  expect(route?.lazy).toBeTypeOf("function");
});
