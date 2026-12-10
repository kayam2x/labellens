import { describe, expect, it } from "vitest";
import { collapseChips } from "./format";

describe("collapseChips", () => {
  it("leaves runs of one to three alone", () => {
    expect(collapseChips([1], null, false)).toEqual({ shown: [1], hidden: 0 });
    expect(collapseChips([1, 2], null, false)).toEqual({ shown: [1, 2], hidden: 0 });
    expect(collapseChips([1, 2, 3], null, false)).toEqual({ shown: [1, 2, 3], hidden: 0 });
  });
  it("collapses longer runs to the first two plus a count", () => {
    expect(collapseChips([1, 2, 3, 4, 5], null, false)).toEqual({ shown: [1, 2], hidden: 3 });
  });
  it("never hides the active chip", () => {
    expect(collapseChips([1, 2, 3, 4, 5], 4, false)).toEqual({ shown: [1, 2, 4], hidden: 2 });
  });
  it("shows everything once expanded", () => {
    expect(collapseChips([1, 2, 3, 4, 5, 6, 7, 8], null, true)).toEqual({ shown: [1, 2, 3, 4, 5, 6, 7, 8], hidden: 0 });
  });
});
