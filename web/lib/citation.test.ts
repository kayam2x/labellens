import { describe, expect, it } from "vitest";
import { resolveCitation } from "./format";

const c = (n: number, span: string) => ({ n, span });

describe("resolveCitation", () => {
  const turns = [{ id: 1, citations: [c(1, "old answer")] }, { id: 2, citations: [c(1, "new answer")] }];
  it("keys by turn id and n, so two answers with [1] do not collide", () => {
    expect(resolveCitation(turns, { turn: 1, n: 1 })?.span).toBe("old answer");
    expect(resolveCitation(turns, { turn: 2, n: 1 })?.span).toBe("new answer");
  });
  it("returns null for nothing active or an unknown citation", () => {
    expect(resolveCitation(turns, null)).toBeNull();
    expect(resolveCitation(turns, { turn: 1, n: 9 })).toBeNull();
  });
});
