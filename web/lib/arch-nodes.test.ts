import { describe, expect, it } from "vitest";
import { STAGES } from "./arch";
import { STAGE_NODE_STYLE, stageFlowNodes } from "./arch-nodes";

describe("architecture stage nodes", () => {
  const results = Object.fromEntries(STAGES.map((s) => [s.id, { headline: "h", status: "measured" }]));
  const nodes = stageFlowNodes(results, "rerank", () => {});

  it("builds one node per stage", () => {
    expect(nodes.map((n) => n.id)).toEqual(STAGES.map((s) => s.id));
  });

  // React Flow gives a node pointer-events:none unless it is selectable, draggable or has a node-level handler.
  // Without this a mouse click never reaches the stage button and the selection stays on Rerank.
  it("every stage node can receive mouse clicks", () => {
    for (const n of nodes) {
      expect(n.selectable || n.draggable || n.style?.pointerEvents === "all", n.id).toBe(true);
    }
    expect(STAGE_NODE_STYLE.pointerEvents).toBe("all");
  });

  it("marks only the selected stage", () => {
    expect(nodes.filter((n) => n.data.selected).map((n) => n.id)).toEqual(["rerank"]);
  });
});
