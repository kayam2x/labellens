"use client";
import "@xyflow/react/dist/style.css";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Background, BackgroundVariant, ReactFlow, type Edge, type Node } from "@xyflow/react";
import { COLUMNS, EDGES, STAGES, stageMetrics, type StageId } from "@/lib/arch";
import type { MetricsResponse } from "@/lib/types";
import { CaptionNodeView, StageNode, type StageFlowNode } from "./stage-node";
import { DetailPanel } from "./detail-panel";

const NODE_W = 188, GAP_X = 44, ROW_H = 92, CAPTION_H = 46;
const VERTICAL = new Set(["ingest-chunking", "verifier-abstain"]);   // stacked in one column
const nodeTypes = { stage: StageNode, caption: CaptionNodeView };

export function ArchFlow({ metrics, unavailableReason }: { metrics: MetricsResponse | null; unavailableReason?: string }) {
  const [selected, setSelected] = useState<StageId>("rerank");
  const onSelect = useCallback((id: string) => setSelected(id as StageId), []);

  const results = useMemo(
    () => Object.fromEntries(STAGES.map((s) => [s.id, stageMetrics(s.id, metrics, unavailableReason)])),
    [metrics, unavailableReason],
  );

  const nodes = useMemo<Node[]>(() => {
    const captions: Node[] = COLUMNS.map((c, i) => ({
      id: `cap-${i}`, type: "caption", position: { x: i * (NODE_W + GAP_X), y: 0 }, data: c,
      draggable: false, selectable: false, focusable: false,
    }));
    const stages: StageFlowNode[] = STAGES.map((s, i) => ({
      id: s.id, type: "stage",
      position: { x: s.col * (NODE_W + GAP_X), y: CAPTION_H + s.row * ROW_H },
      data: {
        id: s.id, label: s.label, index: i + 1, headline: results[s.id].headline,
        hasNumber: results[s.id].status === "measured", selected: s.id === selected, onSelect,
      },
      draggable: false, selectable: false,
    }));
    return [...captions, ...stages];
  }, [results, selected, onSelect]);

  const edges = useMemo<Edge[]>(() => EDGES.map(([a, b]) => ({
    id: `${a}-${b}`, source: a, target: b, type: "smoothstep",
    ...(VERTICAL.has(`${a}-${b}`) ? { sourceHandle: "b", targetHandle: "t" } : {}),
    style: { strokeWidth: 1.25 },
    // Highlight only the edges touching the selected stage.
    className: a === selected || b === selected ? "arch-edge-on" : undefined,
  })), [selected]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      if ((e.target as HTMLElement | null)?.closest("input,textarea,select")) return;
      const order = STAGES.map((s) => s.id);
      const i = order.indexOf(selected);
      setSelected(order[(i + (e.key === "ArrowRight" ? 1 : order.length - 1)) % order.length]);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selected]);

  const idx = STAGES.findIndex((s) => s.id === selected);
  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="h-[300px] shrink-0 border-b border-border" role="group" aria-label="Pipeline stages, left to right">
        <ReactFlow
          className="arch-flow"
          nodes={nodes} edges={edges} nodeTypes={nodeTypes}
          forceColorMode="dark" fitView fitViewOptions={{ padding: "28px" }} minZoom={0.4} maxZoom={1.5}
          nodesDraggable={false} nodesConnectable={false} elementsSelectable={false}
          zoomOnScroll={false} preventScrolling={false} panOnDrag
          proOptions={{ hideAttribution: false }}
        >
          <Background variant={BackgroundVariant.Dots} gap={22} size={1} color="var(--border)" />
                  </ReactFlow>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto">
        <DetailPanel stage={STAGES[idx]} index={idx + 1} metrics={results[selected]} />
      </div>
    </div>
  );
}
