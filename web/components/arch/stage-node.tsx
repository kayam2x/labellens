"use client";
import { Handle, Position, type Node, type NodeProps } from "@xyflow/react";
import { cn } from "@/lib/utils";

export interface StageNodeData extends Record<string, unknown> {
  id: string;
  label: string;
  index: number;
  headline: string;
  hasNumber: boolean;
  selected: boolean;
  onSelect: (id: string) => void;
}
export type StageFlowNode = Node<StageNodeData, "stage">;

export function StageNode({ data }: NodeProps<StageFlowNode>) {
  return (
    <>
      <Handle type="target" position={Position.Left} isConnectable={false} />
      <Handle id="t" type="target" position={Position.Top} isConnectable={false} />
      <button
        type="button"
        onClick={() => data.onSelect(data.id)}
        aria-pressed={data.selected}
        aria-label={`${data.label}. ${data.headline}. Show details.`}
        className={cn(
          "nodrag nopan block w-[188px] rounded-md border bg-surface px-3 py-2.5 text-left transition-colors",
          "hover:bg-surface-2",
          data.selected ? "border-accent bg-surface-2" : "border-border",
        )}
      >
        <span className="font-mono text-[10px] text-muted tabular">{String(data.index).padStart(2, "0")}</span>
        <span className="mt-0.5 block text-sm font-semibold tracking-tight">{data.label}</span>
        <span className={cn("mt-1.5 block font-mono text-[11px] leading-snug tabular", data.hasNumber ? "text-foreground/90" : "text-muted")}>
          {data.headline}
        </span>
      </button>
      <Handle type="source" position={Position.Right} isConnectable={false} />
      <Handle id="b" type="source" position={Position.Bottom} isConnectable={false} />
    </>
  );
}

export type CaptionNode = Node<{ title: string; sub: string }, "caption">;
export function CaptionNodeView({ data }: NodeProps<CaptionNode>) {
  return (
    <div className="w-[188px] select-none px-0.5">
      <div className="text-[11px] font-medium uppercase tracking-wider text-muted">{data.title}</div>
      <div className="text-[11px] text-muted/70">{data.sub}</div>
    </div>
  );
}
