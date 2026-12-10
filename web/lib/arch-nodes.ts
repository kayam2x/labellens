import { STAGES } from "./arch";

export const NODE_W = 188, GAP_X = 44, ROW_H = 92, CAPTION_H = 46;

/** React Flow sets pointer-events:none on a node that is not selectable, not draggable and has no node-level
 *  handler. Stage nodes are none of those (the <button> inside handles the click), so they must opt in,
 *  or a mouse click never reaches the button and the selected stage cannot change. */
export const STAGE_NODE_STYLE = { pointerEvents: "all" } as const;

export function stageFlowNodes(
  results: Record<string, { headline: string; status: string }>,
  selected: string,
  onSelect: (id: string) => void,
) {
  return STAGES.map((s, i) => ({
    id: s.id, type: "stage" as const,
    position: { x: s.col * (NODE_W + GAP_X), y: CAPTION_H + s.row * ROW_H },
    data: {
      id: s.id, label: s.label, index: i + 1, headline: results[s.id].headline,
      hasNumber: results[s.id].status === "measured", selected: s.id === selected, onSelect,
    },
    draggable: false, selectable: false,
    style: STAGE_NODE_STYLE,
  }));
}
