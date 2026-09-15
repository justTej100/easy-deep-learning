import { memo } from "react";
import { EdgeLabelRenderer, type Edge, type EdgeProps } from "@xyflow/react";
import { edgeMiddle, edgePath } from "@/components/edgePath";

export type LayerFlowEdge = Edge<{ skip: boolean; label: string; walking: boolean; target: boolean; onInsert: (id: string) => void }, "flow">;

function FlowEdgeView({ id, sourceX, sourceY, targetX, targetY, data, selected }: EdgeProps<LayerFlowEdge>) {
  const { skip, label, walking, target, onInsert } = data!;
  const path = edgePath(sourceX, sourceY, targetX, targetY, skip);
  const mid = edgeMiddle(sourceX, sourceY, targetX, targetY, skip);
  return (
    <>
      <path className={`wire ${selected ? "is-selected" : ""} ${target ? "is-target" : ""}`} d={path} />
      {walking && <path className="wire-pulse" d={path} pathLength={1} />}
      <path className="react-flow__edge-interaction" d={path} fill="none" strokeOpacity={0} strokeWidth={18} />
      <EdgeLabelRenderer>
        <div className="edge-tools nodrag nopan" style={{ transform: `translate(-50%, -50%) translate(${mid.x}px, ${mid.y}px)` }}>
          {label && <span className="edge-shape">{label}</span>}
          <button type="button" className={`edge-add ${target ? "is-target" : ""}`} onClick={() => onInsert(id)} aria-label="Insert a layer here" title="Insert a layer here">
            +
          </button>
        </div>
      </EdgeLabelRenderer>
    </>
  );
}

export const FlowEdge = memo(FlowEdgeView);
