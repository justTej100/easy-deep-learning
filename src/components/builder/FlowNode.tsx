import { memo } from "react";
import { Handle, Position, type Node, type NodeProps } from "@xyflow/react";
import { Glyph } from "@/components/Glyph";
import { nodeSize, type NodeInfo } from "@/core/graph";
import { LAYERS } from "@/core/layers";
import type { NetNode } from "@/core/types";

export type LayerFlowNode = Node<{ node: NetNode; info: NodeInfo; classNames: string[]; caption: string; walking: boolean }, "layer">;

function FlowNodeView({ data, selected }: NodeProps<LayerFlowNode>) {
  const { node, info, classNames, caption, walking } = data;
  const def = LAYERS[node.type];
  const { w, anchor } = nodeSize(node.type);
  const broken = info.used && info.error && !info.waiting;
  const state = [selected && "is-selected", broken && "is-broken", !info.used && "is-loose", info.waiting && "is-waiting", walking && "is-walking"].filter(Boolean).join(" ");
  return (
    <div className={`layer ${state}`} data-kind={def.category} style={{ width: w }}>
      {node.type !== "Input" && !LAYERS[node.type].source && <Handle type="target" position={Position.Left} style={{ top: anchor }} />}
      <svg className="glyph" width={w} height={anchor * 2} viewBox={`0 0 ${w} ${anchor * 2}`} aria-hidden>
        <Glyph type={node.type} params={node.params} ins={info.ins} out={info.out} classNames={classNames} />
      </svg>
      <div className="layer-name">{def.label}</div>
      {caption && <div className="layer-sub">{caption}</div>}
      {broken && <div className="layer-flag">Needs a fix</div>}
      {node.type !== "Output" && <Handle type="source" position={Position.Right} style={{ top: anchor }} />}
    </div>
  );
}

export const FlowNode = memo(FlowNodeView);
