import { useEffect, useState } from "react";
import type { NodeInfo } from "@/core/graph";
import { LAYERS, fmt } from "@/core/layers";
import type { NetNode } from "@/core/types";

type Props = { steps: Array<{ node: NetNode; info: NodeInfo }>; at: number; onStep: (i: number) => void; onClose: () => void };

/** Follows one example through the network, a layer at a time. */
export function Walkthrough({ steps, at, onStep, onClose }: Props) {
  const [playing, setPlaying] = useState(true);
  const end = at >= steps.length - 1;
  useEffect(() => {
    if (!playing || end) return;
    const t = setTimeout(() => onStep(at + 1), 2200);
    return () => clearTimeout(t);
  }, [playing, end, at, onStep]);
  const { node, info } = steps[at];
  const def = LAYERS[node.type];
  return (
    <div className="walk" data-kind={def.category}>
      <div className="walk-text" aria-live="polite">
        <p className="walk-title">
          <strong>{def.label}</strong>
          <span className="mono">
            {node.type !== "Input" && `${info.ins.map((t) => fmt(t.shape)).join(" + ")} → `}
            {info.out && fmt(info.out.shape)}
          </span>
        </p>
        <p>{def.what}</p>
      </div>
      <div className="row">
        <button type="button" className="btn small" disabled={at === 0} onClick={() => (setPlaying(false), onStep(at - 1))}>
          Back
        </button>
        <button type="button" className="btn small" onClick={() => (end ? (onStep(0), setPlaying(true)) : setPlaying(!playing))}>
          {end ? "Replay" : playing ? "Pause" : "Play"}
        </button>
        <button type="button" className="btn small" disabled={end} onClick={() => (setPlaying(false), onStep(at + 1))}>
          Next
        </button>
        <span className="mono walk-count">
          {at + 1}/{steps.length}
        </span>
        <button type="button" className="btn small" onClick={onClose}>
          Done
        </button>
      </div>
    </div>
  );
}
