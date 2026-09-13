import { useMemo } from "react";
import { Glyph } from "./Glyph";
import { resolveData } from "@/core/datasets";
import { analyze, nodeSize } from "@/core/graph";
import type { Project } from "@/core/types";
import { edgePath } from "./edgePath";

/** A still picture of a whole network, for cards and the landing page. */
export function NetworkSketch({ project, label }: { project: Project; label: string }) {
  const a = useMemo(() => analyze(project), [project]);
  const { classNames } = resolveData(project.data);
  const nodes = project.nodes.filter((n) => a.info.get(n.id)!.used);
  if (!nodes.length) return null;
  const box = nodes.map((n) => ({ n, ...nodeSize(n.type) }));
  const x0 = Math.min(...box.map((b) => b.n.x));
  const x1 = Math.max(...box.map((b) => b.n.x + b.w));
  const skips = project.edges.some((e) => isSkip(e));
  const y0 = Math.min(...box.map((b) => b.n.y)) - (skips ? 40 : 0);
  const y1 = Math.max(...box.map((b) => b.n.y + b.anchor * 2));
  const byId = new Map(box.map((b) => [b.n.id, b]));

  function isSkip(e: { source: string; target: string }) {
    return a.info.get(e.target)!.depth - a.info.get(e.source)!.depth > 1;
  }

  return (
    <svg className="glyph sketch" viewBox={`${x0} ${y0} ${x1 - x0} ${y1 - y0}`} role="img" aria-label={label}>
      {project.edges.map((e) => {
        const s = byId.get(e.source);
        const t = byId.get(e.target);
        if (!s || !t) return null;
        return <path key={e.id} className="wire" d={edgePath(s.n.x + s.w, s.n.y + s.anchor, t.n.x, t.n.y + t.anchor, isSkip(e))} />;
      })}
      {box.map(({ n }) => {
        const info = a.info.get(n.id)!;
        return (
          <g key={n.id} transform={`translate(${n.x} ${n.y})`}>
            <Glyph type={n.type} params={n.params} ins={info.ins} out={info.out} classNames={classNames} />
          </g>
        );
      })}
    </svg>
  );
}
