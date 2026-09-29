import { useMemo } from "react";
import { Glyph, type GlyphProps } from "./Glyph";
import { resolveData } from "@/core/datasets";
import { analyze, nodeSize, straight } from "@/core/graph";
import type { Project } from "@/core/types";
import { LANE, edgePath } from "./edgePath";

/** What to draw for every layer that is part of the network. */
export function glyphsOf(project: Project): Map<string, GlyphProps> {
  const a = analyze(project);
  const { classNames } = resolveData(project.data);
  const used = project.nodes.filter((n) => a.info.get(n.id)!.used);
  return new Map(used.map((n) => [n.id, { type: n.type, params: n.params, ins: a.info.get(n.id)!.ins, out: a.info.get(n.id)!.out, classNames }]));
}

/**
 * A still picture of a whole network, for cards and the landing page. With
 * `shared`, layers point to drawings that are already on the page.
 */
export function NetworkSketch({ project, label, shared }: { project: Project; label: string; shared?: (glyph: GlyphProps) => string }) {
  const a = useMemo(() => analyze(project), [project]);
  const glyphs = useMemo(() => glyphsOf(project), [project]);
  const nodes = project.nodes.filter((n) => glyphs.has(n.id));
  if (!nodes.length) return null;
  const box = nodes.map((n) => ({ n, ...nodeSize(n.type) }));
  const byId = new Map(box.map((b) => [b.n.id, b]));
  const x1 = Math.max(...box.map((b) => b.n.x + b.w));
  const skips = project.edges.some((e) => isSkip(e));
  const x0 = Math.min(...box.map((b) => b.n.x)) - (skips ? LANE + 4 : 0);
  const y0 = Math.min(...box.map((b) => b.n.y)) - (skips ? 40 : 0);
  const y1 = Math.max(...box.map((b) => b.n.y + b.anchor * 2));

  function isSkip(e: { source: string; target: string }) {
    const [s, t] = [byId.get(e.source), byId.get(e.target)];
    return Boolean(s && t) && a.info.get(e.target)!.depth - a.info.get(e.source)!.depth > 1 && !straight(nodes, s!.n, t!.n);
  }

  const wires = project.edges.flatMap((e) => {
    const [s, t] = [byId.get(e.source), byId.get(e.target)];
    return s && t ? [edgePath(s.n.x + s.w, s.n.y + s.anchor, t.n.x, t.n.y + t.anchor, isSkip(e))] : [];
  });
  return (
    <svg className="glyph sketch" viewBox={`${x0} ${y0} ${x1 - x0} ${y1 - y0}`} role="img" aria-label={label}>
      <path className="wire" d={wires.join(" ")} />
      {box.map(({ n }) =>
        shared ? (
          <use key={n.id} href={`#${shared(glyphs.get(n.id)!)}`} x={n.x} y={n.y} />
        ) : (
          <g key={n.id} transform={`translate(${n.x} ${n.y})`}>
            <Glyph {...glyphs.get(n.id)!} />
          </g>
        ),
      )}
    </svg>
  );
}
