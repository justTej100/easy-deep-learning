import { netContext, resolveData } from "./datasets";
import { LAYERS, cleanParams, fmt, type Fix } from "./layers";
import type { LayerType, NetEdge, NetNode, Params, Project, Tensor } from "./types";

export type NodeInfo = {
  ins: Tensor[];
  out: Tensor | null;
  error: string | null;
  /** The problem is upstream, not here. */
  waiting: boolean;
  fix: Fix | null;
  warning: string | null;
  params: number;
  /** On a path to the output. Anything else is left out of training and export. */
  used: boolean;
  /** Column in the drawing: longest path from the input. */
  depth: number;
};

export type Analysis = {
  /** Topological order of all nodes. */
  order: string[];
  info: Map<string, NodeInfo>;
  ok: boolean;
  /** First thing to fix, in reading order. */
  problem: { id: string; message: string } | null;
  issueCount: number;
  totalParams: number;
};

type Graph = Pick<Project, "nodes" | "edges">;

export const sourcesOf = (g: Graph, id: string) => g.edges.filter((e) => e.target === id).map((e) => e.source);
export const targetsOf = (g: Graph, id: string) => g.edges.filter((e) => e.source === id).map((e) => e.target);

function reach(g: Graph, start: string, step: (g: Graph, id: string) => string[]): Set<string> {
  const seen = new Set([start]);
  const stack = [start];
  while (stack.length) {
    for (const next of step(g, stack.pop()!)) {
      if (!seen.has(next)) {
        seen.add(next);
        stack.push(next);
      }
    }
  }
  return seen;
}

export const upstream = (g: Graph, id: string) => reach(g, id, sourcesOf);
export const downstream = (g: Graph, id: string) => reach(g, id, targetsOf);

/** null when the graph has a cycle. */
export function topoSort(g: Graph): string[] | null {
  const left = new Map(g.nodes.map((n) => [n.id, sourcesOf(g, n.id).length]));
  const queue = g.nodes.filter((n) => left.get(n.id) === 0).map((n) => n.id);
  const order: string[] = [];
  while (queue.length) {
    const id = queue.shift()!;
    order.push(id);
    for (const t of targetsOf(g, id)) {
      left.set(t, left.get(t)! - 1);
      if (left.get(t) === 0) queue.push(t);
    }
  }
  return order.length === g.nodes.length ? order : null;
}

export function analyze(p: Pick<Project, "nodes" | "edges" | "data">): Analysis {
  const ctx = netContext(resolveData(p.data));
  const byId = new Map(p.nodes.map((n) => [n.id, n]));
  const order = topoSort(p) ?? p.nodes.map((n) => n.id);
  const output = p.nodes.find((n) => n.type === "Output");
  const used = output ? upstream(p, output.id) : new Set<string>();
  const info = new Map<string, NodeInfo>();

  for (const id of order) {
    const node = byId.get(id)!;
    const def = LAYERS[node.type];
    const sources = sourcesOf(p, id);
    const upstreamInfo = sources.map((s) => info.get(s));
    const item: NodeInfo = {
      ins: upstreamInfo.flatMap((i) => (i?.out ? [i.out] : [])),
      out: null,
      error: null,
      waiting: false,
      fix: null,
      warning: null,
      params: 0,
      used: used.has(id),
      depth: Math.max(-1, ...upstreamInfo.map((i) => i?.depth ?? -1)) + 1,
    };
    const captions = item.ins.some((t) => t.captions);
    if (node.type !== "Input" && !def.source && sources.length === 0) {
      item.error = node.type === "Output" ? "Nothing reaches the output yet. Connect a layer to it." : "Nothing is connected to this layer.";
    } else if (upstreamInfo.some((i) => !i?.out)) {
      item.error = "Waiting for an earlier layer to be fixed.";
      item.waiting = true;
    } else if (captions && !def.meets && item.ins.some((t) => !t.captions)) {
      item.error = `${def.label} would mix the data with the captions. Only a Match layer can bring them together.`;
    } else if (captions && node.type === "Output") {
      item.error = "This branch only reads the captions. Bring it together with the data in a Match layer first.";
    } else {
      const result = def.infer(item.ins, node.params, ctx);
      if ("error" in result) {
        item.error = result.error;
        item.fix = result.fix ?? null;
      } else if (ctx.task === "write" && def.peeks?.(node.params)) {
        item.error = `${def.label} can see the letters it is supposed to guess.`;
        item.fix = def.peekFix ?? { kind: "remove", label: "Remove this layer" };
      } else {
        item.out = def.source || (captions && !def.meets) ? { ...result.out, captions: true } : result.out;
        item.params = def.params(item.ins, node.params, ctx);
      }
    }
    if (!item.used) item.warning = "Not connected to the output, so it is left out of training and code.";
    else if (node.type === "Softmax" && targetsOf(p, id).some((t) => byId.get(t)?.type === "Output")) {
      item.warning = "Output already applies softmax. A second one here slows learning, so you can remove it.";
    }
    info.set(id, item);
  }

  const broken = order.filter((id) => info.get(id)!.used && info.get(id)!.error);
  const first = broken.find((id) => !info.get(id)!.waiting);
  const missing = !output || !p.nodes.some((n) => n.type === "Input");
  return {
    order,
    info,
    ok: !missing && broken.length === 0,
    problem: first ? { id: first, message: `${LAYERS[byId.get(first)!.type].label}: ${info.get(first)!.error}` } : null,
    issueCount: broken.filter((id) => !info.get(id)!.waiting).length,
    totalParams: order.reduce((a, id) => a + (info.get(id)!.used ? info.get(id)!.params : 0), 0),
  };
}

/* ------------------------------------------------------------------ */
/* Edits. Each returns a new project and keeps the wiring intact.      */

let counter = 0;
export const newId = (stem: string) => `${stem.toLowerCase()}-${Date.now().toString(36)}${(counter++).toString(36)}`;

export const makeNode = (type: LayerType, params?: Params, id = newId(type)): NetNode => ({
  id,
  type,
  params: cleanParams(type, { ...LAYERS[type].defaults, ...params }),
  x: 0,
  y: 0,
});

export const makeEdge = (source: string, target: string): NetEdge => ({ id: `${source}~${target}`, source, target });

const uniqueEdges = (edges: NetEdge[]) => [...new Map(edges.map((e) => [e.id, e])).values()];

const tidyIfAuto = (p: Project) => (p.autoLayout ? layout(p) : p);

/** A layer that starts its own stream waits below the others until something is connected to it. */
const addLoose = (p: Project, node: NetNode): Project => tidyIfAuto({ ...p, nodes: [...p.nodes, { ...node, y: Math.max(...p.nodes.map((n) => n.y)) + PITCH }] });

/** Put a layer in the middle of a connection. */
export function insertOnEdge(p: Project, edgeId: string, node: NetNode): Project {
  if (LAYERS[node.type].source) return addLoose(p, node);
  const edge = p.edges.find((e) => e.id === edgeId);
  if (!edge) return p;
  const a = p.nodes.find((n) => n.id === edge.source)!;
  const b = p.nodes.find((n) => n.id === edge.target)!;
  const placed = { ...node, x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
  // Replace in place so the input order of Concat stays put.
  const edges = p.edges.flatMap((e) => (e.id === edgeId ? [makeEdge(e.source, node.id), makeEdge(node.id, e.target)] : [e]));
  return tidyIfAuto({ ...p, nodes: [...p.nodes, placed], edges: uniqueEdges(edges) });
}

/** Add a layer right after another one; whatever followed now follows the new layer. */
export function insertAfter(p: Project, afterId: string | null, node: NetNode): Project {
  if (LAYERS[node.type].source) return addLoose(p, node);
  const output = p.nodes.find((n) => n.type === "Output");
  let after = p.nodes.find((n) => n.id === afterId);
  if (!after || after.type === "Output") {
    const src = output ? sourcesOf(p, output.id)[0] : undefined;
    after = p.nodes.find((n) => n.id === src) ?? p.nodes.find((n) => n.type === "Input");
  }
  if (!after) return p;
  const source = after.id;
  const outgoing = targetsOf(p, source);
  const placed = { ...node, x: after.x + nodeSize(after.type).w + GAP, y: after.y };
  const edges = p.edges.flatMap((e) => (e.source === source ? [makeEdge(node.id, e.target)] : [e]));
  const wired = [...edges, makeEdge(source, node.id)];
  if (outgoing.length === 0 && output && sourcesOf(p, output.id).length === 0) wired.push(makeEdge(node.id, output.id));
  const shift = nodeSize(node.type).w + GAP;
  const later = downstream(p, source);
  const nodes = p.nodes.map((n) => (!p.autoLayout && n.id !== source && later.has(n.id) ? { ...n, x: n.x + shift } : n));
  return tidyIfAuto({ ...p, nodes: [...nodes, placed], edges: uniqueEdges(wired) });
}

export function insertBefore(p: Project, targetId: string, node: NetNode): Project {
  const edge = p.edges.find((e) => e.target === targetId);
  return edge ? insertOnEdge(p, edge.id, node) : p;
}

/** Remove layers and reconnect their neighbours. Input and Output stay. */
export function removeNodes(p: Project, ids: string[]): Project {
  let { nodes, edges } = p;
  for (const id of ids) {
    const node = nodes.find((n) => n.id === id);
    if (!node || node.type === "Input" || node.type === "Output") continue;
    const g = { nodes, edges };
    const sources = sourcesOf(g, id);
    const main = sources[0];
    edges = uniqueEdges(
      edges.flatMap((e) => {
        if (e.target === id) return [];
        if (e.source !== id) return [e];
        return main ? [makeEdge(main, e.target)] : [];
      }),
    );
    nodes = nodes.filter((n) => n.id !== id);
  }
  return tidyIfAuto({ ...p, nodes, edges });
}

export const removeEdge = (p: Project, id: string): Project => ({ ...p, edges: p.edges.filter((e) => e.id !== id) });

export function canConnect(p: Graph, source: string | null, target: string | null): boolean {
  if (!source || !target || source === target) return false;
  const a = p.nodes.find((n) => n.id === source);
  const b = p.nodes.find((n) => n.id === target);
  if (!a || !b || a.type === "Output" || b.type === "Input" || LAYERS[b.type].source) return false;
  return !downstream(p, target).has(source);
}

/** Single-input layers swap their input; Add and Concat gain a branch. */
export function connect(p: Project, source: string, target: string): Project {
  if (!canConnect(p, source, target)) return p;
  const multi = LAYERS[p.nodes.find((n) => n.id === target)!.type].multi;
  const kept = multi ? p.edges : p.edges.filter((e) => e.target !== target);
  return tidyIfAuto({ ...p, edges: uniqueEdges([...kept, makeEdge(source, target)]) });
}

export function setParams(p: Project, id: string, params: Params): Project {
  return { ...p, nodes: p.nodes.map((n) => (n.id === id ? { ...n, params: cleanParams(n.type, { ...n.params, ...params }) } : n)) };
}

export function applyFix(p: Project, id: string, fix: Fix): Project {
  if (fix.kind === "set") return setParams(p, id, { [fix.key]: fix.value });
  if (fix.kind === "remove") return removeNodes(p, [id]);
  if (fix.kind === "input") {
    const input = p.nodes.find((n) => n.type === "Input");
    return input ? connect(p, input.id, id) : p;
  }
  if (fix.kind === "captions") {
    const tower = [makeNode("Captions"), makeNode("Embedding", { dim: 64 }), makeNode("LearnedPosition"), makeNode("TransformerDecoder", { heads: 4, ff: 256, layers: 1 }), makeNode("LastStep"), makeNode("Linear", { units: fix.size })];
    const ids = [...tower.map((n) => n.id), id];
    return tidyIfAuto({ ...p, nodes: [...p.nodes, ...tower], edges: [...p.edges, ...ids.slice(1).map((t, i) => makeEdge(ids[i], t))] });
  }
  if (fix.kind === "swap") {
    return { ...p, nodes: p.nodes.map((n) => (n.id === id ? { ...n, type: fix.type, params: cleanParams(fix.type, { ...LAYERS[fix.type].defaults, ...n.params }) } : n)) };
  }
  return insertBefore(p, id, makeNode(fix.type));
}

/** Apply every one-click fix until none are left. */
export function autoFix(p: Project): Project {
  let current = p;
  for (let i = 0; i < 24; i++) {
    const { problem, info } = analyze(current);
    const fix = problem && info.get(problem.id)!.fix;
    if (!fix) return current;
    current = applyFix(current, problem.id, fix);
  }
  return current;
}

/** Earlier layers whose output could join this Add or Concat. */
export function branchCandidates(p: Project, a: Analysis, id: string): string[] {
  const node = p.nodes.find((n) => n.id === id);
  if (!node || !LAYERS[node.type].multi) return [];
  const have = new Set(sourcesOf(p, id));
  const later = downstream(p, id);
  const ctx = netContext(resolveData(p.data));
  const ins = a.info.get(id)?.ins ?? [];
  return a.order.filter((other) => {
    const out = a.info.get(other)?.out;
    if (!out || have.has(other) || later.has(other)) return false;
    if (!LAYERS[node.type].meets && ins.some((t) => Boolean(t.captions) !== Boolean(out.captions))) return false;
    return ins.length === 0 || "out" in LAYERS[node.type].infer([...ins, out], node.params, ctx);
  });
}

/* ------------------------------------------------------------------ */
/* Layout: left to right, one column per depth.                        */

export const GAP = 84;
const TIGHT_GAP = 40;
/** `anchor` is how far down the wires attach, so every layer lines up. */
export const nodeSize = (type: LayerType) => (LAYERS[type].slim ? { w: 76, h: 88, anchor: 28 } : { w: 132, h: 176, anchor: 64 });

/** Can a wire run straight from one layer to the other, or is something in the way? */
export function straight(nodes: NetNode[], source: NetNode, target: NetNode): boolean {
  const line = (n: NetNode) => n.y + nodeSize(n.type).anchor;
  const y = line(source);
  if (Math.abs(y - line(target)) > 4) return false;
  return !nodes.some((n) => n.x > source.x && n.x < target.x && Math.abs(line(n) - y) < nodeSize(n.type).anchor + 30);
}

const PITCH = 214;
const BELOW = 112;
/** Room for a layer plus a skip connection arching over it. */
const ABOVE = 108;
const ROW_GAP = 48;

export function layout(p: Project): Project {
  const a = analyze(p);
  const byId = new Map(p.nodes.map((n) => [n.id, n]));
  const depth = (id: string) => a.info.get(id)!.depth;
  const used = (id: string) => a.info.get(id)!.used;
  const byDepth: string[][] = [];
  for (const id of a.order) (byDepth[depth(id)] ??= []).push(id);

  const mids = new Map<string, number>();
  const columns = byDepth.filter(Boolean).map((ids) => {
    const wanted = (id: string) => {
      const from = sourcesOf(p, id).flatMap((s) => (mids.has(s) ? [mids.get(s)!] : []));
      return from.length ? from.reduce((m, v) => m + v, 0) / from.length : 0;
    };
    // Layers that lead to the output keep the center line; loose ones go below.
    const sorted = [...ids].sort((m, n) => Number(used(n)) - Number(used(m)) || wanted(m) - wanted(n));
    const main = ids.filter(used).length;
    const top = main ? -((main - 1) * PITCH) / 2 : PITCH;
    sorted.forEach((id, i) => mids.set(id, top + i * PITCH));
    const changes = ids.some((id) => {
      const it = a.info.get(id)!;
      return byId.get(id)!.type === "Input" || !it.out || !it.ins[0] || fmt(it.out.shape) !== fmt(it.ins[0].shape);
    });
    const at = depth(ids[0]);
    return {
      ids: sorted,
      width: Math.max(...ids.map((id) => nodeSize(byId.get(id)!.type).w)),
      gap: changes ? GAP : TIGHT_GAP,
      // A row may only end where a single wire crosses, so branches stay in one piece.
      canBreak: p.edges.filter((e) => depth(e.source) < at && depth(e.target) >= at).length <= 1,
    };
  });

  // Long networks wrap onto rows, like text, so they stay readable.
  const widthOf = (cs: typeof columns) => cs.reduce((w, c) => w + c.width + c.gap, 0);
  const blocks: Array<typeof columns> = [];
  for (const c of columns) {
    if (c.canBreak || !blocks.length) blocks.push([c]);
    else blocks[blocks.length - 1].push(c);
  }
  const rowWidth = Math.max(880, Math.sqrt(widthOf(columns) * 400));
  // A shortcut across many layers would force one endless row, so let it continue on the next one.
  const pieces = blocks.flatMap((b) => {
    if (widthOf(b) <= rowWidth * 1.2) return [b];
    const parts: Array<typeof columns> = [[b[0]]];
    for (let i = 1; i < b.length; i++) {
      if (b[i].ids.length === 1 && b[i - 1].ids.length === 1) parts.push([b[i]]);
      else parts[parts.length - 1].push(b[i]);
    }
    return parts;
  });
  const fill = (limit: number) => {
    const rows: Array<typeof columns> = [[]];
    for (const b of pieces) {
      const row = rows[rows.length - 1];
      if (row.length && widthOf(row) + widthOf(b) - b[b.length - 1].gap > limit) rows.push([...b]);
      else row.push(...b);
    }
    return rows;
  };
  // A wide piece may bring one neighbor along. Then use the narrowest rows that need no extra one, so none ends up nearly empty.
  let widest = Math.max(rowWidth, ...pieces.map((b) => widthOf(b) + 220));
  const count = fill(widest).length;
  while (count > 1 && widest > 400 && fill(widest - 20).length === count) widest -= 20;
  const rows = fill(widest);

  const pos = new Map<string, { x: number; y: number }>();
  let edge = 0;
  rows.forEach((row, r) => {
    const all = row.flatMap((c) => c.ids.map((id) => mids.get(id)!));
    const above = ABOVE - Math.min(...all);
    const line = r === 0 ? 0 : edge + ROW_GAP + above;
    let left = 0;
    for (const c of row) {
      for (const id of c.ids) {
        const size = nodeSize(byId.get(id)!.type);
        pos.set(id, { x: Math.round(left + (c.width - size.w) / 2), y: Math.round(line + mids.get(id)! - size.anchor) });
      }
      left += c.width + c.gap;
    }
    edge = line + Math.max(...all) + BELOW;
  });
  return { ...p, autoLayout: true, nodes: p.nodes.map((n) => ({ ...n, ...pos.get(n.id)! })) };
}
