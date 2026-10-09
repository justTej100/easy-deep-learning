import { denseParams, kerasLayer, last, n, need, num, torchModule, type EmitContext, type Fix, type LayerDef } from "./kit";
import { HEADS, shareError } from "./llm";
import type { Params, Tensor } from "./types";

/** Blocks for physics, for sets of points, and for pictures read as a graph. Their Python is in scienceCode.ts. */

const MAPS = "feature maps (channels×height×width)";
const SET = "a set of points (points×features)";
const POINTS: Fix = { kind: "insert", type: "PicturePoints", label: "Add Picture Points before it" };
const spots = (t: Tensor) => t.shape[1] * t.shape[2];
const furthest = (t: Tensor) => Math.floor(Math.min(t.shape[1], t.shape[2]) / 2);
const reach = (p: Params) => n(p, "neighbors") * n(p, "gap");

const code = (torchName: string, kerasName: string, helpers: string[], args: (c: EmitContext) => string, own: (c: EmitContext) => string = (c) => `${c.ins[0].shape.length === 3 ? c.ins[0].shape[0] : last(c.ins[0].shape)}, `): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torchName}(${own(c)}${args(c)})`), helpers }),
  keras: (c) => ({ ...kerasLayer(c, `${kerasName}(${args(c)})`), helpers }),
});

export const SCIENCE_DEFS: LayerDef[] = [
  {
    type: "FourierOperator",
    stem: "fourier_operator",
    label: "Fourier Operator",
    category: "conv",
    what: "Takes the maps apart into waves, mixes the channels of the slow waves with learned weights, and puts the maps back together.",
    why: "Every wave spans the whole map, so one layer sees everything. The weights belong to waves and not to pixels, so they also fit a finer grid.",
    analogy: "Remixing a song by its bass and treble instead of second by second.",
    fields: [num("modes", "Waves kept", "How many of the slowest waves are kept in each direction. Faster ones only pass through the 1×1 filters.", 1, 32)],
    defaults: { modes: 8 },
    infer: ([t], p) => {
      const bad = need("Fourier Operator", t, [3], MAPS);
      if (bad) return bad;
      const most = furthest(t);
      if (most < 1) return { error: "Fourier Operator needs maps of at least 2×2.", fix: { kind: "remove", label: "Remove this layer" } };
      if (n(p, "modes") > most) return { error: `Maps of ${t.shape[1]}×${t.shape[2]} hold at most ${most} waves in each direction, not ${p.modes}.`, fix: { kind: "set", key: "modes", value: most, label: `Keep ${most}` } };
      return { out: { shape: t.shape } };
    },
    // Two numbers per weight, for waves that lean left and right, plus the 1×1 filters.
    params: ([t], p) => 4 * n(p, "modes") ** 2 * t.shape[0] ** 2 + denseParams(t.shape[0], t.shape[0]),
    summary: (p) => `${p.modes} waves each way`,
    ...code("FourierOperator", "fourier_operator", ["fourier_operator"], (c) => `modes=${c.p.modes}`),
  },
  {
    type: "SliceAttention",
    stem: "slices",
    label: "Slice Attention",
    category: "conv",
    what: "Sorts all spots into a few learned groups, lets the groups look at each other, and hands the result back to every spot. A small dense part follows.",
    why: "Spots that behave alike belong together, even far apart. Comparing 32 groups is far cheaper than comparing thousands of spots.",
    analogy: "Every district sends one speaker to the meeting, who reports back home.",
    fields: [{ ...HEADS, help: "Each head sorts the spots into groups of its own." }, num("slices", "Groups", "How many groups the spots are sorted into. The paper uses 32 or 64.", 1, 256), num("ratio", "Widen by", "How many times wider the dense part gets in the middle.", 1, 8)],
    defaults: { heads: 4, slices: 32, ratio: 2 },
    infer: ([t], p) => need("Slice Attention", t, [3], MAPS) ?? shareError("Slice Attention", t.shape[0], n(p, "heads"), "heads", "heads") ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, heads, slices, wide] = [t.shape[0], n(p, "heads"), n(p, "slices"), t.shape[0] * n(p, "ratio")];
      const size = d / heads;
      return 2 * (9 * d * d + d) + heads + denseParams(size, slices) + 3 * size * size + denseParams(d, d) + 4 * d + denseParams(d, wide) + denseParams(wide, d);
    },
    summary: (p) => `${p.slices} groups, ${p.heads} head${p.heads === 1 ? "" : "s"}`,
    ...code("SliceAttention", "slice_attention", ["slice_attention"], (c) => `heads=${c.p.heads}, slices=${c.p.slices}, ratio=${c.p.ratio}`),
  },
  {
    type: "VisionGraphBlock",
    stem: "graph",
    label: "Vision Graph Block",
    category: "conv",
    what: "Links every spot to the spots that look most like it, wherever they are, and reads what stands out there. A small dense part follows.",
    why: "Objects are not square. Links can follow the shape of a thing, where a filter always reads the same square.",
    analogy: "Asking the people who think like you, not the ones who sit next to you.",
    fields: [
      num("neighbors", "Links", "How many similar spots each spot reads. It counts as its own first one. The paper uses 9 to 18.", 1, 64),
      num("gap", "Gap", "2 takes every second one from a list twice as long, which reaches further.", 1, 8),
      num("ratio", "Widen by", "How many times wider the dense part gets in the middle.", 1, 8),
    ],
    defaults: { neighbors: 9, gap: 1, ratio: 4 },
    infer: ([t], p) => {
      const bad = need("Vision Graph Block", t, [3], MAPS);
      if (bad) return bad;
      if (t.shape[0] % 2) return { error: `Vision Graph Block works in four groups and needs an even number of channels, not ${t.shape[0]}.`, fix: { kind: "insert", type: "Conv2d", label: "Add a Conv 2D before it" } };
      if (reach(p) > spots(t)) {
        const most = Math.floor(spots(t) / n(p, "gap"));
        return { error: `${p.neighbors} links with a gap of ${p.gap} need ${reach(p)} spots, but there are only ${spots(t)}.`, fix: most ? { kind: "set", key: "neighbors", value: Math.min(64, most), label: `Use ${Math.min(64, most)} links` } : { kind: "set", key: "gap", value: 1, label: "Use no gap" } };
      }
      return { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const d = t.shape[0];
      const mix = (i: number, o: number, groups = 1) => (i * o) / groups + 3 * o;
      return mix(d, d) + mix(2 * d, 2 * d, 4) + mix(2 * d, d) + mix(d, n(p, "ratio") * d) + mix(n(p, "ratio") * d, d);
    },
    summary: (p) => `${p.neighbors} link${p.neighbors === 1 ? "" : "s"}${p.gap === 1 ? "" : `, gap ${p.gap}`}`,
    ...code("VisionGraphBlock", "vision_graph_block", ["vision_graph"], (c) => `neighbors=${c.p.neighbors}, gap=${c.p.gap}, ratio=${c.p.ratio}`),
  },
  {
    type: "PicturePoints",
    stem: "points",
    label: "Picture Points",
    category: "sequence",
    what: "Keeps only the brightest pixels and writes each one down as its place and its color.",
    why: "It turns a picture into a loose set of points, like those of a 3D scanner. Empty background costs nothing.",
    analogy: "Describing a constellation by listing its stars.",
    peeks: () => true,
    fields: [num("points", "Points", "How many of the brightest pixels are kept.", 1, 4096)],
    defaults: { points: 128 },
    infer: ([t], p) => {
      const bad = need("Picture Points", t, [3], "a picture (channels×height×width)");
      if (bad) return bad;
      if (n(p, "points") > spots(t)) return { error: `The picture has only ${spots(t)} pixels, so ${p.points} points cannot be taken.`, fix: { kind: "set", key: "points", value: Math.min(4096, spots(t)), label: `Take ${Math.min(4096, spots(t))}` } };
      return { out: { shape: [n(p, "points"), t.shape[0] + 2] } };
    },
    params: () => 0,
    summary: (p) => `${p.points} brightest`,
    ...code("PicturePoints", "picture_points", ["picture_points"], (c) => `${c.p.points}`, () => ""),
  },
  {
    type: "InducedSetAttention",
    stem: "induced",
    label: "Induced Set Attention",
    category: "sequence",
    what: "A few learned vectors read the whole set. Then every point reads those few vectors.",
    why: "All points still learn about each other, but through a small go-between, so large sets stay affordable. The order of the points does not matter.",
    analogy: "Neighbors who leave and read notes on one shared board.",
    peeks: () => true,
    fields: [num("dim", "Vector size", "How many numbers describe each point afterwards.", 1, 2048), HEADS, num("inducing", "Learned vectors", "How many go-betweens there are. The paper uses 16 or 32.", 1, 256)],
    defaults: { dim: 96, heads: 4, inducing: 16 },
    infer: ([t], p) => need("Induced Set Attention", t, [2], SET, POINTS) ?? shareError("Induced Set Attention", n(p, "dim"), n(p, "heads"), "heads", "heads") ?? { out: { shape: [t.shape[0], n(p, "dim")] } },
    params: ([t], p) => {
      const d = n(p, "dim");
      return n(p, "inducing") * d + 5 * denseParams(d, d) + 3 * denseParams(last(t.shape), d) + 8 * d;
    },
    summary: (p) => `${p.dim} wide, ${p.inducing} go-between${p.inducing === 1 ? "" : "s"}`,
    ...code("InducedSetAttention", "induced_set_attention", ["set_look", "induced_set"], (c) => `${c.p.dim}, heads=${c.p.heads}, inducing=${c.p.inducing}`),
  },
  {
    type: "AttentionSetPool",
    stem: "set_pool",
    label: "Attention Set Pool",
    category: "sequence",
    what: "One or more learned questions read the whole set. Only their answers are kept.",
    why: "An average treats every point alike. A learned question picks the points that matter.",
    analogy: "An interviewer who asks a crowd one good question.",
    peeks: () => true,
    fields: [num("seeds", "Questions", "How many vectors come out. One is enough to name the whole set.", 1, 64), HEADS],
    defaults: { seeds: 1, heads: 4 },
    infer: ([t], p) => need("Attention Set Pool", t, [2], SET, POINTS) ?? shareError("Attention Set Pool", last(t.shape), n(p, "heads"), "heads", "heads") ?? { out: { shape: [n(p, "seeds"), last(t.shape)] } },
    params: ([t], p) => n(p, "seeds") * last(t.shape) + 4 * denseParams(last(t.shape), last(t.shape)) + 4 * last(t.shape),
    summary: (p) => `${p.seeds} question${p.seeds === 1 ? "" : "s"}`,
    ...code("AttentionSetPool", "attention_set_pool", ["set_look", "set_pool"], (c) => `seeds=${c.p.seeds}, heads=${c.p.heads}`),
  },
];
