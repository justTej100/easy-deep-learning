import { convNorm, denseParams, kerasLayer, n, need, num, torchModule, type EmitContext, type Field, type Infer, type LayerDef } from "./kit";
import type { Params, Tensor } from "./types";

/** Filters that change with the picture: where they look, what they weigh, and which paths they trust. */

const MAPS = "feature maps (channels×height×width)";
const FILTERS = num("filters", "Filters", "How many channels come out.", 1, 2048);
const STRIDE = num("stride", "Step", "How far the filter moves. 2 halves the image.", 1, 4);
const KERNEL: Field = { kind: "select", key: "kernel", label: "Filter size", help: "How far each pixel looks around.", options: ["3", "5", "7", "9"].map((value) => ({ value, label: `${value}×${value}` })) };
const SHARED = num("group", "Channels per filter", "This many channels share one filter. More channels per filter means fewer weights. The original uses 16.", 1, 64);

const made = (torchName: string, kerasName: string, helpers: string[], args: (c: EmitContext) => string): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torchName}(${c.ins[0].shape[0]}, ${args(c)})`), helpers }),
  keras: (c) => ({ ...kerasLayer(c, `${kerasName}(${args(c)})`), helpers }),
});
const resized = (t: Tensor, p: Params): Infer => ({ out: { shape: [n(p, "filters"), ...t.shape.slice(1).map((s) => Math.ceil(s / n(p, "stride")))] } });
const shortcut = (t: Tensor, p: Params) => (t.shape[0] === p.filters && p.stride === 1 ? 0 : convNorm(t.shape[0], n(p, "filters"), 1));
const sized = (p: Params) => `${p.filters} filters${p.stride === 1 ? "" : `, step ${p.stride}`}`;
const quarter = (v: number) => Math.max(1, Math.floor(v / 4));

const involution = (d: number, p: Params) => convNorm(d, quarter(d), 1) + denseParams(quarter(d), (n(p, "kernel") ** 2 * d) / n(p, "group"));
const omni = (i: number, o: number, banks: number) => {
  const small = Math.max(16, Math.floor(i / 16));
  return banks * 9 * i * o + convNorm(i, small, 1) + denseParams(small, i) + denseParams(small, 9) + denseParams(small, o) + (banks > 1 ? denseParams(small, banks) : 0);
};
const splitSmall = (p: Params) => Math.max(32, Math.floor((quarter(n(p, "filters")) * n(p, "paths")) / 4));
/** The largest number up to `most` that divides `d`. */
const fitting = (d: number, most: number) => {
  let best = Math.min(d, most);
  while (d % best) best--;
  return best;
};
const uneven = (d: number, parts: number, key: string, text: string): Infer | null =>
  d % parts ? { error: `${text} ${d} channels do not divide by ${parts}.`, fix: { kind: "set", key, value: fitting(d, parts), label: `Use ${fitting(d, parts)}` } } : null;

export const DYNAMIC_DEFS: LayerDef[] = [
  {
    type: "InvolutionLayer",
    stem: "involution",
    label: "Involution",
    category: "conv",
    what: "Every pixel makes its own filter from what it sees, and uses it on the pixels around it.",
    why: "A normal filter is the same everywhere. Here the sky and a face get different ones, and many channels share each filter.",
    analogy: "Choosing new glasses for every spot you look at.",
    fields: [KERNEL, SHARED],
    defaults: { kernel: "7", group: 16 },
    infer: ([t], p) => need("Involution", t, [3], MAPS) ?? uneven(t.shape[0], n(p, "group"), "group", "Involution shares filters between equal groups of channels.") ?? { out: { shape: t.shape } },
    params: ([t], p) => involution(t.shape[0], p),
    summary: (p) => `${p.kernel}×${p.kernel}`,
    ...made("Involution", "involution", ["squeeze", "involution"], (c) => `kernel=${c.p.kernel}, group=${c.p.group}`),
  },
  {
    type: "RedNetBlock",
    stem: "rednet",
    label: "RedNet Block",
    category: "conv",
    what: "A residual block that narrows, lets every pixel filter its surroundings with a filter of its own, then widens.",
    why: "It can look 7 pixels wide with fewer weights than a ResNet block needs for 3.",
    analogy: "A tailor who cuts each piece to fit instead of using one pattern.",
    fields: [FILTERS, STRIDE, KERNEL, SHARED],
    defaults: { filters: 64, stride: 1, kernel: "7", group: 16 },
    infer: ([t], p) => need("RedNet Block", t, [3], MAPS) ?? uneven(quarter(n(p, "filters")), n(p, "group"), "group", "The middle of a RedNet Block is a quarter as wide as its output.") ?? resized(t, p),
    params: ([t], p) => {
      const [i, o, w] = [t.shape[0], n(p, "filters"), quarter(n(p, "filters"))];
      return convNorm(i, w, 1) + involution(w, p) + 2 * w + convNorm(w, o, 1) + shortcut(t, p);
    },
    summary: sized,
    ...made("RedNetBlock", "rednet_block", ["squeeze", "involution", "rednet"], (c) => `${c.p.filters}, stride=${c.p.stride}, kernel=${c.p.kernel}, group=${c.p.group}`),
  },
  {
    type: "SplitAttentionBlock",
    stem: "split_attention",
    label: "Split-Attention Block",
    category: "conv",
    what: "A residual block with several 3×3 paths side by side. For every channel, the picture decides how much of each path to use.",
    why: "Paths can specialize, and the block picks the useful ones for this picture.",
    analogy: "Asking two experts and trusting each one on their own subject.",
    fields: [FILTERS, STRIDE, num("paths", "Paths", "How many 3×3 paths to choose from. The paper uses 2.", 1, 4)],
    defaults: { filters: 64, stride: 1, paths: 2 },
    infer: ([t], p) => need("Split-Attention Block", t, [3], MAPS) ?? uneven(quarter(n(p, "filters")), n(p, "paths"), "paths", "Each path reads an equal share of the narrow middle.") ?? resized(t, p),
    params: ([t], p) => {
      const [i, o, w, paths, small] = [t.shape[0], n(p, "filters"), quarter(n(p, "filters")), n(p, "paths"), splitSmall(p)];
      return convNorm(i, w, 1) + 9 * w * w + 2 * w * paths + denseParams(w, small) + 2 * small + denseParams(small, w * paths) + convNorm(w, o, 1) + shortcut(t, p);
    },
    summary: sized,
    ...made("SplitAttentionBlock", "split_attention_block", ["squeeze", "split_attention"], (c) => `${c.p.filters}, stride=${c.p.stride}, paths=${c.p.paths}, small=${splitSmall(c.p)}`),
  },
  {
    type: "OmniBlock",
    stem: "omni",
    label: "ODConv Block",
    category: "conv",
    what: "A residual block whose two 3×3 filters are adjusted for every picture: by place, by input channel, by filter and by filter set.",
    why: "The same filters can react to what is in the picture, so a small network does more with little extra work.",
    analogy: "A radio with four knobs that sets itself for every song.",
    fields: [FILTERS, STRIDE, num("banks", "Filter sets", "Full sets of filters to blend. 1 keeps the network small, 4 is the large version in the paper.", 1, 8)],
    defaults: { filters: 32, stride: 1, banks: 1 },
    infer: ([t], p) => need("ODConv Block", t, [3], MAPS) ?? resized(t, p),
    params: ([t], p) => {
      const [i, o, banks] = [t.shape[0], n(p, "filters"), n(p, "banks")];
      return omni(i, o, banks) + omni(o, o, banks) + 4 * o + shortcut(t, p);
    },
    summary: (p) => `${sized(p)}${p.banks === 1 ? "" : `, ${p.banks} sets`}`,
    ...made("OmniBlock", "omni_block", ["squeeze", "omni"], (c) => `${c.p.filters}, stride=${c.p.stride}, banks=${c.p.banks}`),
  },
  {
    type: "DeformableBlock",
    stem: "deformable",
    label: "InternImage Block",
    category: "conv",
    what: "Every pixel looks at 9 places and learns where to move them. A small dense network follows.",
    why: "A square filter often covers the wrong things. Points that move can follow the shape of an object, near or far.",
    analogy: "Placing your fingers where the object is instead of pressing a flat stamp on it.",
    fields: [num("groups", "Groups", "Each group of channels moves its points on its own. The number must divide the channels.", 1, 64), num("ratio", "Widen by", "How many times wider the dense part gets inside.", 1, 8)],
    defaults: { groups: 4, ratio: 4 },
    infer: ([t], p) => need("InternImage Block", t, [3], MAPS) ?? uneven(t.shape[0], n(p, "groups"), "groups", "Every group needs the same number of channels.") ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, groups, wide] = [t.shape[0], n(p, "groups"), t.shape[0] * n(p, "ratio")];
      return 10 * d + 2 * d + denseParams(d, 27 * groups) + 2 * denseParams(d, d) + 4 * d + denseParams(d, wide) + denseParams(wide, d) + 2 * d;
    },
    summary: (p) => `${p.groups} group${p.groups === 1 ? "" : "s"}`,
    ...made("DeformableBlock", "deformable_block", ["deformable"], (c) => `groups=${c.p.groups}, ratio=${c.p.ratio}`),
  },
];
