import { convNorm, half, kerasLayer, n, need, num, py, torchModule, type EmitContext, type LayerDef } from "./kit";

/** Blocks of the detect family. Their Python is in detectCode.ts. */

const MAPS = "feature maps (channels×height×width)";
const FILTERS = num("filters", "Filters", "How many channels come out.", 2, 1024);
/** One filter per channel, then batch norm. */
const each = (channels: number, k: number) => channels * k * k + 2 * channels;

const code = (torchName: string, kerasName: string, helpers: string[], args: (c: EmitContext) => string): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torchName}(${c.ins[0].shape[0]}, ${args(c)})`), helpers }),
  keras: (c) => ({ ...kerasLayer(c, `${kerasName}(${args(c)})`), helpers }),
});

const crossStage = (i: number, o: number, depth: number, k: number) => {
  const w = half(o);
  // YOLOv9 trains a 1×1 filter next to the first 3×3 one; YOLOX has only a 1×1 there.
  const first = k === 3 ? convNorm(w, w, 3) + convNorm(w, w, 1) : convNorm(w, w, 1);
  return 2 * convNorm(i, w, 1) + depth * (first + convNorm(w, w, 3)) + convNorm(2 * w, o, 1);
};

export const DETECT_DEFS: LayerDef[] = [
  {
    type: "CrossStageBlock",
    stem: "cross_stage",
    label: "Cross Stage Block",
    category: "conv",
    what: "Sends the maps down two paths. One goes through small skip-connected convolutions, the other goes straight to the end.",
    why: "Only half the channels do the heavy work, so it costs about half as much. This is the block of YOLOv5 and YOLOX (called C3 or CSPLayer).",
    analogy: "One lane stops at every shop, the other is the bypass.",
    fields: [FILTERS, num("depth", "Inner blocks", "How many pairs of convolutions are inside.", 1, 9), { kind: "toggle", key: "add", label: "Inner skip connections", help: "Adds the input of each inner pair to its result. YOLOX does this in the first half of the network only." }],
    defaults: { filters: 32, depth: 1, add: true },
    infer: ([t], p) => need("Cross Stage Block", t, [3], MAPS) ?? { out: { shape: [n(p, "filters"), ...t.shape.slice(1)] } },
    params: ([t], p) => crossStage(t.shape[0], n(p, "filters"), n(p, "depth"), 1),
    summary: (p) => `${p.filters} filters, ${p.depth} deep`,
    ...code("CrossStageBlock", "cross_stage_block", ["conv_block", "cross_stage"], (c) => `${c.p.filters}, depth=${c.p.depth}, add=${py(Boolean(c.p.add))}`),
  },
  {
    type: "DecoupledHead",
    stem: "decoupled",
    label: "Decoupled Head",
    category: "conv",
    what: "Splits into two branches: one studies what each object is, the other where it is. Both are handed on side by side.",
    why: "Naming a thing and measuring it need different clues. With a branch each, they do not get in each other's way.",
    analogy: "One person reads the label while another holds the tape measure.",
    fields: [num("filters", "Filters per branch", "How many channels each branch has. Twice as many come out.", 1, 512), num("depth", "Convolutions per branch", "How many 3×3 convolutions each branch has. YOLOX uses 2.", 1, 6)],
    defaults: { filters: 48, depth: 2 },
    infer: ([t], p) => need("Decoupled Head", t, [3], MAPS) ?? { out: { shape: [2 * n(p, "filters"), ...t.shape.slice(1)] } },
    params: ([t], p) => convNorm(t.shape[0], n(p, "filters"), 1) + 2 * n(p, "depth") * convNorm(n(p, "filters"), n(p, "filters"), 3),
    summary: (p) => `2 × ${p.filters} filters, ${p.depth} deep`,
    ...code("DecoupledHead", "decoupled_head", ["conv_block", "decoupled"], (c) => `${c.p.filters}, depth=${c.p.depth}`),
  },
  {
    type: "ELANBlock",
    stem: "elan",
    label: "ELAN Block",
    category: "conv",
    what: "Runs a chain of 3×3 convolutions and stacks results from several points along it, together with two untouched copies.",
    why: "Learning signals reach every convolution by a short way, so the block can be deep and still train well. This is the block of YOLOv7.",
    analogy: "Keeping the drafts of a text, not only the final version.",
    fields: [
      FILTERS,
      num("inner", "Inner filters", "How many channels the two 1×1 convolutions at the start make.", 2, 512),
      num("rounds", "Rounds", "Each round is two 3×3 convolutions. YOLOv7 uses 2.", 1, 4),
      { kind: "select", key: "style", label: "Style", help: "Both are used in YOLOv7: one for shrinking the picture, one for joining sizes afterwards.", options: [{ value: "backbone", label: "Backbone (keep every round)" }, { value: "neck", label: "Neck (thinner, keep every convolution)" }] },
    ],
    defaults: { filters: 64, inner: 16, rounds: 2, style: "backbone" },
    infer: ([t], p) => need("ELAN Block", t, [3], MAPS) ?? { out: { shape: [n(p, "filters"), ...t.shape.slice(1)] } },
    params: ([t], p) => {
      const [w, steps, neck] = [n(p, "inner"), 2 * n(p, "rounds"), p.style === "neck"];
      const thin = neck ? half(w) : w;
      return 2 * convNorm(t.shape[0], w, 1) + convNorm(w, thin, 3) + (steps - 1) * convNorm(thin, thin, 3) + convNorm(2 * w + (neck ? steps : steps / 2) * thin, n(p, "filters"), 1);
    },
    summary: (p) => `${p.filters} filters, ${2 * n(p, "rounds")} deep`,
    ...code("ELANBlock", "elan_block", ["conv_block", "elan"], (c) => `${c.p.filters}, inner=${c.p.inner}, rounds=${c.p.rounds}, neck=${py(c.p.style === "neck")}`),
  },
  {
    type: "TwoWayDown",
    stem: "two_way",
    label: "Two-way Downsample",
    category: "conv",
    what: "Halves the maps in two ways at once: a max pool keeps the strongest values, and a convolution learns its own way. Both results are stacked.",
    why: "Shrinking loses detail. What one way drops, the other may keep.",
    analogy: "Two people summarize the same page, and you keep both notes.",
    fields: [
      FILTERS,
      { kind: "select", key: "style", label: "Style", help: "YOLOv7 gives all channels to both ways. YOLOv9 gives half to each, which needs fewer weights.", options: [{ value: "full", label: "All channels both ways (YOLOv7)" }, { value: "split", label: "Half the channels each way (YOLOv9)" }] },
    ],
    defaults: { filters: 64, style: "split" },
    infer: ([t], p) => {
      const bad = need("Two-way Downsample", t, [3], MAPS);
      if (bad) return bad;
      const [c, h, w] = t.shape;
      if (Math.min(h, w) < 2) return { error: `The maps are ${h}×${w}, too small to halve.`, fix: { kind: "remove", label: "Remove this layer" } };
      if (p.style === "full" && (h % 2 || w % 2)) return { error: `This style needs an even height and width, but the maps are ${h}×${w}.`, fix: { kind: "set", key: "style", value: "split", label: "Use the YOLOv9 style" } };
      if (p.style === "split" && c < 2) return { error: "This style splits the channels in half, but there is only one.", fix: { kind: "set", key: "style", value: "full", label: "Use the YOLOv7 style" } };
      return { out: { shape: [n(p, "filters"), Math.floor(h / 2), Math.floor(w / 2)] } };
    },
    params: ([t], p) => {
      const [i, o] = [t.shape[0], n(p, "filters")];
      const [a, b] = [half(o), o - half(o)];
      return p.style === "full" ? convNorm(i, a, 1) + convNorm(a, a, 3) + convNorm(i, b, 1) : convNorm(half(i), a, 3) + convNorm(i - half(i), b, 1);
    },
    summary: (p) => `${p.filters} filters`,
    torch: (c) => ({ ...torchModule(c, `${c.p.style === "full" ? "PoolAndConv" : "SplitDown"}(${c.ins[0].shape[0]}, ${c.p.filters})`), helpers: ["conv_block", c.p.style === "full" ? "pool_and_conv" : "split_down"] }),
    keras: (c) => ({ ...kerasLayer(c, `${c.p.style === "full" ? "pool_and_conv" : "split_down"}(${c.p.filters})`), helpers: ["conv_block", c.p.style === "full" ? "pool_and_conv" : "split_down"] }),
  },
  {
    type: "GELANBlock",
    stem: "gelan",
    label: "GELAN Block",
    category: "conv",
    what: "Splits the channels, sends one half through two small two-path blocks in a row, and stacks every result on the way.",
    why: "It joins two good ideas, the shortcuts of CSP and the kept results of ELAN, and gets more out of each weight. This is the block of YOLOv9.",
    analogy: "A relay race where every runner's time is written down, not just the last one.",
    fields: [FILTERS, num("inner", "Inner filters", "How many channels are split in half at the start.", 4, 1024, 2), num("depth", "Inner blocks", "How many skip-connected pairs are inside each small block.", 1, 6)],
    defaults: { filters: 64, inner: 32, depth: 1 },
    infer: ([t], p) => need("GELAN Block", t, [3], MAPS) ?? { out: { shape: [n(p, "filters"), ...t.shape.slice(1)] } },
    params: ([t], p) => {
      const w = half(n(p, "inner"));
      return convNorm(t.shape[0], 2 * w, 1) + 2 * (crossStage(w, w, n(p, "depth"), 3) + convNorm(w, w, 3)) + convNorm(4 * w, n(p, "filters"), 1);
    },
    summary: (p) => `${p.filters} filters, ${p.inner} inside`,
    ...code("GELANBlock", "gelan_block", ["conv_block", "gelan"], (c) => `${c.p.filters}, inner=${c.p.inner}, depth=${c.p.depth}`),
  },
  {
    type: "InvertedCSP",
    stem: "inverted_csp",
    label: "Compact Inverted Block",
    category: "conv",
    what: "A CSP Block whose inner part filters each channel on its own and mixes the channels with 1×1 convolutions.",
    why: "Deep in a detector the maps are small and have many channels, where full 3×3 filters are wasteful. This is the C2fCIB block of YOLOv10.",
    analogy: "Everyone prepares alone, then a short meeting brings it together.",
    fields: [FILTERS, num("depth", "Inner blocks", "How many inverted blocks are inside.", 1, 6), { kind: "toggle", key: "wide", label: "Large 7×7 filter", help: "Uses a 7×7 filter with a 3×3 one next to it in the middle, to see further. YOLOv10 does this in its small versions." }],
    defaults: { filters: 64, depth: 1, wide: true },
    infer: ([t], p) => need("Compact Inverted Block", t, [3], MAPS) ?? { out: { shape: [n(p, "filters"), ...t.shape.slice(1)] } },
    params: ([t], p) => {
      const [w, depth] = [half(n(p, "filters")), n(p, "depth")];
      const inner = 2 * each(w, 3) + convNorm(w, 2 * w, 1) + each(2 * w, 3) + (p.wide ? each(2 * w, 7) : 0) + convNorm(2 * w, w, 1);
      return convNorm(t.shape[0], 2 * w, 1) + depth * inner + convNorm((2 + depth) * w, n(p, "filters"), 1);
    },
    summary: (p) => `${p.filters} filters, ${p.depth} deep`,
    ...code("InvertedCSP", "inverted_csp", ["conv_block", "filter_each", "inverted_csp"], (c) => `${c.p.filters}, depth=${c.p.depth}, wide=${py(Boolean(c.p.wide))}`),
  },
  {
    type: "SeparateDown",
    stem: "separate_down",
    label: "Separate Downsample",
    category: "conv",
    what: "First changes the number of channels with a 1×1 convolution, then shrinks each channel with a filter of its own.",
    why: "Doing both jobs in one 3×3 convolution takes many more weights. YOLOv10 calls this SCDown.",
    analogy: "Sort the laundry first, then fold it, instead of doing both with every shirt.",
    fields: [FILTERS, num("stride", "Step", "How far the filter moves. 2 halves the image.", 1, 4)],
    defaults: { filters: 64, stride: 2 },
    infer: ([t], p) => need("Separate Downsample", t, [3], MAPS) ?? { out: { shape: [n(p, "filters"), ...t.shape.slice(1).map((s) => Math.ceil(s / n(p, "stride")))] } },
    params: ([t], p) => convNorm(t.shape[0], n(p, "filters"), 1) + each(n(p, "filters"), 3),
    summary: (p) => `${p.filters} filters, step ${p.stride}`,
    ...code("SeparateDown", "separate_down", ["conv_block", "filter_each", "separate_down"], (c) => `${c.p.filters}, stride=${c.p.stride}`),
  },
];
