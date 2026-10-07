import { convNorm, denseParams, headsError, kerasLayer, n, need, num, torchModule, type EmitContext, type Field, type LayerDef } from "./kit";

/** Blocks that mix filters and attention. Their Python is in hybridsCode.ts. */

const MAPS = "feature maps (channels×height×width)";
const HEADS = num("heads", "Heads", "Attention patterns learned side by side.", 1, 16);
const RATIO = num("ratio", "Widen by", "How much wider the dense part gets inside. The paper uses 4.", 1, 8);
const sizes = (key: string, label: string, help: string, values: string[]): Field => ({ kind: "select", key, label, help, options: values.map((value) => ({ value, label: `${value}×${value}` })) });
const code = (torchName: string, kerasName: string, helpers: string[], torchArgs: (c: EmitContext) => string, kerasArgs: (c: EmitContext) => string): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torchName}(${torchArgs(c)})`), helpers }),
  keras: (c) => ({ ...kerasLayer(c, `${kerasName}(${kerasArgs(c)})`), helpers }),
});

const quarter = (filters: number) => Math.max(1, Math.floor(filters / 4));

export const HYBRIDS_DEFS: LayerDef[] = [
  {
    type: "BoTBlock",
    stem: "bot",
    label: "Bottleneck Transformer",
    category: "conv",
    what: "A ResNet bottleneck whose 3×3 filter is replaced by attention: every spot looks at every other.",
    why: "Filters are good at small details, attention at linking far corners. Late in a network the maps are small, so attention is affordable there.",
    analogy: "Reading a map street by street first, then stepping back to see the whole city.",
    fields: [
      num("filters", "Filters", "How many channels come out. A quarter of them is used for looking around.", 4, 2048),
      num("stride", "Step", "2 halves the height and width after looking.", 1, 2),
      HEADS,
    ],
    defaults: { filters: 128, stride: 1, heads: 4 },
    infer: ([t], p) =>
      need("Bottleneck Transformer", t, [3], MAPS) ??
      headsError("Bottleneck Transformer", quarter(n(p, "filters")), n(p, "heads")) ?? { out: { shape: [n(p, "filters"), ...t.shape.slice(1).map((s) => Math.ceil(s / n(p, "stride")))] } },
    params: ([t], p) => {
      const [i, o] = [t.shape[0], n(p, "filters")];
      const small = quarter(o);
      const places = (2 * t.shape[1] - 1 + 2 * t.shape[2] - 1) * (small / n(p, "heads"));
      const shortcut = i === o && p.stride === 1 ? 0 : convNorm(i, o, 1);
      return convNorm(i, small, 1) + 3 * small * small + places + 2 * small + convNorm(small, o, 1) + shortcut;
    },
    summary: (p) => `${p.filters} filters, ${p.heads} heads${p.stride === 1 ? "" : `, step ${p.stride}`}`,
    ...code(
      "BoTBlock",
      "bot_block",
      ["squeeze", "bot_block"],
      (c) => `${c.ins[0].shape.join(", ")}, ${c.p.filters}, stride=${c.p.stride}, heads=${c.p.heads}`,
      (c) => `${c.p.filters}, stride=${c.p.stride}, heads=${c.p.heads}`,
    ),
  },
  {
    type: "ConvTokenizer",
    stem: "tokens",
    label: "Convolutional Tokenizer",
    category: "sequence",
    what: "Runs small overlapping filters over a picture and lines up the spots as a sequence.",
    why: "Cutting a picture into separate tiles splits edges and shapes apart. Overlapping filters keep neighbors together, so a transformer needs far less data.",
    analogy: "Taking photos that overlap for a panorama, instead of cutting one photo into squares.",
    fields: [
      num("dim", "Vector size", "How many numbers describe each spot.", 1, 1024),
      num("layers", "Filter layers", "Each one is followed by a pool that halves the height and width.", 1, 4),
      sizes("kernel", "Filter size", "Width of the square. The 7×7 filter also takes steps of 2, for larger pictures.", ["3", "7"]),
      num("inner", "Channels in between", "Used by every filter layer except the last. The paper uses 64.", 1, 512),
    ],
    defaults: { dim: 128, layers: 2, kernel: "3", inner: 64 },
    infer: ([t], p) => {
      const bad = need("Convolutional Tokenizer", t, [3], "an image or feature maps (channels×height×width)");
      if (bad) return bad;
      const shrink = 2 * (p.kernel === "7" ? 2 : 1);
      let [h, w] = t.shape.slice(1);
      for (let i = 0; i < n(p, "layers"); i++) [h, w] = [Math.ceil(h / shrink), Math.ceil(w / shrink)];
      return { out: { shape: [h * w, n(p, "dim")] } };
    },
    params: ([t], p) => {
      const widths = [t.shape[0], ...Array<number>(n(p, "layers") - 1).fill(n(p, "inner")), n(p, "dim")];
      return widths.slice(1).reduce((sum, o, i) => sum + widths[i] * o * n(p, "kernel") ** 2, 0);
    },
    summary: (p) => `${p.layers}× ${p.kernel}×${p.kernel}, ${p.dim} wide`,
    ...code(
      "ConvTokenizer",
      "conv_tokenizer",
      ["conv_tokenizer"],
      (c) => `${c.ins[0].shape[0]}, ${c.p.dim}, layers=${c.p.layers}, kernel=${c.p.kernel}, inner=${c.p.inner}`,
      (c) => `${c.p.dim}, depth=${c.p.layers}, kernel=${c.p.kernel}, inner=${c.p.inner}`,
    ),
  },
  {
    type: "SequencePool",
    stem: "sequence_pool",
    label: "Sequence Pooling",
    category: "pool",
    what: "Gives every step one score, turns the scores into shares, and adds the steps up by share.",
    why: "A plain average counts empty background as much as the object. This learns what matters, with one weight per feature and a bias.",
    analogy: "A jury where the best informed members get more votes.",
    fields: [],
    defaults: {},
    infer: ([t]) => need("Sequence Pooling", t, [2], "a sequence (steps×features)") ?? { out: { shape: [t.shape[1]] } },
    params: ([t]) => t.shape[1] + 1,
    summary: () => "",
    ...code("SequencePool", "sequence_pool", ["sequence_pool"], (c) => `${c.ins[0].shape[1]}`, () => ""),
  },
  {
    type: "MultiScaleLinearBlock",
    stem: "efficient_vit",
    label: "EfficientViT Block",
    category: "conv",
    what: "Every spot reads from a short summary of the whole picture, at two sizes. A dense part with a small filter follows.",
    why: "Plain attention compares all pairs of spots, which is slow for large pictures. With ReLU instead of softmax, the cost only grows in step with the number of spots.",
    analogy: "Reading the minutes of a meeting instead of asking every person who was there.",
    fields: [HEADS, sizes("near", "Second size", "Questions, keys and values are also gathered over a square of this width.", ["3", "5", "7"]), RATIO],
    defaults: { heads: 4, near: "5", ratio: 4 },
    infer: ([t], p) => need("EfficientViT Block", t, [3], MAPS) ?? headsError("EfficientViT Block", t.shape[0], n(p, "heads")) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = t.shape[0];
      const wide = d * n(p, "ratio");
      const look = 3 * d * d + 3 * d * n(p, "near") ** 2 + (9 * d * d) / (3 * n(p, "heads")) + convNorm(2 * d, d, 1);
      return look + denseParams(d, wide) + 10 * wide + convNorm(wide, d, 1);
    },
    summary: (p) => `${p.heads} heads, ${p.near}×${p.near}`,
    ...code(
      "MultiScaleLinearBlock",
      "multi_scale_linear_block",
      ["squeeze", "multi_scale_linear"],
      (c) => `${c.ins[0].shape[0]}, heads=${c.p.heads}, near=${c.p.near}, ratio=${c.p.ratio}`,
      (c) => `heads=${c.p.heads}, near=${c.p.near}, ratio=${c.p.ratio}`,
    ),
  },
  {
    type: "UniFormerBlock",
    stem: "uniformer",
    label: "UniFormer Block",
    category: "conv",
    what: "A transformer block for pictures that looks around either with a small filter or with attention.",
    why: "Early on, neighbors say nearly all there is to know, so a filter is enough. Later, far spots matter and attention takes over.",
    analogy: "Asking your neighbors about the street, and the whole town about the election.",
    fields: [
      { kind: "select", key: "look", label: "Looks at", help: "The paper uses the surroundings in the first two stages and every spot in the last two.", options: [{ value: "near", label: "Its surroundings" }, { value: "far", label: "Every spot" }] },
      { ...HEADS, help: "Attention patterns learned side by side. Only used when it looks at every spot." },
      RATIO,
    ],
    defaults: { look: "far", heads: 4, ratio: 4 },
    infer: ([t], p) => need("UniFormer Block", t, [3], MAPS) ?? (p.look === "far" ? headsError("UniFormer Block", t.shape[0], n(p, "heads")) : null) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = t.shape[0];
      const wide = d * n(p, "ratio");
      return 10 * d + 4 * d + (p.look === "far" ? 4 : 2) * denseParams(d, d) + (p.look === "far" ? 0 : 26 * d) + denseParams(d, wide) + denseParams(wide, d);
    },
    summary: (p) => (p.look === "far" ? `every spot, ${p.heads} heads` : "surroundings"),
    torch: (c) => ({ ...torchModule(c, c.p.look === "far" ? `UniFormerFar(${c.ins[0].shape[0]}, heads=${c.p.heads}, ratio=${c.p.ratio})` : `UniFormerNear(${c.ins[0].shape[0]}, ratio=${c.p.ratio})`), helpers: [c.p.look === "far" ? "uniformer_far" : "uniformer_near"] }),
    keras: (c) => ({ ...kerasLayer(c, c.p.look === "far" ? `uniformer_far(heads=${c.p.heads}, ratio=${c.p.ratio})` : `uniformer_near(ratio=${c.p.ratio})`), helpers: [c.p.look === "far" ? "uniformer_far" : "uniformer_near"] }),
  },
];
