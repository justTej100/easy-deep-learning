import { convNorm, denseParams, kerasLayer, n, need, num, torchModule, type EmitContext, type Infer, type LayerDef } from "./kit";
import type { Params, Tensor } from "./types";

/** Blocks of the mobiles family. Their Python is in mobilesCode.ts. */

const MAPS = "feature maps (channels×height×width)";
const FILTERS = num("filters", "Filters", "How many channels come out.", 1, 2048);
const STRIDE = num("stride", "Step", "How far the filter moves. 2 halves the image.", 1, 4);

const code = (torchName: string, kerasName: string, helpers: string[], args: (c: EmitContext) => string): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torchName}(${c.ins[0].shape[0]}, ${args(c)})`), helpers }),
  keras: (c) => ({ ...kerasLayer(c, `${kerasName}(${args(c)})`), helpers }),
});

const resized = (t: Tensor, p: Params): Infer => ({ out: { shape: [n(p, "filters"), ...t.shape.slice(1).map((s) => Math.ceil(s / n(p, "stride")))] } });
const matched = (t: Tensor, p: Params) => t.shape[0] === n(p, "filters") && n(p, "stride") === 1;
const step = (p: Params) => (p.stride === 1 ? "" : `, step ${p.stride}`);
/** A quarter of the channels, rounded to a multiple of 8. */
const quarterOf = (channels: number) => Math.max(8, Math.floor((channels / 4 + 4) / 8) * 8);

export const MOBILES_DEFS: LayerDef[] = [
  {
    type: "SeparableUnit",
    stem: "separable",
    label: "Separable Unit",
    category: "conv",
    what: "Filters each channel on its own, then mixes the channels. Batch norm and ReLU follow both steps.",
    why: "Does nearly the job of a normal convolution for about an eighth of the work. This is the block of MobileNetV1.",
    analogy: "Washing every vegetable on its own before mixing the salad.",
    fields: [FILTERS, STRIDE],
    defaults: { filters: 64, stride: 1 },
    infer: ([t], p) => need("Separable Unit", t, [3], MAPS) ?? resized(t, p),
    params: ([t], p) => 11 * t.shape[0] + convNorm(t.shape[0], n(p, "filters"), 1),
    summary: (p) => `${p.filters} filters${step(p)}`,
    ...code("SeparableUnit", "separable_unit", ["squeeze", "separable_unit"], (c) => `${c.p.filters}, stride=${c.p.stride}`),
  },
  {
    type: "MobileOneBlock",
    stem: "mobile_one",
    label: "MobileOne Block",
    category: "conv",
    what: "Filters each channel, then mixes them. While training, several copies of both filters work side by side and are added up.",
    why: "The copies help it learn. Afterwards they fold into one filter each, so a phone runs a single plain path.",
    analogy: "Several drafts of a letter, merged into the one you send.",
    fields: [FILTERS, num("copies", "Copies", "How many copies of each filter train side by side. The smallest version uses 4, the larger ones 1.", 1, 8), STRIDE],
    defaults: { filters: 64, copies: 4, stride: 1 },
    infer: ([t], p) => need("MobileOne Block", t, [3], MAPS) ?? resized(t, p),
    params: ([t], p) => {
      const [i, o, copies] = [t.shape[0], n(p, "filters"), n(p, "copies")];
      return copies * 11 * i + 3 * i + (n(p, "stride") === 1 ? 2 * i : 0) + copies * convNorm(i, o, 1) + (i === o ? 2 * o : 0);
    },
    summary: (p) => `${p.filters} filters, ${p.copies} ${p.copies === 1 ? "copy" : "copies"}${step(p)}`,
    ...code("MobileOneBlock", "mobile_one_block", ["squeeze", "mobile_one"], (c) => `${c.p.filters}, copies=${c.p.copies}, stride=${c.p.stride}`),
  },
  {
    type: "PartialConvBlock",
    stem: "partial_conv",
    label: "Partial Conv Block",
    category: "conv",
    what: "Runs a 3×3 filter on a part of the channels, leaves the rest alone, then mixes all of them.",
    why: "Touching fewer channels means less waiting for memory, so it is fast on real chips. This is the block of FasterNet.",
    analogy: "Asking one person in four and letting them tell the others.",
    fields: [num("share", "Filter one in", "4 filters a quarter of the channels, as in the paper. 1 filters all of them.", 1, 16), num("ratio", "Widen by", "How much wider it gets while mixing. The paper uses 2.", 1, 8)],
    defaults: { share: 4, ratio: 2 },
    infer: ([t], p) => {
      const bad = need("Partial Conv Block", t, [3], MAPS);
      if (bad) return bad;
      const channels = t.shape[0];
      if (channels < n(p, "share")) return { error: `It filters one in ${p.share} channels, but it is receiving only ${channels}.`, fix: { kind: "set", key: "share", value: channels, label: `Filter one in ${channels}` } };
      return { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const [d, wide, part] = [t.shape[0], t.shape[0] * n(p, "ratio"), Math.floor(t.shape[0] / n(p, "share"))];
      return 9 * part * part + convNorm(d, wide, 1) + wide * d;
    },
    summary: (p) => `one in ${p.share}, ${p.ratio}× wide`,
    ...code("PartialConvBlock", "partial_conv_block", ["squeeze", "partial_conv"], (c) => `share=${c.p.share}, ratio=${c.p.ratio}`),
  },
  {
    type: "RepViTBlock",
    stem: "repvit",
    label: "RepViT Block",
    category: "conv",
    what: "First looks around with one small filter per channel, then mixes the channels in a separate part with its own shortcut.",
    why: "It has the layout of a transformer block but no attention, so it runs fast on phones.",
    analogy: "Borrowing the floor plan of a mansion for a small house.",
    fields: [FILTERS, STRIDE, { kind: "toggle", key: "squeeze", label: "Squeeze and excite", help: "Turns whole channels up or down. The paper uses it in every other block." }],
    defaults: { filters: 64, stride: 1, squeeze: false },
    infer: ([t], p) => need("RepViT Block", t, [3], MAPS) ?? resized(t, p),
    params: ([t], p) => {
      const [i, o] = [t.shape[0], n(p, "filters")];
      const small = quarterOf(i);
      const look = matched(t, p) ? 15 * i : 11 * i + convNorm(i, o, 1);
      return look + (p.squeeze ? denseParams(i, small) + denseParams(small, i) : 0) + convNorm(o, 2 * o, 1) + convNorm(2 * o, o, 1);
    },
    summary: (p) => `${p.filters} filters${step(p)}`,
    ...code("RepViTBlock", "repvit_block", ["squeeze", "repvit"], (c) => `${c.p.filters}, stride=${c.p.stride}, squeeze=${c.p.squeeze ? quarterOf(c.ins[0].shape[0]) : 0}`),
  },
];
