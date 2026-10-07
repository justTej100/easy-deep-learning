import { denseParams, fmt, kerasLayer, n, need, num, torchModule, type EmitContext, type Fix, type Infer, type LayerDef } from "./kit";
import type { Params, Tensor } from "./types";

/** Picture networks that mix places without attention: dense layers, shifts, Fourier transforms and repeated multiplying. Their Python is in frequencyCode.ts. */

const MAPS = "feature maps (channels×height×width)";
const RATIO = num("ratio", "Widen by", "How much wider the dense part gets inside. The paper uses 4.", 1, 8);
const PATCHES: Fix = { kind: "insert", type: "PatchEmbed", label: "Add Patches before it" };

const code = (torchName: string, kerasName: string, helper: string, sizes: (t: Tensor) => number[], args: (p: Params) => string): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c: EmitContext) => ({ ...torchModule(c, `${torchName}(${[...sizes(c.ins[0]), args(c.p)].join(", ")})`), helpers: [helper] }),
  keras: (c: EmitContext) => ({ ...kerasLayer(c, `${kerasName}(${args(c.p)})`), helpers: [helper] }),
});

const width = (t: Tensor) => [t.shape[0]];
/** Two dense layers: wider, then back. */
const mlp = (d: number, p: Params) => denseParams(d, d * n(p, "ratio")) + denseParams(d * n(p, "ratio"), d);
/** The channels of each round: every round has twice as many as the one before. */
const rounds = (d: number, order: number) => Array.from({ length: order }, (_, i) => Math.floor(d / 2 ** (order - 1 - i)));

export const FREQUENCY_DEFS: LayerDef[] = [
  {
    type: "ResMLPBlock",
    stem: "resmlp",
    label: "ResMLP Block",
    category: "sequence",
    what: "A single dense layer mixes the steps. A small dense network then mixes the features of each step.",
    why: "It is simpler than a Mixer Block: one layer across the steps, not two, and a scale and a shift where others normalize.",
    analogy: "A fixed seating plan that says who listens to whom.",
    fields: [RATIO],
    defaults: { ratio: 4 },
    peeks: () => true,
    peekFix: { kind: "swap", type: "CausalAttention", label: "Use GPT-2 Attention instead" },
    infer: ([t]) => need("ResMLP Block", t, [2], "a sequence (steps×features)", PATCHES) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [s, d] = t.shape;
      return 6 * d + denseParams(s, s) + mlp(d, p);
    },
    summary: (p) => `${p.ratio}× wide`,
    ...code("ResMLPBlock", "resmlp_block", "resmlp", (t) => t.shape, (p) => `ratio=${p.ratio}`),
  },
  {
    type: "GlobalFilterBlock",
    stem: "global_filter",
    label: "Global Filter Block",
    category: "conv",
    what: "Turns the picture into waves, makes each wave stronger, weaker or shifted, and turns it back. A dense part follows.",
    why: "Changing the waves is the same as sliding a filter as large as the whole picture, but much faster.",
    analogy: "The sliders of an equalizer, for pictures instead of music.",
    fields: [RATIO],
    defaults: { ratio: 4 },
    infer: ([t]) => need("Global Filter Block", t, [3], MAPS) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, high, wide] = t.shape;
      return 4 * d + 2 * d * high * (Math.floor(wide / 2) + 1) + mlp(d, p);
    },
    summary: (p) => `${p.ratio}× wide`,
    ...code("GlobalFilterBlock", "global_filter_block", "global_filter", (t) => t.shape, (p) => `ratio=${p.ratio}`),
  },
  {
    type: "SpatialShiftBlock",
    stem: "spatial_shift",
    label: "Spatial Shift Block",
    category: "conv",
    what: "Moves a quarter of the channels one place to the right, one to the left, one down and one up. Dense layers then mix what met.",
    why: "Moving numbers takes no weights. After it, a plain dense layer sees the four neighbors as well.",
    analogy: "Passing notes to the people sitting around you.",
    fields: [RATIO],
    defaults: { ratio: 4 },
    infer: ([t]): Infer => {
      const bad = need("Spatial Shift Block", t, [3], MAPS);
      if (bad) return bad;
      return t.shape[0] < 4 ? { error: `It moves channels in four directions, so it needs at least 4 of them, but it is receiving ${t.shape[0]}.` } : { out: { shape: t.shape } };
    },
    params: ([t], p) => 4 * t.shape[0] + 2 * denseParams(t.shape[0], t.shape[0]) + mlp(t.shape[0], p),
    summary: (p) => `${p.ratio}× wide`,
    ...code("SpatialShiftBlock", "spatial_shift_block", "spatial_shift", width, (p) => `ratio=${p.ratio}`),
  },
  {
    type: "RecursiveGateBlock",
    stem: "recursive_gate",
    label: "HorNet Block",
    category: "conv",
    what: "Multiplies the picture by a filtered copy of itself, several rounds in a row. A dense part follows.",
    why: "Attention multiplies twice. Here you choose how many times, and it only takes ordinary filters.",
    analogy: "Checking a story with one neighbor, then checking the result with the next.",
    fields: [
      num("order", "Rounds", "How often it multiplies. The paper uses 2 in the first stage and 5 in the last.", 1, 5),
      { kind: "select", key: "kernel", label: "Filter size", help: "How far each filter looks. The paper uses 7×7.", options: ["3", "5", "7", "9", "11"].map((value) => ({ value, label: `${value}×${value}` })) },
    ],
    defaults: { order: 3, kernel: "7" },
    infer: ([t], p): Infer => {
      const bad = need("HorNet Block", t, [3], MAPS);
      if (bad) return bad;
      const d = t.shape[0];
      if (d % 2 ** (n(p, "order") - 1) === 0) return { out: { shape: t.shape } };
      let fits = n(p, "order");
      while (d % 2 ** (fits - 1)) fits--;
      return {
        error: `Each round has half the channels of the next one, and ${fmt(t.shape)} cannot be halved ${n(p, "order") - 1} times.`,
        fix: { kind: "set", key: "order", value: fits, label: `Use ${fits} round${fits === 1 ? "" : "s"}` },
      };
    },
    params: ([t], p) => {
      const d = t.shape[0];
      const dims = rounds(d, n(p, "order"));
      const filtered = dims.reduce((a, b) => a + b, 0);
      const between = dims.slice(1).reduce((sum, to, i) => sum + denseParams(dims[i], to), 0);
      return 6 * d + denseParams(d, dims[0] + filtered) + filtered * (n(p, "kernel") ** 2 + 1) + between + denseParams(d, d) + denseParams(d, 4 * d) + denseParams(4 * d, d);
    },
    summary: (p) => `${p.order} round${p.order === 1 ? "" : "s"}, ${p.kernel}×${p.kernel}`,
    ...code("RecursiveGateBlock", "recursive_gate_block", "recursive_gate", width, (p) => `order=${p.order}, kernel=${p.kernel}`),
  },
];
