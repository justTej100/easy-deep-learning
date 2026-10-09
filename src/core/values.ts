import { FLATTEN_FIX, denseParams, kerasLayer, last, n, need, num, torchModule, type EmitContext, type LayerDef } from "./kit";
import type { Params, Tensor } from "./types";

/** Blocks of the values family: networks that score every possible move. Their Python is in valuesCode.ts. */

const LIST = "a plain list of numbers";
const list = (label: string, t: Tensor) => need(label, t, [1], LIST, FLATTEN_FIX);
/** These use a dense layer of their own in PyTorch. */
const ON_SPHERE = ["UnitSphereStart", "SimbaV2Block"];
const code = (torchName: string, kerasName: string, helpers: string[], torchArgs: (c: EmitContext) => string, kerasArgs: (c: EmitContext) => string): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torchName}(${torchArgs(c)})`), helpers: ON_SPHERE.includes(torchName) ? ["unit_dense", ...helpers] : helpers }),
  keras: (c) => ({ ...kerasLayer(c, `${kerasName}(${kerasArgs(c)})`), helpers }),
});
/** Channels of a picture come first, features of a sequence last. */
const wide = (t: Tensor) => (t.shape.length === 3 ? t.shape[0] : last(t.shape));
const WIDEN = num("expand", "Widen by", "How many times wider it gets inside. The paper uses 4.", 1, 8);
const block = (d: number, p: Params) => d * n(p, "expand");

export const VALUES_DEFS: LayerDef[] = [
  {
    type: "DuelingHead",
    stem: "dueling",
    label: "Dueling Head",
    category: "dense",
    what: "Scores every answer in two parts: how good things are overall, and how much better or worse each answer is than average.",
    why: "In a game it often hardly matters what you do next. The overall part can then learn from every move, not only from the one that was tried.",
    analogy: "Rating the restaurant first, then saying which dish is better than the rest.",
    fields: [num("units", "Neurons per part", "The width of the hidden layer in each of the two parts. The paper uses 512.", 1, 4096)],
    defaults: { units: 128 },
    infer: ([t], _p, ctx) => {
      const bad = list("Dueling Head", t);
      if (bad) return bad;
      if (ctx.task === "write" || ctx.task === "detect") return { error: "Dueling Head gives one score per answer, so it only fits data with one answer to pick.", fix: { kind: "remove", label: "Remove this layer" } };
      return { out: { shape: [ctx.classes], scores: true } };
    },
    params: ([t], p, ctx) => 2 * denseParams(t.shape[0], n(p, "units")) + denseParams(n(p, "units"), 1) + denseParams(n(p, "units"), ctx.classes),
    summary: (p) => `2 parts of ${p.units}`,
    ...code("DuelingHead", "dueling_head", ["dueling"], (c) => `${c.ins[0].shape[0]}, ${c.p.units}, ${c.outShape[0]}`, (c) => `${c.p.units}, ${c.outShape[0]}`),
  },
  {
    type: "ImpalaStage",
    stem: "impala",
    label: "IMPALA Stage",
    category: "conv",
    what: "Filters the picture, halves it, then improves it with small residual blocks. There is no norm anywhere.",
    why: "Agents that learn from the screen used three plain layers for years. A few stages of this kind are deeper and still quick.",
    analogy: "Taking a smaller photo, then touching it up twice.",
    fields: [num("filters", "Filters", "How many channels come out. The original uses 16, 32 and 32.", 1, 1024), num("blocks", "Residual blocks", "How many blocks follow after halving. The paper uses 2.", 0, 8)],
    defaults: { filters: 32, blocks: 2 },
    infer: ([t], p) => need("IMPALA Stage", t, [3], "feature maps (channels×height×width)") ?? { out: { shape: [n(p, "filters"), ...t.shape.slice(1).map((s) => Math.ceil(s / 2))] } },
    params: ([t], p) => {
      const o = n(p, "filters");
      return 9 * t.shape[0] * o + o + n(p, "blocks") * 2 * (9 * o * o + o);
    },
    summary: (p) => `${p.filters} filters, ${p.blocks} blocks`,
    ...code("ImpalaStage", "impala_stage", ["impala"], (c) => `${c.ins[0].shape[0]}, ${c.p.filters}, ${c.p.blocks}`, (c) => `${c.p.filters}, ${c.p.blocks}`),
  },
  {
    type: "SoftSlotExperts",
    stem: "slot_experts",
    label: "Soft Expert Slots",
    category: "dense",
    // every blend is made from all steps, later ones included
    peeks: () => true,
    peekFix: { kind: "remove", label: "Remove this layer" },
    what: "Blends all spots into a few slots, sends each slot to its own small expert, and spreads the answers back over the spots.",
    why: "Picking experts is a hard yes or no, which is difficult to train. Here every expert gets a share of everything.",
    analogy: "Every specialist gets a summary of the case written for them, instead of a few patients.",
    fields: [
      num("experts", "Experts", "How many small dense networks there are. The paper uses 1 to 8.", 1, 16),
      num("slots", "Slots per expert", "How many blends each expert receives.", 1, 64),
      num("inner", "Inner size", "How wide each expert is in the middle.", 1, 4096),
    ],
    defaults: { experts: 4, slots: 4, inner: 128 },
    infer: ([t]) => need("Soft Expert Slots", t, [2, 3], "feature maps or a sequence") ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, e, inner] = [wide(t), n(p, "experts"), n(p, "inner")];
      return d * e * n(p, "slots") + e * (denseParams(d, inner) + denseParams(inner, d));
    },
    summary: (p) => `${p.experts} experts, ${p.slots} slots each`,
    ...code("SoftSlotExperts", "soft_slot_experts", ["slot_experts"], (c) => `${wide(c.ins[0])}, ${c.p.experts}, ${c.p.slots}, ${c.p.inner}`, (c) => `${c.p.experts}, ${c.p.slots}, ${c.p.inner}`),
  },
  {
    type: "RunningNorm",
    stem: "running_norm",
    label: "Running Norm",
    category: "regularize",
    what: "Keeps the average and spread of every input over all data seen so far, and uses them to bring each input to the same scale.",
    why: "A robot reads angles, speeds and forces in very different units. Without this, the largest one drowns out the rest. It has no weights to learn.",
    analogy: "Knowing that 38 degrees is a lot for a body and little for an oven.",
    fields: [],
    defaults: {},
    infer: ([t]) => list("Running Norm", t) ?? { out: { shape: t.shape } },
    params: () => 0,
    summary: () => "",
    ...code("RunningNorm", "RunningNorm", ["running_norm"], (c) => `${c.ins[0].shape[0]}`, () => ""),
  },
  {
    type: "SimbaBlock",
    stem: "simba",
    label: "SimBa Block",
    category: "dense",
    what: "Normalizes a copy of the input, runs it through a wider dense layer and back, and adds the result to the input.",
    why: "The input always has a straight way through, so the network starts out simple and only gets more complicated where it helps.",
    analogy: "Making small notes on a draft instead of rewriting it.",
    fields: [WIDEN],
    defaults: { expand: 4 },
    infer: ([t]) => list("SimBa Block", t) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, inner] = [t.shape[0], block(t.shape[0], p)];
      return 2 * d + denseParams(d, inner) + denseParams(inner, d);
    },
    summary: (p) => `${p.expand}× wider inside`,
    ...code("SimbaBlock", "simba_block", ["simba"], (c) => `${c.ins[0].shape[0]}, ${c.p.expand}`, (c) => `${c.p.expand}`),
  },
  {
    type: "UnitSphereStart",
    stem: "sphere_start",
    label: "Onto the Sphere",
    category: "dense",
    what: "Turns a list of numbers into a vector of length 1. A constant is added first, so it can still tell large inputs from small ones.",
    why: "When every vector has the same length, no number can grow out of hand during long training.",
    analogy: "Marking places on a globe. Only the direction counts.",
    fields: [num("units", "Neurons", "How many numbers come out.", 2, 4096), num("shift", "Constant", "The extra number put next to the inputs. The paper uses 3.", 1, 10)],
    defaults: { units: 128, shift: 3 },
    infer: ([t], p) => list("Onto the Sphere", t) ?? { out: { shape: [n(p, "units")] } },
    params: ([t], p) => (t.shape[0] + 1) * n(p, "units") + n(p, "units"),
    summary: (p) => `${p.units} neurons, length 1`,
    ...code("UnitSphereStart", "UnitSphereStart", ["sphere_start"], (c) => `${c.ins[0].shape[0]}, ${c.p.units}, ${c.p.shift}`, (c) => `${c.p.units}, ${c.p.shift}`),
  },
  {
    type: "SimbaV2Block",
    stem: "simba_two",
    label: "SimBaV2 Block",
    category: "dense",
    what: "A dense network suggests a new direction, and the vector turns part of the way toward it. Its length stays 1.",
    why: "While an agent learns, its goal keeps moving, and weights tend to grow until learning stalls. Here weights and vectors cannot grow.",
    analogy: "Steering a ship a few degrees at a time.",
    fields: [WIDEN, num("depth", "Blocks in the network", "Sets how far each block turns at first: with 2 blocks, a third of the way.", 1, 32)],
    defaults: { expand: 4, depth: 2 },
    infer: ([t]) => list("SimBaV2 Block", t) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, inner] = [t.shape[0], block(t.shape[0], p)];
      return 2 * d * inner + inner + d;
    },
    summary: (p) => `${p.expand}× wider, turns 1/${n(p, "depth") + 1}`,
    ...code("SimbaV2Block", "SimbaV2Block", ["simba_two"], (c) => `${c.ins[0].shape[0]}, ${c.p.expand}, ${c.p.depth}`, (c) => `${c.p.expand}, ${c.p.depth}`),
  },
];
