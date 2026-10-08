import { denseParams, fmt, headsError, kerasLayer, last, n, need, num, torchModule, type EmitContext, type Fix, type LayerDef } from "./kit";

/** Blocks made for rows of numbers. Their Python is in tabularCode.ts. */

const ROW = "a plain list of numbers";
const FLAT: Fix = { kind: "insert", type: "Flatten", label: "Add a Flatten before it" };
const width = (c: EmitContext) => last(c.ins[0].shape);

const both = (torchName: string, kerasName: string, helper: string, args: (c: EmitContext) => string): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torchName}(${args(c)})`), helpers: [helper] }),
  keras: (c) => ({ ...kerasLayer(c, `${kerasName}(${args(c)})`), helpers: [helper] }),
});

export const TABULAR_DEFS: LayerDef[] = [
  {
    type: "FeatureCross",
    stem: "cross",
    label: "Feature Cross",
    category: "dense",
    what: "Multiplies the original numbers by a mix of what it has so far, then adds that to what it has. Every layer allows longer products.",
    why: "Some facts only matter together, such as age and price. A dense layer can only add its inputs up, so it has to learn products the long way.",
    analogy: "Checking pairs of clues against each other, not one at a time.",
    fields: [
      num("layers", "Cross layers", "How many times to multiply. Two layers reach products of up to three numbers.", 1, 8),
      num("rank", "Squeeze to", "Passes the mix through a narrow middle, which saves weights. 0 uses one full table.", 0, 1024),
    ],
    defaults: { layers: 2, rank: 0 },
    infer: ([t]) => need("Feature Cross", t, [1, 2], ROW, FLAT) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, r] = [last(t.shape), n(p, "rank")];
      return n(p, "layers") * (r ? d * r + denseParams(r, d) : denseParams(d, d));
    },
    summary: (p) => `${p.layers} layer${p.layers === 1 ? "" : "s"}${n(p, "rank") ? `, squeezed to ${p.rank}` : ""}`,
    state: () => ({ fixed: 0 }),
    ...both("FeatureCross", "feature_cross", "feature_cross", (c) => `${width(c)}, layers=${c.p.layers}, rank=${c.p.rank}`),
  },
  {
    type: "FeatureTokens",
    stem: "tokens",
    label: "Feature Tokens",
    category: "sequence",
    what: "Turns every number in the list into a vector of its own, and adds one learned vector at the end for the answer.",
    why: "Attention works on a list of vectors. With this in front, it can compare the columns of a table.",
    analogy: "Giving every column of a spreadsheet its own name tag.",
    fields: [num("size", "Vector size", "How many numbers describe each column.", 1, 2048)],
    defaults: { size: 64 },
    infer: ([t], p) => need("Feature Tokens", t, [1], ROW, FLAT) ?? { out: { shape: [t.shape[0] + 1, n(p, "size")] } },
    params: ([t], p) => (2 * t.shape[0] + 1) * n(p, "size"),
    summary: (p) => `${p.size} numbers each`,
    ...both("FeatureTokens", "FeatureTokens", "feature_tokens", (c) => `${width(c)}, ${c.p.size}`),
  },
  {
    type: "FeatureTransformer",
    stem: "columns",
    label: "Column Transformer",
    category: "sequence",
    what: "Transformer blocks in which every column looks at all the others, followed by a gated dense part.",
    why: "Which columns matter can differ from row to row. Attention decides that anew for every row.",
    analogy: "A meeting where each department hears all the others before it reports.",
    peeks: () => true,
    peekFix: { kind: "swap", type: "CausalAttention", label: "Use GPT-2 Attention instead" },
    fields: [
      num("layers", "Blocks", "How many blocks are stacked.", 1, 12),
      num("heads", "Heads", "Attention patterns learned side by side.", 1, 16),
      num("inner", "Inner size", "Width of the dense part. The official default is 4/3 of the vector size.", 1, 4096),
    ],
    defaults: { layers: 3, heads: 8, inner: 85 },
    infer: ([t], p) =>
      need("Column Transformer", t, [2], "a list of vectors", { kind: "insert", type: "FeatureTokens", label: "Add Feature Tokens before it" }) ??
      headsError("Column Transformer", last(t.shape), n(p, "heads")) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, f] = [last(t.shape), n(p, "inner")];
      return n(p, "layers") * (4 * denseParams(d, d) + denseParams(d, 2 * f) + denseParams(f, d) + 4 * d) - 2 * d;
    },
    summary: (p) => `${p.layers} block${p.layers === 1 ? "" : "s"}, ${p.heads} head${p.heads === 1 ? "" : "s"}`,
    ...both("FeatureTransformer", "feature_transformer", "feature_transformer", (c) => `${width(c)}, ${c.p.heads}, inner=${c.p.inner}, layers=${c.p.layers}`),
  },
  {
    type: "SharedEnsemble",
    stem: "ensemble",
    label: "Shared Ensemble",
    category: "dense",
    what: "Runs many copies of a dense network at once. They share the big weight tables, and each copy only has its own small scales.",
    why: "Asking many networks and averaging is more reliable than asking one. Sharing keeps the extra weights few.",
    analogy: "One recipe, cooked by many chefs who each season it their own way.",
    fields: [
      num("copies", "Copies", "How many networks run side by side. The official default is 32.", 1, 128),
      num("units", "Neurons", "How many numbers each layer outputs, per copy.", 1, 4096),
      num("layers", "Layers", "How many dense layers each copy has.", 1, 8),
    ],
    defaults: { copies: 16, units: 128, layers: 3 },
    infer: ([t], p) => need("Shared Ensemble", t, [1], ROW, FLAT) ?? { out: { shape: [n(p, "copies"), n(p, "units")] } },
    params: ([t], p) => {
      const [k, u] = [n(p, "copies"), n(p, "units")];
      const one = (i: number) => i * u + k * i + 2 * k * u;
      return one(t.shape[0]) + (n(p, "layers") - 1) * one(u);
    },
    summary: (p) => `${fmt([n(p, "copies"), n(p, "units")])}, ${p.layers} layer${p.layers === 1 ? "" : "s"}`,
    ...both("SharedEnsemble", "shared_ensemble", "shared_ensemble", (c) => `${width(c)}, ${c.p.units}, copies=${c.p.copies}, layers=${c.p.layers}`),
  },
  {
    type: "WaveFeatures",
    stem: "wave_features",
    label: "Wave Features",
    category: "dense",
    what: "Gives every number a few companions, read off from waves whose speed it learns for each column.",
    why: "A dense layer sees a number as more or less. Waves let it notice ranges, such as ages between 20 and 30.",
    analogy: "Reading the time from several clock hands instead of one.",
    fields: [
      num("waves", "Waves", "How many waves each column gets. The paper uses 16.", 1, 256),
      num("size", "Numbers per column", "How many numbers come out for each one that goes in, itself included. The paper uses 4.", 2, 64),
    ],
    defaults: { waves: 16, size: 4 },
    infer: ([t], p) => need("Wave Features", t, [1], ROW, FLAT) ?? { out: { shape: [t.shape[0] * n(p, "size")] } },
    params: ([t], p) => t.shape[0] * (2 * n(p, "waves") + denseParams(n(p, "waves"), n(p, "size") - 1)),
    summary: (p) => `${p.waves} waves, ${p.size} numbers each`,
    ...both("WaveFeatures", "WaveFeatures", "wave_features", (c) => `${width(c)}, ${c.p.waves}, ${c.p.size}`),
  },
  {
    type: "ScaledDense",
    stem: "scaled",
    label: "Scaled Dense",
    category: "dense",
    what: "A dense layer that shrinks its sums to fit the number of inputs, and learns for every neuron how much to bend.",
    why: "Small choices like these add up. With them, a plain dense network keeps up with much more complicated ones on tables.",
    analogy: "The same old engine, carefully tuned.",
    fields: [
      num("units", "Neurons", "How many numbers it outputs.", 1, 4096),
      {
        kind: "select",
        key: "bend",
        label: "Bend",
        help: "The curve it starts from. The paper uses SELU to pick a class and Mish to predict a number.",
        options: [
          { value: "selu", label: "SELU" },
          { value: "mish", label: "Mish" },
        ],
      },
      { kind: "toggle", key: "dial", label: "Dial per input", help: "Learns one volume dial for every input, so useless columns can fade. Meant for the first layer." },
    ],
    defaults: { units: 256, bend: "selu", dial: false },
    infer: ([t], p) => need("Scaled Dense", t, [1, 2], ROW, FLAT) ?? { out: { shape: [...t.shape.slice(0, -1), n(p, "units")] } },
    params: ([t], p) => denseParams(last(t.shape), n(p, "units")) + n(p, "units") + (p.dial ? last(t.shape) : 0),
    summary: (p) => `${p.units} neurons`,
    state: () => ({ fixed: 0 }),
    ...both("ScaledDense", "ScaledDense", "scaled_dense", (c) => `${width(c)}, ${c.p.units}, "${c.p.bend}", dial=${c.p.dial ? "True" : "False"}`),
  },
];
