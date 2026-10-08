import { FLATTEN_FIX, denseParams, headsError, last, n, need, num, transformerLayerParams, type EmitContext, type LayerDef } from "./kit";
import { HEADS, emit } from "./llm";

/** Blocks of the forecast family. Their Python is in forecastCode.ts. */

const SERIES = "a sequence (steps×features)";
const code = (call: (c: EmitContext) => string, helper: string): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => emit(c, call(c), [helper]).torch,
  keras: (c) => emit(c, call(c), [helper]).keras,
});
/** Pieces cut from a series whose last value is repeated for one more stride. */
const pieceCount = (steps: number, size: number, stride: number) => Math.floor((steps - size) / stride) + 2;
const DIM = num("dim", "Size", "Numbers per piece or signal while attention works on them.", 1, 1024);
const LAYERS = num("layers", "Layers", "How many rounds of attention run in a row.", 1, 12);
const INNER = num("inner", "Inner size", "How wide the dense part gets in the middle.", 1, 4096);

export const FORECAST_DEFS: LayerDef[] = [
  {
    type: "PatchSeries",
    stem: "patchseries",
    label: "PatchTST Encoder",
    category: "sequence",
    peeks: () => true,
    what: "Cuts every signal into short overlapping pieces and lets the pieces look at each other. Each signal is handled on its own, by the same weights.",
    why: "One reading says very little. A short stretch shows a rise, a dip or a beat, and fewer pieces make attention much cheaper.",
    analogy: "Reading words instead of single letters.",
    fields: [
      num("size", "Piece length", "Steps in one piece. The paper uses 16.", 1, 256),
      num("stride", "Step between pieces", "Smaller than the piece length means that pieces overlap. The paper uses 8.", 1, 256),
      DIM,
      HEADS,
      LAYERS,
      INNER,
    ],
    defaults: { size: 8, stride: 4, dim: 64, heads: 4, layers: 3, inner: 128 },
    infer: ([t], p) => {
      const bad = need("PatchTST Encoder", t, [2], SERIES) ?? headsError("PatchTST Encoder", n(p, "dim"), n(p, "heads"));
      if (bad) return bad;
      const [steps, features] = t.shape;
      if (n(p, "size") > steps) return { error: `A piece of ${p.size} steps does not fit in a signal of ${steps} steps.`, fix: { kind: "set", key: "size", value: steps, label: `Use ${steps}` } };
      return { out: { shape: [pieceCount(steps, n(p, "size"), n(p, "stride")), features * n(p, "dim")] } };
    },
    params: ([t], p) => {
      const d = n(p, "dim");
      return denseParams(n(p, "size"), d) + pieceCount(t.shape[0], n(p, "size"), n(p, "stride")) * d + n(p, "layers") * transformerLayerParams(d, n(p, "inner"));
    },
    summary: (p) => `pieces of ${p.size}, ${p.layers} layers`,
    ...code((c) => `PatchSeries(${c.ins[0].shape[0]}, ${c.p.size}, ${c.p.stride}, ${c.p.dim}, ${c.p.heads}, ${c.p.layers}, ${c.p.inner})`, "patch_series"),
  },
  {
    type: "SignalAttention",
    stem: "itransformer",
    label: "iTransformer Encoder",
    category: "sequence",
    peeks: () => true,
    what: "Turns the table on its side: the whole history of one signal becomes one word, and the signals look at each other.",
    why: "Signals often move together, like heat and power use. Attention between signals finds that. Attention between moments mostly does not.",
    analogy: "Comparing whole life stories instead of comparing single days.",
    fields: [DIM, HEADS, LAYERS, INNER],
    defaults: { dim: 64, heads: 4, layers: 3, inner: 128 },
    infer: ([t], p) => need("iTransformer Encoder", t, [2], SERIES) ?? headsError("iTransformer Encoder", n(p, "dim"), n(p, "heads")) ?? { out: { shape: [t.shape[1], n(p, "dim")] } },
    params: ([t], p) => denseParams(t.shape[0], n(p, "dim")) + n(p, "layers") * transformerLayerParams(n(p, "dim"), n(p, "inner")) + 2 * n(p, "dim"),
    summary: (p) => `${p.dim} per signal, ${p.layers} layers`,
    ...code((c) => `SignalAttention(${c.ins[0].shape[0]}, ${c.p.dim}, ${c.p.heads}, ${c.p.layers}, ${c.p.inner})`, "signal_attention"),
  },
  {
    type: "SeriesMixer",
    stem: "tsmixer",
    label: "TSMixer Block",
    category: "sequence",
    peeks: () => true,
    what: "One dense layer mixes across time, then a small dense network mixes across features. Each has a shortcut.",
    why: "The two directions of a table of readings need different treatment, and dense layers are enough for both.",
    analogy: "Reading a timetable along the rows, then down the columns.",
    fields: [INNER],
    defaults: { inner: 64 },
    infer: ([t]) => need("TSMixer Block", t, [2], SERIES) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [steps, d] = t.shape;
      return 4 * steps * d + denseParams(steps, steps) + denseParams(d, n(p, "inner")) + denseParams(n(p, "inner"), d);
    },
    summary: (p) => `inner size ${p.inner}`,
    ...code((c) => `SeriesMixer(${c.ins[0].shape[0]}, ${last(c.ins[0].shape)}, ${c.p.inner})`, "series_mixer"),
  },
  {
    type: "ResidualForecast",
    stem: "nbeats",
    label: "N-BEATS Stack",
    category: "dense",
    what: "A row of small dense networks. Each explains a part of the signal, subtracts it, and hands on the rest. Their forecasts are added up.",
    why: "Every block only has to deal with what the ones before it could not explain.",
    analogy: "Paying a bill together: everyone covers a part and passes on what is left.",
    fields: [
      num("units", "Units", "Width of the four dense layers in each block. The paper uses 512.", 1, 2048),
      num("blocks", "Blocks", "How many blocks take a turn. The paper uses 30.", 1, 60),
      num("horizon", "Forecast size", "How many numbers come out.", 1, 2048),
    ],
    defaults: { units: 64, blocks: 8, horizon: 24 },
    infer: ([t], p) => need("N-BEATS Stack", t, [1], "one row of numbers", FLATTEN_FIX) ?? { out: { shape: [n(p, "horizon")] } },
    params: ([t], p) => {
      const [d, u, h] = [t.shape[0], n(p, "units"), n(p, "horizon")];
      return n(p, "blocks") * (denseParams(d, u) + 3 * denseParams(u, u) + denseParams(u, d + h));
    },
    summary: (p) => `${p.blocks} blocks of ${p.units}`,
    ...code((c) => `ResidualForecast(${c.ins[0].shape[0]}, ${c.p.units}, ${c.p.blocks}, ${c.p.horizon})`, "residual_forecast"),
  },
  {
    type: "SplitLinear",
    stem: "dlinear",
    label: "DLinear Layer",
    category: "sequence",
    peeks: () => true,
    what: "Splits a signal into a smooth trend and what is left over. Each part gets one dense layer across time, and the two results are added.",
    why: "A slow drift can drown out a small rhythm. Once they are apart, a plain weighted sum handles both.",
    analogy: "Looking at the tide and the waves separately.",
    fields: [
      num("horizon", "Steps out", "How many steps come out, for every feature.", 1, 2048),
      num("window", "Smoothing window", "The trend is the average over this many steps. The paper uses 25.", 3, 199),
    ],
    defaults: { horizon: 96, window: 25 },
    infer: ([t], p) => need("DLinear Layer", t, [2], SERIES) ?? { out: { shape: [n(p, "horizon"), t.shape[1]] } },
    params: ([t], p) => 2 * denseParams(t.shape[0], n(p, "horizon")),
    summary: (p) => `${p.horizon} steps, trend over ${p.window}`,
    ...code((c) => `SplitLinear(${c.ins[0].shape[0]}, ${c.p.horizon}, ${c.p.window})`, "split_linear"),
  },
];
