import { fmt, last, n, need, num, type EmitContext, type Fix, type LayerDef } from "./kit";
import { HEADS, emit, shareError, turning } from "./llm";

/** Blocks of the foundation family. Their Python is in foundationCode.ts. */

const SEQUENCE = "a sequence (steps×features)";
const width = (c: EmitContext) => last(c.ins[0].shape);
const steps = (c: EmitContext) => c.ins[0].shape[0];
const llm = (call: (c: EmitContext) => string, ...helpers: string[]): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => emit(c, call(c), helpers).torch,
  keras: (c) => emit(c, call(c), helpers).keras,
});
const INNER = num("inner", "Inner size", "How wide the dense part gets in the middle.", 1, 8192);

/** The largest count up to `wanted` that splits `size` evenly. */
const fit = (size: number, wanted: number) => {
  let best = Math.max(1, Math.min(size, wanted));
  while (size % best) best--;
  return best;
};
const suggest = (key: string, value: number): Fix => ({ kind: "set", key, value, label: `Use ${value}` });

export const FOUNDATION_DEFS: LayerDef[] = [
  {
    type: "SeriesPatches",
    stem: "patches",
    label: "Series Patches",
    category: "sequence",
    peeks: () => true,
    what: "Evens out a series, cuts it into short pieces and turns every piece into a vector.",
    why: "One reading says little, but a piece shows a slope or a bump. Fewer steps also make attention much cheaper.",
    analogy: "Reading words instead of single letters.",
    fields: [
      num("size", "Piece length", "How many readings go into one vector.", 1, 512),
      num("dim", "Vector size", "How many numbers describe each piece.", 1, 2048),
      num("inner", "Inner size", "How wide the bend in the middle is. 0 uses one plain dense layer.", 0, 8192),
      {
        kind: "select",
        key: "scale",
        label: "Even out with",
        help: "Sales in millions and temperatures should look alike to the network. This picks which readings set the scale.",
        options: [
          { value: "past", label: "The past so far" },
          { value: "whole", label: "The whole series" },
          { value: "arcsinh", label: "The whole series, spikes squeezed" },
        ],
      },
      { kind: "select", key: "act", label: "Bend", help: "What sits between the two dense layers.", options: [{ value: "silu", label: "SiLU" }, { value: "relu", label: "ReLU" }] },
    ],
    defaults: { size: 4, dim: 64, inner: 128, scale: "past", act: "silu" },
    infer: ([t], p) => {
      const bad = need("Series Patches", t, [2], SEQUENCE);
      if (bad) return bad;
      const [long, series] = t.shape;
      if (long % n(p, "size")) return { error: `${long} readings do not split evenly into pieces of ${p.size}.`, fix: suggest("size", fit(long, n(p, "size"))) };
      return { out: { shape: [(long / n(p, "size")) * series, n(p, "dim")] } };
    },
    params: (_ins, p) => {
      const [s, d, h] = [n(p, "size"), n(p, "dim"), n(p, "inner")];
      return s * d + d + (h ? s * h + h + h * d + d : 0);
    },
    summary: (p) => `pieces of ${p.size}, ${p.dim} numbers`,
    ...llm((c) => `SeriesPatches(${c.p.size}, ${c.p.dim}, ${c.p.inner}, "${c.p.scale}"${c.p.act === "relu" ? ', act="relu"' : ""})`, "seriespatches"),
  },
  {
    type: "TimesBlock",
    stem: "times",
    label: "TimesFM Block",
    category: "sequence",
    what: "Attention that only looks back, then a dense part, each with a norm before and after.",
    why: "A forecast may only use the past. Learned scales on the questions decide which numbers count most when pieces are compared.",
    analogy: "A language model whose words are pieces of a chart.",
    fields: [HEADS, INNER],
    defaults: { heads: 4, inner: 128 },
    infer: ([t], p) => turning("TimesFM Block", t, n(p, "heads"), n(p, "heads"), SEQUENCE),
    params: ([t], p) => {
      const d = last(t.shape);
      return 4 * d * d + (3 * d) / n(p, "heads") + 2 * d * n(p, "inner") + 4 * d;
    },
    summary: (p) => `${p.heads} heads, ${p.inner} inside`,
    state: (d) => ({ perStep: 2 * d }),
    ...llm((c) => `TimesBlock(${width(c)}, ${c.p.heads}, ${c.p.inner})`, "spin", "timesblock"),
  },
  {
    type: "GroupSeriesBlock",
    stem: "group",
    label: "Group Attention Block",
    category: "sequence",
    peeks: () => true,
    what: "Each piece looks along its own series, then at the same moment in the related series. A dense part follows.",
    why: "Ice cream sales follow the temperature. Looking across series lets one explain the other, and it works for any number of them.",
    analogy: "Reading along a line of a score, then down through all the instruments.",
    fields: [HEADS, num("series", "Series", "How many series are in the sequence, one after the other.", 1, 512), INNER],
    defaults: { heads: 4, series: 1, inner: 256 },
    infer: ([t], p) => {
      const out = turning("Group Attention Block", t, n(p, "heads"), n(p, "heads"), SEQUENCE);
      if ("error" in out) return out;
      if (t.shape[0] % n(p, "series")) return { error: `${t.shape[0]} steps cannot be shared evenly by ${p.series} series.`, fix: suggest("series", fit(t.shape[0], n(p, "series"))) };
      return out;
    },
    params: ([t], p) => {
      const d = last(t.shape);
      return 8 * d * d + 2 * d * n(p, "inner") + 3 * d;
    },
    summary: (p) => `${p.series} series, ${p.heads} heads`,
    ...llm((c) => `GroupSeriesBlock(${width(c)}, ${c.p.heads}, ${c.p.series}, ${c.p.inner})`, "spin", "groupseries"),
  },
  {
    type: "AdaptivePatchMixer",
    stem: "mixer",
    label: "Adaptive Patch Mixer",
    category: "sequence",
    peeks: () => true,
    what: "Cuts every piece finer, mixes over time and then over features with small dense parts, and glues the pieces back.",
    why: "Short pieces show quick changes, long ones show trends. No attention is needed, so it runs fast even without a graphics card.",
    analogy: "Looking at a chart through a magnifying glass, then from across the room.",
    fields: [num("pieces", "Cut finer by", "Each step is cut into this many shorter ones inside the block. 1 leaves them as they are.", 1, 64), num("layers", "Layers", "How many times it mixes over time and features.", 1, 24)],
    defaults: { pieces: 2, layers: 2 },
    infer: ([t], p) => need("Adaptive Patch Mixer", t, [2], SEQUENCE) ?? shareError(`Adaptive Patch Mixer (input ${fmt(t.shape)})`, last(t.shape), n(p, "pieces"), "pieces", "pieces") ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [s, w] = [t.shape[0] * n(p, "pieces"), last(t.shape) / n(p, "pieces")];
      return n(p, "layers") * (5 * s * s + 4 * s + 5 * w * w + 8 * w);
    },
    summary: (p) => `${p.pieces}× finer, ${p.layers} layer${p.layers === 1 ? "" : "s"}`,
    ...llm((c) => `AdaptivePatchMixer(${steps(c)}, ${width(c)}, ${c.p.pieces}, ${c.p.layers})`, "adaptivemixer"),
  },
];
