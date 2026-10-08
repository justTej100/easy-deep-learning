import { denseParams, headsError, last, n, need, num, type EmitContext, type Infer, type LayerDef } from "./kit";
import type { Params } from "./types";
import { emit, HEADS, SKIP, turning } from "./llm";

/** Blocks for reading a whole text at once, in the line of BERT. Their Python is in encodersCode.ts. */

const wants = "a sequence (steps×features)";
const width = (c: EmitContext) => last(c.ins[0].shape);
const code = (call: (c: EmitContext) => string, helpers: string[]): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => emit(c, call(c), helpers).torch,
  keras: (c) => emit(c, call(c), helpers).keras,
});
const INNER = num("inner", "Inner size", "How wide the dense part gets in between.", 1, 8192);
const layersOf = (p: Params) => `${p.layers} layer${Number(p.layers) === 1 ? "" : "s"}`;
/** Two dense layers, there and back. */
const thereAndBack = (d: number, f: number) => denseParams(d, f) + denseParams(f, d);

function evenPieces(steps: number, pieces: number): Infer | null {
  if (steps % pieces === 0) return null;
  let best = Math.min(pieces, steps);
  while (steps % best) best--;
  return { error: `Nyström Attention cuts ${steps} steps into ${pieces} equal pieces, and that does not come out even.`, fix: { kind: "set", key: "landmarks", value: best, label: `Use ${best}` } };
}

export const ENCODERS_DEFS: LayerDef[] = [
  {
    type: "DisentangledEncoder",
    stem: "disentangled",
    label: "Disentangled Transformer",
    category: "llm",
    peeks: () => true,
    what: "Transformer layers that keep what a word is apart from how far away it stands, and compare both.",
    why: "A word can care about the word right before it, whatever its place in the sentence. Used in DeBERTa.",
    analogy: "Choosing whom to ask by what they know and by how close they sit, as two separate questions.",
    fields: [
      num("layers", "Layers", "How many transformer layers run in a row. They share one table of distances.", 1, 24),
      HEADS,
      INNER,
      num("reach", "Farthest distance", "Distances up to this many steps get their own entry. Steps further away share the last one.", 1, 512),
    ],
    defaults: { layers: 2, heads: 4, inner: 256, reach: 16 },
    infer: ([t], p) => need("Disentangled Transformer", t, [2], wants) ?? headsError("Disentangled Transformer", last(t.shape), n(p, "heads")) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = last(t.shape);
      return n(p, "layers") * (6 * d * d + 8 * d + thereAndBack(d, n(p, "inner"))) + 2 * n(p, "reach") * d;
    },
    summary: (p) => `${layersOf(p)}, ${p.heads} heads`,
    ...code((c) => `DisentangledEncoder(${width(c)}, ${c.p.layers}, ${c.p.heads}, ${c.p.inner}, ${c.p.reach})`, ["disentangled"]),
  },
  {
    type: "FunnelBlock",
    stem: "funnel",
    label: "Funnel Transformer",
    category: "llm",
    peeks: () => true,
    what: "Transformer layers that first make the text shorter by averaging neighbors.",
    why: "Later layers have fewer steps to compare, so the time saved can pay for more layers.",
    analogy: "Notes on a chapter, then notes on the notes.",
    fields: [
      num("layers", "Layers", "How many transformer layers run in a row. The first one makes the text shorter.", 1, 24),
      HEADS,
      INNER,
      num("shrink", "Shorten by", "How many neighbors become one step. 1 keeps the length.", 1, 8),
    ],
    defaults: { layers: 2, heads: 4, inner: 256, shrink: 2 },
    infer: ([t], p): Infer => {
      const bad = need("Funnel Transformer", t, [2], wants) ?? headsError("Funnel Transformer", last(t.shape), n(p, "heads"));
      if (bad) return bad;
      const steps = Math.floor(t.shape[0] / n(p, "shrink"));
      if (!steps) return { error: `Funnel Transformer joins ${p.shrink} steps into one, but only ${t.shape[0]} arrive.`, fix: { kind: "set", key: "shrink", value: 1, label: "Keep the length" } };
      return { out: { shape: [steps, last(t.shape)] } };
    },
    params: ([t], p) => {
      const d = last(t.shape);
      return n(p, "layers") * (5 * d * d + 9 * d + thereAndBack(d, n(p, "inner")));
    },
    summary: (p) => `${layersOf(p)}${Number(p.shrink) > 1 ? `, 1/${p.shrink} of the steps` : ""}`,
    ...code((c) => `FunnelBlock(${width(c)}, ${c.p.layers}, ${c.p.heads}, ${c.p.inner}, ${c.p.shrink})`, ["funnel"]),
  },
  {
    type: "NystromAttention",
    stem: "nystrom",
    label: "Nyström Attention",
    category: "llm",
    peeks: () => true,
    what: "Compares every step with a few landmarks, and works out the rest of the big table from that.",
    why: "The work grows in step with the length of the text, not with its square. Used in Nyströmformer.",
    analogy: "Judging how far apart two villages are from their distances to a few cities.",
    fields: [
      HEADS,
      num("landmarks", "Landmarks", "The text is cut into this many equal pieces, and the average of each is a landmark.", 1, 512),
      {
        kind: "select",
        key: "kernel",
        label: "Neighbor filter",
        help: "A small filter per head that adds what is close by.",
        options: ["1", "3", "5", "9", "17", "33", "65"].map((value) => ({ value, label: value === "1" ? "1 step" : `${value} steps` })),
      },
      SKIP,
    ],
    defaults: { heads: 4, landmarks: 8, kernel: "5", skip: true },
    infer: ([t], p) =>
      need("Nyström Attention", t, [2], wants) ??
      headsError("Nyström Attention", last(t.shape), n(p, "heads")) ??
      evenPieces(t.shape[0], n(p, "landmarks")) ?? { out: { shape: t.shape } },
    params: ([t], p) => 4 * last(t.shape) ** 2 + 6 * last(t.shape) + n(p, "heads") * n(p, "kernel"),
    summary: (p) => `${p.heads} heads, ${p.landmarks} landmarks`,
    ...code((c) => `NystromAttention(${width(c)}, ${c.p.heads}, ${c.p.landmarks}, ${c.p.kernel})`, ["nystrom"]),
  },
  {
    type: "ModernBertLayer",
    stem: "modern_bert",
    label: "ModernBERT Layer",
    category: "llm",
    peeks: () => true,
    what: "A transformer layer that reads both ways, with rotary positions, a gated dense part and no biases.",
    why: "Brings the parts that helped chat models to a model that reads. Most layers only look nearby, which saves time.",
    analogy: "An old house with new wiring.",
    fields: [HEADS, INNER, num("reach", "Steps to each side", "How far a step looks before and after itself. 0 means the whole text.", 0, 512)],
    defaults: { heads: 4, inner: 128, reach: 0 },
    infer: ([t], p) => turning("ModernBERT Layer", t, n(p, "heads"), n(p, "heads"), wants),
    params: ([t], p) => {
      const d = last(t.shape);
      return 4 * d * d + 2 * d + 3 * d * n(p, "inner");
    },
    summary: (p) => `${p.heads} heads, ${Number(p.reach) ? `${p.reach} steps each way` : "whole text"}`,
    ...code((c) => `ModernBertLayer(${width(c)}, ${c.p.heads}, ${c.p.inner}, ${c.p.reach})`, ["modern_bert"]),
  },
];
