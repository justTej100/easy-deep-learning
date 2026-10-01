import type { LayerType, ParamValue, Params, Task, Tensor } from "./types";

/** Types and small helpers shared by every layer definition. */

export type Category =
  | "io"
  | "conv"
  | "pool"
  | "dense"
  | "sequence"
  | "llm"
  | "activation"
  | "regularize"
  | "combine";

export const CATEGORIES: Record<Category, string> = {
  io: "Start and end",
  conv: "Convolution",
  pool: "Pooling and shape",
  dense: "Dense",
  sequence: "Sequence",
  llm: "Language model parts",
  activation: "Activation",
  regularize: "Stabilize",
  combine: "Combine",
};

export type Field = { key: string; label: string; help: string } & (
  | { kind: "number"; min: number; max: number; step?: number }
  | { kind: "select"; options: Array<{ value: string; label: string }> }
  | { kind: "toggle" }
);

export type Fix =
  | { label: string; kind: "insert"; type: LayerType }
  | { label: string; kind: "set"; key: string; value: ParamValue }
  | { label: string; kind: "swap"; type: LayerType }
  | { label: string; kind: "remove" }
  | { label: string; kind: "input" }
  | { kind: "captions"; size: number; label: string };

export type Infer = { out: Tensor } | { error: string; fix?: Fix };

export type NetContext = { input: Tensor; classes: number; vocab: number; task: Task };

export type EmitContext = {
  /** attribute / layer name, e.g. conv1 */
  name: string;
  /** variables holding the inputs */
  xs: string[];
  /** variable that receives the output */
  out: string;
  ins: Tensor[];
  outShape: number[];
  p: Params;
  ctx: NetContext;
};

export type TorchCode = { init: string[]; forward: string[]; helpers?: string[] };
export type KerasCode = { lines: string[]; helpers?: string[] };

export type LayerDef = {
  type: LayerType;
  /** short, lowercase stem for generated names */
  stem: string;
  label: string;
  category: Category;
  /** drawn as a slim block: it does not change the shape */
  slim?: boolean;
  /** lets a step see later steps, which is cheating when the job is to guess the next one */
  peeks?: (p: Params) => boolean;
  peekFix?: Fix;
  /** What it has to remember to write the next letter: numbers per step so far, or a fixed total. */
  state?: (width: number, p: Params) => { perStep: number } | { fixed: number };
  /** starts a stream of its own, so nothing connects to it */
  source?: boolean;
  /** brings pictures and captions together; nothing else may */
  meets?: boolean;
  /** accepts two or more inputs */
  multi?: boolean;
  what: string;
  why: string;
  analogy: string;
  fields: Field[];
  defaults: Params;
  infer: (ins: Tensor[], p: Params, ctx: NetContext) => Infer;
  params: (ins: Tensor[], p: Params, ctx: NetContext) => number;
  summary: (p: Params) => string;
  torch: (c: EmitContext) => TorchCode;
  keras: (c: EmitContext) => KerasCode;
};

export const fmt = (shape: number[]) => shape.join("×");
export const product = (shape: number[]) => shape.reduce((a, b) => a * b, 1);
export const last = (shape: number[]) => shape[shape.length - 1];

export const n = (p: Params, key: string) => Number(p[key]);

export const num = (
  key: string,
  label: string,
  help: string,
  min: number,
  max: number,
  step?: number,
): Field => ({ kind: "number", key, label, help, min, max, step });

/** Odd sizes only, so the maps stay centered. */
export const oddKernel = (help: string): Field => ({
  kind: "select",
  key: "kernel",
  label: "Filter size",
  help,
  options: ["1", "3", "5", "7"].map((value) => ({ value, label: `${value}×${value}` })),
});

export const half = (v: number) => Math.max(1, Math.floor(v / 2));
/** Weights in a conv without bias followed by batch norm. */
export const convNorm = (i: number, o: number, k: number) => i * o * k * k + 2 * o;

export const FLATTEN_FIX: Fix = { kind: "insert", type: "Flatten", label: "Add a Flatten before it" };
export const EMBED_FIX: Fix = { kind: "insert", type: "Embedding", label: "Add an Embedding before it" };

export const tokensError = (label: string): Infer => ({
  error: `${label} got word ids. Turn them into vectors with an Embedding first.`,
  fix: EMBED_FIX,
});

/** Guard: the input must be real numbers with one of the given ranks. */
export function need(label: string, t: Tensor, ranks: number[], wants: string, fix?: Fix): Infer | null {
  if (t.tokens) return tokensError(label);
  if (ranks.includes(t.shape.length)) return null;
  return { error: `${label} needs ${wants}, but it is receiving ${fmt(t.shape)}.`, fix };
}

export const torchModule = (c: EmitContext, ctor: string): TorchCode => ({
  init: [`self.${c.name} = ${ctor}`],
  forward: [`${c.out} = self.${c.name}(${c.xs[0]})`],
});

export const kerasLayer = (c: EmitContext, ctor: string): KerasCode => ({
  lines: [`${c.out} = ${ctor}(${c.xs[0]})`],
});

export const py = (v: boolean) => (v ? "True" : "False");
export const denseParams = (i: number, o: number) => i * o + o;

export const transformerLayerParams = (d: number, ff: number) =>
  4 * (d * d + d) + denseParams(d, ff) + denseParams(ff, d) + 4 * d;

/** Largest usable head count for a loop block over a sequence of width d. */
export const loopHeads = (d: number) => (d % 4 === 0 ? 4 : d % 2 === 0 ? 2 : 1);

export function headsError(label: string, d: number, heads: number): Infer | null {
  if (d % heads === 0) return null;
  let best = heads;
  while (d % best !== 0) best--;
  return {
    error: `${label} splits ${d} features across its heads, and ${d} does not divide by ${heads}.`,
    fix: { kind: "set", key: "heads", value: best, label: `Use ${best} head${best === 1 ? "" : "s"}` },
  };
}

