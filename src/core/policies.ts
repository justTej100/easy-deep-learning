import { FLATTEN_FIX, denseParams, kerasLayer, last, n, need, num, torchModule, type EmitContext, type LayerDef } from "./kit";
import { HEADS } from "./llm";

/** Blocks of networks that choose moves and plan ahead. Their Python is in policiesCode.ts. */

const SEQUENCE = "a sequence (steps×features)";
const width = (c: EmitContext) => last(c.ins[0].shape);
const both = (torch: string, keras: string, helpers: string[], args: (c: EmitContext) => string): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torch}(${args(c)})`), helpers }),
  keras: (c) => ({ ...kerasLayer(c, `${keras}(${args(c)})`), helpers }),
});
/** A dense layer followed by layer norm. */
const leveled = (i: number, o: number) => denseParams(i, o) + 2 * o;
const share = (label: string, size: number, group: number) => {
  if (size % group === 0) return null;
  let best = group;
  while (size % best) best--;
  return { error: `${label} cuts ${size} numbers into groups of ${group}, and that does not come out even.`, fix: { kind: "set" as const, key: "group", value: best, label: `Use groups of ${best}` } };
};
const GROUP = num("group", "Group size", "How many numbers share one whole. The paper uses 8.", 1, 64);

export const POLICIES_DEFS: LayerDef[] = [
  {
    type: "GatedTransformerXL",
    stem: "gtrxl",
    label: "Gated Transformer-XL",
    category: "llm",
    what: "A transformer layer that looks back at earlier steps. Two small gates decide how much of the new result replaces the old.",
    why: "Plain transformers are hard to train by trial and error. These gates start almost closed, so the network first learns to react and only then to remember.",
    analogy: "A new colleague who first watches, then slowly takes over more of the work.",
    fields: [
      HEADS,
      num("size", "Size per head", "How many numbers each head compares. The paper uses 64.", 1, 256),
      num("inner", "Inner size", "How wide the dense part gets in the middle.", 1, 8192),
      { kind: "toggle", key: "gate", label: "Gates", help: "Without them, the new result is simply added to the old one." },
    ],
    defaults: { heads: 4, size: 32, inner: 256, gate: true },
    infer: ([t]) => need("Gated Transformer-XL", t, [2], SEQUENCE) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, f, a] = [last(t.shape), n(p, "inner"), n(p, "heads") * n(p, "size")];
      return 4 * d + 5 * d * a + 2 * a + denseParams(d, f) + denseParams(f, d) + (p.gate ? 2 * (6 * d * d + d) : 0);
    },
    summary: (p) => `${p.heads} heads${p.gate ? ", gated" : ""}`,
    state: (_d, p) => ({ perStep: 2 * n(p, "heads") * n(p, "size") }),
    ...both("GatedTransformerXL", "gated_transformer_xl", ["gtrxl"], (c) => `${width(c)}, heads=${c.p.heads}, size=${c.p.size}, inner=${c.p.inner}${c.p.gate ? "" : ", gate=False"}`),
  },
  {
    type: "TrajectoryTransformer",
    stem: "trajectory",
    label: "Decision Transformer",
    category: "sequence",
    what: "Splits every step into a goal, a situation and a move, and reads them in that order like three words. It gives back what it knows at each situation.",
    why: "Choosing a move becomes guessing the next word. Ask for a high score, and it continues with moves that led to high scores before.",
    analogy: "Telling a taxi driver where you want to end up, and letting them pick the turns.",
    fields: [
      num("width", "Width", "How many numbers describe each goal, situation and move.", 1, 1024),
      num("actions", "Move size", "How many of the incoming numbers describe the move. The first number is the goal, the last ones are the move, the rest is the situation.", 1, 256),
      num("layers", "Layers", "How many transformer layers read the sequence.", 1, 24),
      HEADS,
    ],
    defaults: { width: 64, actions: 2, layers: 2, heads: 4 },
    infer: ([t], p) => {
      const bad = need("Decision Transformer", t, [2], SEQUENCE);
      if (bad) return bad;
      const [f, a, d, h] = [last(t.shape), n(p, "actions"), n(p, "width"), n(p, "heads")];
      if (f < 3) return { error: `Decision Transformer needs at least 3 numbers per step, for a goal, a situation and a move, but it is receiving ${f}.`, fix: { kind: "insert", type: "Linear", label: "Add a Dense before it" } };
      if (a > f - 2) return { error: `A move of ${a} numbers leaves no room for the situation, since each step has only ${f}.`, fix: { kind: "set", key: "actions", value: f - 2, label: `Use ${f - 2}` } };
      if (d % h) return { error: `Decision Transformer splits ${d} numbers across ${h} heads, and that does not come out even.`, fix: { kind: "set", key: "width", value: Math.ceil(d / h) * h, label: `Use ${Math.ceil(d / h) * h}` } };
      return { out: { shape: [t.shape[0], d] } };
    },
    params: ([t], p) => {
      const d = n(p, "width");
      return (last(t.shape) + 3) * d + t.shape[0] * d + 4 * d + n(p, "layers") * (4 * denseParams(d, d) + denseParams(d, 4 * d) + denseParams(4 * d, d) + 4 * d);
    },
    summary: (p) => `${p.layers} layers, ${p.width} wide`,
    state: (_d, p) => ({ perStep: 6 * n(p, "width") * n(p, "layers") }),
    ...both("TrajectoryTransformer", "trajectory_transformer", ["causal", "trajectory"], (c) => `${c.ins[0].shape.join(", ")}, width=${c.p.width}, actions=${c.p.actions}, layers=${c.p.layers}, heads=${c.p.heads}`),
  },
  {
    type: "LatentDense",
    stem: "latent",
    label: "Latent Dense",
    category: "dense",
    what: "A dense layer, a layer norm, and then either a smooth bend (Mish) or groups of numbers that each add up to one (SimNorm).",
    why: "With SimNorm the numbers can never grow out of hand, even when a network feeds its own guesses back in many times.",
    analogy: "Sharing out a fixed number of points among a few options, many times over.",
    fields: [
      num("units", "Neurons", "How many numbers it outputs.", 1, 4096),
      { kind: "select", key: "ending", label: "Ending", help: "What happens after the norm.", options: [{ value: "mish", label: "Mish" }, { value: "simnorm", label: "SimNorm" }] },
      GROUP,
    ],
    defaults: { units: 256, ending: "mish", group: 8 },
    infer: ([t], p) => need("Latent Dense", t, [1, 2], "a list of numbers", FLATTEN_FIX) ?? (p.ending === "simnorm" ? share("Latent Dense", n(p, "units"), n(p, "group")) : null) ?? { out: { shape: [...t.shape.slice(0, -1), n(p, "units")] } },
    params: ([t], p) => leveled(last(t.shape), n(p, "units")),
    summary: (p) => `${p.units} neurons, ${p.ending === "simnorm" ? "SimNorm" : "Mish"}`,
    state: () => ({ fixed: 0 }),
    ...both("LatentDense", "latent_dense", ["latent_dense"], (c) => `${width(c)}, ${c.p.units}${c.p.ending === "simnorm" ? `, group=${c.p.group}` : ""}`),
  },
  {
    type: "ImaginedSteps",
    stem: "imagine",
    label: "Imagined Steps",
    category: "dense",
    what: "Picks a move, predicts what the world looks like after it, and repeats this from its own prediction.",
    why: "A network that can predict what a move leads to can try out plans in its head before it acts.",
    analogy: "Playing a few chess moves ahead without touching the pieces.",
    fields: [
      num("steps", "Steps ahead", "How often it moves and predicts. All steps share the same weights. TD-MPC2 plans 3 ahead.", 1, 16),
      num("inner", "Inner size", "How wide the dense layers are. The paper uses 512.", 1, 4096),
      num("actions", "Move size", "How many numbers describe one move.", 1, 256),
      GROUP,
    ],
    defaults: { steps: 3, inner: 256, actions: 6, group: 8 },
    infer: ([t], p) => need("Imagined Steps", t, [1, 2], "a list of numbers", FLATTEN_FIX) ?? share("Imagined Steps", last(t.shape), n(p, "group")) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, f, a] = [last(t.shape), n(p, "inner"), n(p, "actions")];
      return leveled(d, f) + leveled(f, f) + denseParams(f, a) + leveled(d + a, f) + leveled(f, f) + leveled(f, d);
    },
    summary: (p) => `${p.steps} step${Number(p.steps) === 1 ? "" : "s"} ahead`,
    state: () => ({ fixed: 0 }),
    ...both("ImaginedSteps", "imagined_steps", ["latent_dense", "imagined"], (c) => `${width(c)}, steps=${c.p.steps}, inner=${c.p.inner}, actions=${c.p.actions}, group=${c.p.group}`),
  },
];
