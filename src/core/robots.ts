import { denseParams, kerasLayer, last, n, need, num, oddKernel, torchModule, type Fix, type LayerDef } from "./kit";
import { HEADS, shareError } from "./llm";
import type { Tensor } from "./types";

/** Blocks of networks that move robots. Their Python is in robotsCode.ts. */

const MAPS = "feature maps (channels×height×width)";
const STEPS = "a sequence (steps×features)";
const PATCHES: Fix = { kind: "insert", type: "PatchEmbed", label: "Add Patches before it" };

/** Places of the inputs, the sequence first, whichever was connected first. */
const byRank = (ins: Tensor[]) => (ins[0].shape.length === 2 ? [0, 1] : [1, 0]);

export const ROBOTS_DEFS: LayerDef[] = [
  {
    type: "TokenLearner",
    stem: "token_learner",
    label: "Token Learner",
    category: "pool",
    what: "Boils a whole picture down to a few vectors. Each one learns which places to look at, and averages them.",
    why: "A transformer gets slow when it has to read many tiles. With 8 vectors per picture it is quick enough to run on a robot.",
    analogy: "Taking eight notes instead of copying the page.",
    fields: [
      num("tokens", "Vectors kept", "How many vectors stand for the picture. RT-1 uses 8.", 1, 256),
      num("inner", "Inner size", "Size of the small network that picks the places. RT-1 uses 64.", 1, 2048),
    ],
    defaults: { tokens: 8, inner: 64 },
    infer: ([t], p) => need("Token Learner", t, [3], MAPS) ?? { out: { shape: [n(p, "tokens"), t.shape[0]] } },
    params: ([t], p) => 2 * t.shape[0] + denseParams(t.shape[0], n(p, "inner")) + denseParams(n(p, "inner"), n(p, "tokens")),
    summary: (p) => `${p.tokens} vectors`,
    torch: (c) => ({ ...torchModule(c, `TokenLearner(${c.ins[0].shape[0]}, tokens=${c.p.tokens}, inner=${c.p.inner})`), helpers: ["token_learner"] }),
    keras: (c) => ({ ...kerasLayer(c, `token_learner(tokens=${c.p.tokens}, inner=${c.p.inner})`), helpers: ["token_learner"] }),
  },
  {
    type: "FilmConv1d",
    stem: "film",
    label: "Steered Conv 1D",
    category: "sequence",
    multi: true,
    peeks: () => true,
    what: "Filters along a sequence, steered by a second input. That input is a plain list of numbers, which scales and shifts every channel.",
    why: "It lets what a robot sees shape the movement it plans. The steering is called FiLM, and Diffusion Policy is built from this block.",
    analogy: "A sound engineer who sets the sliders to suit the room.",
    fields: [num("filters", "Filters", "How many patterns to look for. Has to divide by 8, because the norm works on 8 groups.", 8, 1024, 8), oddKernel("How many steps each filter sees at once.")],
    defaults: { filters: 32, kernel: "5" },
    infer: (ins, p) => {
      const words = ins.find((t) => t.tokens);
      if (words) return need("Steered Conv 1D", words, [2], STEPS)!;
      if (ins.length !== 2 || ins.map((t) => t.shape.length).sort().join() !== "1,2") {
        return { error: "Steered Conv 1D takes exactly two inputs: a sequence (steps×features), and a plain list of numbers that steers it." };
      }
      const f = n(p, "filters");
      const near = Math.max(8, Math.round(f / 8) * 8);
      if (f % 8) return { error: `Its norm works on 8 groups of filters, and ${f} does not divide by 8.`, fix: { kind: "set", key: "filters", value: near, label: `Use ${near} filters` } };
      return { out: { shape: [ins[byRank(ins)[0]].shape[0], f] } };
    },
    params: (ins, p) => {
      const [steps, guide] = byRank(ins).map((i) => last(ins[i].shape));
      const [f, k] = [n(p, "filters"), n(p, "kernel")];
      return denseParams(steps * k, f) + denseParams(f * k, f) + 4 * f + denseParams(guide, 2 * f) + (steps === f ? 0 : denseParams(steps, f));
    },
    summary: (p) => `${p.filters} filters, ${p.kernel} wide`,
    torch: (c) => {
      const [steps, guide] = byRank(c.ins);
      return {
        init: [`self.${c.name} = FilmConv1d(${last(c.ins[steps].shape)}, ${c.p.filters}, guide=${last(c.ins[guide].shape)}, kernel=${c.p.kernel})`],
        forward: [`${c.out} = self.${c.name}(${c.xs[steps]}, ${c.xs[guide]})`],
        helpers: ["film_conv1d"],
      };
    },
    keras: (c) => {
      const [steps, guide] = byRank(c.ins);
      return { lines: [`${c.out} = film_conv1d(${c.p.filters}, kernel=${c.p.kernel})(${c.xs[steps]}, ${c.xs[guide]})`], helpers: ["film_conv1d"] };
    },
  },
  {
    type: "UpConv1d",
    stem: "longer",
    label: "Up Conv 1D",
    category: "sequence",
    peeks: () => true,
    what: "Makes a sequence twice as long, with learned filters that fill in the new steps.",
    why: "The opposite of a Conv 1D that moves two steps at a time. A U-Net for sequences needs it to get back to full length.",
    analogy: "Drawing the frames between two frames of a cartoon.",
    fields: [num("filters", "Filters", "How many channels come out.", 1, 1024)],
    defaults: { filters: 32 },
    infer: ([t], p) => {
      const bad = need("Up Conv 1D", t, [2], STEPS);
      if (bad) return bad;
      if (t.shape[0] > 2048) return { error: `${2 * t.shape[0]} steps are too many to train on.`, fix: { kind: "remove", label: "Remove this layer" } };
      return { out: { shape: [2 * t.shape[0], n(p, "filters")] } };
    },
    params: ([t], p) => denseParams(4 * t.shape[1], n(p, "filters")),
    summary: (p) => `${p.filters} filters, 2× longer`,
    torch: (c) => ({
      init: [`self.${c.name} = nn.ConvTranspose1d(${c.ins[0].shape[1]}, ${c.p.filters}, kernel_size=4, stride=2, padding=1)`],
      forward: [`${c.out} = self.${c.name}(${c.xs[0]}.transpose(1, 2)).transpose(1, 2)  # features first, as for Conv1d`],
    }),
    keras: (c) => kerasLayer(c, `layers.Conv1DTranspose(${c.p.filters}, 4, strides=2, padding="same")`),
  },
  {
    type: "ActionQueries",
    stem: "actions",
    label: "Action Queries",
    category: "sequence",
    peeks: () => true,
    what: "A row of learned questions, one per future move. They talk to each other, look at everything the robot sees, and come back as a whole plan.",
    why: "Planning many moves at once means fewer decisions, so small mistakes have less chance to pile up.",
    analogy: "Planning the next few chess moves together, not one at a time.",
    fields: [
      num("steps", "Moves planned", "How many moves come out at once. ACT plans 100.", 1, 512),
      num("layers", "Layers", "How many of these blocks run in a row. ACT uses 7.", 1, 12),
      HEADS,
      num("inner", "Inner size", "How wide the dense part gets in the middle.", 1, 8192),
    ],
    defaults: { steps: 8, layers: 2, heads: 4, inner: 256 },
    infer: ([t], p) => need("Action Queries", t, [2], STEPS, PATCHES) ?? shareError("Action Queries", last(t.shape), n(p, "heads"), "heads", "heads") ?? { out: { shape: [n(p, "steps"), last(t.shape)] } },
    params: ([t], p) => {
      const [d, inner] = [last(t.shape), n(p, "inner")];
      return n(p, "steps") * d + n(p, "layers") * (8 * denseParams(d, d) + denseParams(d, inner) + denseParams(inner, d) + 6 * d) + 2 * d;
    },
    summary: (p) => `${p.steps} moves, ${p.layers} layer${p.layers === 1 ? "" : "s"}`,
    torch: (c) => ({ ...torchModule(c, `ActionQueries(${last(c.ins[0].shape)}, steps=${c.p.steps}, layers=${c.p.layers}, heads=${c.p.heads}, inner=${c.p.inner})`), helpers: ["action_queries"] }),
    keras: (c) => ({ ...kerasLayer(c, `action_queries(steps=${c.p.steps}, depth=${c.p.layers}, heads=${c.p.heads}, inner=${c.p.inner})`), helpers: ["learned_start", "action_queries"] }),
  },
];
