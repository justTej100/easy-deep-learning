import { headsError, kerasLayer, last, n, need, num, torchModule, type EmitContext, type LayerDef } from "./kit";
import { HEADS, turning } from "./llm";

const STEPS = "a sequence (steps×features)";
const INNER = num("inner", "Inner size", "How wide the dense part gets in the middle.", 1, 8192);
const START = num("start", "Starting steepness", "How sharply the curve bends before training. Wide models need a smaller value.", 0.05, 4, 0.05);
const width = (c: EmitContext) => last(c.ins[0].shape);
/** Attention with four square tables, and a gated dense part. */
const reader = (d: number, inner: number) => 4 * d * d + 3 * d * inner;

const tanhBlock = (c: EmitContext) => `${width(c)}, heads=${c.p.heads}, inner=${c.p.inner}, start=${c.p.start}`;
const recursions = (c: EmitContext) => `${width(c)}, rounds=${c.p.rounds}, layers=${c.p.layers}, heads=${c.p.heads}, inner=${c.p.inner}`;
const thoughts = (c: EmitContext) => `ticks=${c.p.ticks}, neurons=${c.p.neurons}, memory=${c.p.memory}, pairs=${c.p.pairs}, width=${c.p.width}, heads=${c.p.heads}`;
/** Size of the hidden layer in each neuron's own small network. */
const PRIVATE = 8;

/** Blocks of the looping family. Their Python is in loopingCode.ts. */
export const LOOPING_DEFS: LayerDef[] = [
  {
    type: "DynamicTanh",
    stem: "dyt",
    label: "Dynamic Tanh",
    category: "llm",
    slim: true,
    what: "Squeezes every number into a fixed range with an S-shaped curve, then scales and shifts each feature.",
    why: "Does the job of a norm without working out any averages. The curve learns how steep it should be.",
    analogy: "A volume limiter that never needs to hear the whole song.",
    fields: [START],
    defaults: { start: 0.5 },
    infer: ([t]) => need("Dynamic Tanh", t, [1, 2], "a list of numbers or a sequence") ?? { out: { shape: t.shape } },
    params: ([t]) => 2 * last(t.shape) + 1,
    summary: (p) => `starts at ${p.start}`,
    torch: (c) => ({ ...torchModule(c, `DynamicTanh(${width(c)}, start=${c.p.start})`), helpers: ["dynamic_tanh"] }),
    keras: (c) => ({ ...kerasLayer(c, `DynamicTanh(start=${c.p.start})`), helpers: ["dynamic_tanh"] }),
  },
  {
    type: "TanhTransformer",
    stem: "tanh_transformer",
    label: "Tanh Transformer",
    category: "llm",
    what: "A Llama layer without a single norm. A learned S-shaped curve stands where each norm was.",
    why: "Shows that transformers can be trained without normalization. This is the body of the DyT language models.",
    analogy: "The same kitchen, with a tap that limits itself instead of someone watching the pressure.",
    fields: [HEADS, INNER, START],
    defaults: { heads: 4, inner: 256, start: 1 },
    infer: ([t], p) => turning("Tanh Transformer", t, n(p, "heads"), n(p, "heads"), STEPS),
    params: ([t], p) => reader(last(t.shape), n(p, "inner")) + 2 * (2 * last(t.shape) + 1),
    summary: (p) => `${p.heads} heads, no norm`,
    state: (d) => ({ perStep: 2 * d }),
    torch: (c) => ({ ...torchModule(c, `TanhTransformer(${tanhBlock(c)})`), helpers: ["rotate", "rotary", "bend", "feed_forward", "dynamic_tanh", "tanh_transformer"] }),
    keras: (c) => ({ ...kerasLayer(c, `tanh_transformer(${tanhBlock(c)})`), helpers: ["rotate", "rotary", "bend", "feed_forward", "dynamic_tanh", "tanh_transformer"] }),
  },
  {
    type: "MixtureOfRecursions",
    stem: "recursions",
    label: "Mixture of Recursions",
    category: "llm",
    what: "Runs the same layers several times, and picks for every step how many rounds it gets.",
    why: "Hard words get more thinking, easy words leave early. Extra rounds add no weights beyond the small picker.",
    analogy: "A teacher who goes over hard questions three times and easy ones once.",
    fields: [num("rounds", "Most rounds", "The largest number of rounds a step can get. The paper tries 2 to 4.", 1, 8), num("layers", "Layers", "How many of these blocks run in a row.", 1, 24), HEADS, INNER],
    defaults: { rounds: 3, layers: 2, heads: 4, inner: 256 },
    infer: ([t], p) => turning("Mixture of Recursions", t, n(p, "heads"), n(p, "heads"), STEPS),
    params: ([t], p) => {
      const d = last(t.shape);
      return n(p, "layers") * (reader(d, n(p, "inner")) + 2 * d) + (d + 1) * n(p, "rounds");
    },
    summary: (p) => `${p.layers} layers, up to ${p.rounds} times`,
    // The most it can need: steps that leave early store less.
    state: (d, p) => ({ perStep: 2 * d * n(p, "layers") * n(p, "rounds") }),
    torch: (c) => ({ ...torchModule(c, `MixtureOfRecursions(${recursions(c)})`), helpers: ["rotate", "bend", "feed_forward", "recursions"] }),
    keras: (c) => ({ ...kerasLayer(c, `mixture_of_recursions(${recursions(c)})`), helpers: ["rotate", "bend", "feed_forward", "recursions"] }),
  },
  {
    type: "ThoughtMachine",
    stem: "thought",
    label: "Continuous Thought",
    category: "sequence",
    peeks: () => true,
    what: "A group of neurons that thinks for several ticks, looking at the input again at each one. The answer is which neurons fire together.",
    why: "It can look at one place, think, then look at another. Each neuron has a small network of its own that reads its recent past.",
    analogy: "Studying a painting for a while, letting your eyes wander, before you say what it shows.",
    fields: [
      num("ticks", "Ticks", "How many times it looks and thinks. More ticks add no weights.", 1, 50),
      num("neurons", "Neurons", "How many neurons there are.", 2, 4096),
      num("memory", "Memory", "How many past ticks each neuron can see.", 1, 50),
      num("pairs", "Pairs", "How many pairs of neurons are compared. This is the size of the output.", 1, 8192),
      num("width", "Width", "Size of the vectors it looks at.", 1, 2048),
      HEADS,
    ],
    defaults: { ticks: 8, neurons: 128, memory: 8, pairs: 128, width: 64, heads: 4 },
    infer: ([t], p) => need("Continuous Thought", t, [2], STEPS) ?? headsError("Continuous Thought", n(p, "width"), n(p, "heads")) ?? { out: { shape: [n(p, "pairs")] } },
    params: ([t], p) => {
      const [w, count, pairs] = [n(p, "width"), n(p, "neurons"), n(p, "pairs")];
      const facts = (last(t.shape) + 1) * w + 2 * w;
      const look = (pairs + 1) * w + 4 * (w * w + w);
      const synapses = (w + count + 1) * 2 * count + 2 * count;
      const own = count * (2 * PRIVATE * (n(p, "memory") + 1) + 2 * (PRIVATE + 1));
      const start = count * (1 + n(p, "memory"));
      return facts + look + synapses + own + start + 2 * pairs;
    },
    summary: (p) => `${p.neurons} neurons, ${p.ticks} ticks`,
    torch: (c) => ({ ...torchModule(c, `ThoughtMachine(${width(c)}, ${thoughts(c)})`), helpers: ["thought_machine"] }),
    keras: (c) => ({ ...kerasLayer(c, `ThoughtMachine(${thoughts(c)})`), helpers: ["thought_machine"] }),
  },
];
