import { denseParams, fmt, kerasLayer, last, n, need, num, product, torchModule, type EmitContext, type LayerDef } from "./kit";
import { SKIP, emit } from "./llm";

/** Recurrent, memory and other unusual blocks. Their Python is in memoryCode.ts. */

const SEQUENCE = "a sequence (steps×features)";
const flag = (v: unknown) => (v ? "True" : "False");
const width = (c: EmitContext) => last(c.ins[0].shape);

const both = (torchName: string, kerasName: string, helpers: string[], args: (c: EmitContext) => string): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torchName}(${args(c)})`), helpers }),
  keras: (c) => ({ ...kerasLayer(c, `${kerasName}(${args(c)})`), helpers }),
});
const llm = (call: (c: EmitContext) => string, ...helpers: string[]): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => emit(c, call(c), helpers).torch,
  keras: (c) => emit(c, call(c), helpers).keras,
});

export const MEMORY_DEFS: LayerDef[] = [
  {
    type: "MinimalRNN",
    stem: "minimal",
    label: "Minimal RNN",
    category: "sequence",
    what: "A running state where one gate decides, for every number, how much of it to replace.",
    why: "Its gate looks only at the current step, not at the state. That is enough to train on all steps at once. This is minGRU or minLSTM.",
    analogy: "A whiteboard you can partly wipe, with a fixed rule for when.",
    fields: [
      {
        kind: "select",
        key: "kind",
        label: "Kind",
        help: "minGRU has one gate. minLSTM has two, which are scaled so that they add up to one.",
        options: [
          { value: "gru", label: "minGRU" },
          { value: "lstm", label: "minLSTM" },
        ],
      },
      SKIP,
    ],
    defaults: { kind: "gru", skip: true },
    infer: ([t]) => need("Minimal RNN", t, [2], SEQUENCE) ?? { out: { shape: t.shape } },
    params: ([t], p) => last(t.shape) + (p.kind === "lstm" ? 3 : 2) * denseParams(last(t.shape), last(t.shape)),
    summary: (p) => (p.kind === "lstm" ? "minLSTM" : "minGRU"),
    state: (d) => ({ fixed: d }),
    ...llm((c) => `MinimalRNN(${width(c)}, "${c.p.kind}")`, "running", "minimal_rnn"),
  },
  {
    type: "LinearRecurrent",
    stem: "lru",
    label: "Linear Recurrent Unit",
    category: "sequence",
    what: "A state whose numbers each fade and turn at their own learned speed, then a gated dense layer.",
    why: "A recurrent network without any bend in its loop. That makes it stable over long sequences, and it trains on all steps at once.",
    analogy: "A row of spinning tops, each slowing down in its own time.",
    fields: [num("state", "State size", "How many turning numbers it remembers.", 1, 2048)],
    defaults: { state: 64 },
    infer: ([t]) => need("Linear Recurrent Unit", t, [2], SEQUENCE) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, s] = [last(t.shape), n(p, "state")];
      return 2 * d + 3 * s + 4 * s * d + d + denseParams(d, 2 * d);
    },
    summary: (p) => `state of ${p.state}`,
    state: (_d, p) => ({ fixed: 2 * n(p, "state") }),
    ...both("LinearRecurrent", "linear_recurrent", ["long_filter", "linear_recurrent"], (c) => `${width(c)}, state=${c.p.state}`),
  },
  {
    type: "QuasiRNN",
    stem: "qrnn",
    label: "Quasi-Recurrent",
    category: "sequence",
    what: "Small filters read the last few steps and set the gates of a simple running state.",
    why: "The heavy work happens in filters that run on all steps at once. Only the light part goes step by step, so it is much faster than an LSTM.",
    analogy: "A team reads all pages at once, and one person keeps the running total.",
    fields: [num("units", "Neurons", "How many numbers it remembers and passes on for every step.", 1, 2048), num("kernel", "Steps read", "How many of the latest steps each filter reads.", 1, 9)],
    defaults: { units: 128, kernel: 2 },
    infer: ([t], p) => need("Quasi-Recurrent", t, [2], SEQUENCE) ?? { out: { shape: [t.shape[0], n(p, "units")] } },
    params: ([t], p) => 3 * n(p, "units") * (last(t.shape) * n(p, "kernel") + 1),
    summary: (p) => `${p.units} neurons, ${p.kernel} step${p.kernel === 1 ? "" : "s"}`,
    state: (d, p) => ({ fixed: n(p, "units") + d * (n(p, "kernel") - 1) }),
    ...both("QuasiRNN", "quasi_rnn", ["running", "quasi_rnn"], (c) => `${width(c)}, ${c.p.units}, kernel=${c.p.kernel}`),
  },
  {
    type: "RWKV4Block",
    stem: "rwkv",
    label: "RWKV-4 Block",
    category: "llm",
    what: "Averages what earlier steps said, weighted by how much each one matters and how long ago it was. A gated dense part follows.",
    why: "Works like attention without questions, so two running sums replace the whole history. This is the RWKV that was scaled to 14 billion weights.",
    analogy: "Keeping a grade average where old tests count less.",
    fields: [num("inner", "Inner size", "How wide the dense part gets in the middle. The original uses 4 times the width.", 1, 8192)],
    defaults: { inner: 512 },
    infer: ([t]) => need("RWKV-4 Block", t, [2], SEQUENCE) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = last(t.shape);
      return 5 * d * d + 2 * d * n(p, "inner") + 11 * d;
    },
    summary: (p) => `${p.inner} inside`,
    state: (d) => ({ fixed: 4 * d }),
    ...both("RWKV4Block", "rwkv4_block", ["previous", "running", "rwkv4"], (c) => `${width(c)}, ${c.p.inner}`),
  },
  {
    type: "HungryHippo",
    stem: "hippo",
    label: "H3",
    category: "llm",
    what: "Two memories and two multiplications: a short one that recalls the last steps, and a long one made of fading waves.",
    why: "Earlier state space layers could not look up what followed a word last time. Multiplying the two memories makes that possible.",
    analogy: "One friend remembers who was just here, the other what was said weeks ago.",
    fields: [
      num("waves", "Waves per channel", "How many fading waves the long memory has.", 1, 128),
      num("shift", "Steps recalled", "How many of the latest steps the short memory holds.", 1, 64),
      SKIP,
    ],
    defaults: { waves: 16, shift: 4, skip: true },
    infer: ([t]) => need("H3", t, [2], SEQUENCE) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = last(t.shape);
      return 2 * d + 4 * d * d + d * n(p, "shift") + 4 * d * n(p, "waves") + 2 * d;
    },
    summary: (p) => `${p.waves} waves, last ${p.shift}`,
    state: (d, p) => ({ fixed: d * (2 * n(p, "waves") + n(p, "shift") - 1) }),
    ...llm((c) => `HungryHippo(${width(c)}, waves=${c.p.waves}, shift=${c.p.shift})`, "long_filter", "hungry_hippo"),
  },
  {
    type: "AttentionPooling",
    stem: "attention_pool",
    label: "Attention Pooling",
    category: "pool",
    what: "Scores every step, then adds the steps up with the best ones counting most.",
    why: "Averaging treats every word the same. Here the network learns which words matter, and you can look at the scores to see which ones it picked.",
    analogy: "Underlining the words that decide the review.",
    fields: [num("size", "Inner size", "How many numbers the scoring works with.", 1, 1024)],
    defaults: { size: 64 },
    infer: ([t]) => need("Attention Pooling", t, [2], SEQUENCE) ?? { out: { shape: [last(t.shape)] } },
    params: ([t], p) => (last(t.shape) + 2) * n(p, "size"),
    summary: () => "best steps count most",
    ...both("AttentionPooling", "attention_pooling", ["attention_pooling"], (c) => `${width(c)}, ${c.p.size}`),
  },
  {
    type: "ProductMemory",
    stem: "memory",
    label: "Product-Key Memory",
    category: "llm",
    what: "A big table of learned facts. Every step finds the few rows that fit best and adds up what they say.",
    why: "Each key is made of two halves, so 32 + 32 half keys can find any of 1,024 rows. The table can grow huge and stay quick to search.",
    analogy: "Finding a seat by row and number instead of checking every chair.",
    fields: [
      num("heads", "Heads", "How many searches run side by side in the same table.", 1, 16),
      num("side", "Half keys", "The table has this many rows times itself. The paper uses 512, for 262,144 rows.", 2, 512),
      num("size", "Size of a half key", "How many numbers are compared for each half.", 1, 512),
      num("read", "Rows read", "How many of the best rows each head reads. The paper uses 32.", 1, 64),
      SKIP,
    ],
    defaults: { heads: 4, side: 32, size: 32, read: 8, skip: true },
    infer: ([t], p) => {
      const bad = need("Product-Key Memory", t, [2], SEQUENCE);
      if (bad) return bad;
      if (n(p, "read") > n(p, "side")) return { error: `It can read at most as many rows as there are half keys, but it should read ${p.read} with ${p.side} half keys.`, fix: { kind: "set", key: "read", value: n(p, "side"), label: `Read ${p.side}` } };
      return { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const d = last(t.shape);
      const [h, k, s] = [n(p, "heads"), n(p, "side"), n(p, "size")];
      return 2 * d + denseParams(d, 2 * h * s) + 2 * h * k * s + k * k * d;
    },
    summary: (p) => `${n(p, "side") ** 2} rows, reads ${p.read}`,
    state: () => ({ fixed: 0 }),
    ...llm((c) => `ProductMemory(${width(c)}, ${c.p.heads}, side=${c.p.side}, size=${c.p.size}, read=${c.p.read})`, "product_memory"),
  },
  {
    type: "Maxout",
    stem: "maxout",
    label: "Maxout",
    category: "dense",
    what: "Every neuron works out several answers and keeps the largest.",
    why: "It learns its own bend instead of using a fixed one such as ReLU, and it works well together with dropout.",
    analogy: "Asking five experts and going with the most confident one.",
    fields: [num("units", "Neurons", "How many numbers it outputs.", 1, 4096), num("pieces", "Pieces", "How many answers each neuron picks from.", 1, 16)],
    defaults: { units: 64, pieces: 5 },
    infer: ([t], p) => need("Maxout", t, [1, 2], "a list of numbers", { kind: "insert", type: "Flatten", label: "Add a Flatten before it" }) ?? { out: { shape: [...t.shape.slice(0, -1), n(p, "units")] } },
    params: ([t], p) => denseParams(last(t.shape), n(p, "units") * n(p, "pieces")),
    summary: (p) => `${p.units} neurons, best of ${p.pieces}`,
    state: () => ({ fixed: 0 }),
    ...both("Maxout", "maxout", ["maxout"], (c) => `${width(c)}, ${c.p.units}, ${c.p.pieces}`),
  },
  {
    type: "SineDense",
    stem: "sine",
    label: "Sine Layer",
    category: "dense",
    what: "A dense layer that ends in a sine wave instead of ReLU.",
    why: "Waves can follow fine detail that ReLU smooths over. The weights must start at just the right size, and this layer takes care of that.",
    analogy: "Drawing with curves instead of a ruler.",
    fields: [
      num("units", "Neurons", "How many numbers it outputs.", 1, 4096),
      num("speed", "Speed", "How fast the waves go up and down. The paper uses 30 for photos. Lower gives smoother results.", 1, 100),
      { kind: "toggle", key: "first", label: "First layer", help: "The layer that reads the input starts with larger weights." },
    ],
    defaults: { units: 64, speed: 30, first: false },
    infer: ([t], p) => need("Sine Layer", t, [1, 2], "a list of numbers", { kind: "insert", type: "Flatten", label: "Add a Flatten before it" }) ?? { out: { shape: [...t.shape.slice(0, -1), n(p, "units")] } },
    params: ([t], p) => denseParams(last(t.shape), n(p, "units")),
    summary: (p) => `${p.units} neurons, speed ${p.speed}`,
    state: () => ({ fixed: 0 }),
    ...both("SineDense", "sine_dense", ["sine"], (c) => `${width(c)}, ${c.p.units}, speed=${c.p.speed}, first=${flag(c.p.first)}`),
  },
  {
    type: "CapsuleRouting",
    stem: "capsules",
    label: "Capsules",
    category: "dense",
    what: "Cuts feature maps into small groups of numbers. Every group votes for what the whole looks like, and votes that agree gain weight.",
    why: "A group can say how a part is turned and placed, not only that it is there. Parts then have to fit together to count.",
    analogy: "Witnesses whose stories match are believed more.",
    fields: [
      num("size", "Numbers per part", "How many channels form one small capsule.", 1, 64),
      num("wholes", "Capsules", "How many things to look for. The paper has one for each digit.", 1, 200),
      num("detail", "Numbers per capsule", "How many numbers describe each thing it looks for.", 1, 64),
      num("rounds", "Rounds", "How often the votes are weighed again. The paper recommends 3.", 1, 6),
    ],
    defaults: { size: 8, wholes: 10, detail: 16, rounds: 3 },
    infer: ([t], p) => {
      const bad = need("Capsules", t, [3], "feature maps (channels×height×width)");
      if (bad) return bad;
      const [channels, size] = [t.shape[0], n(p, "size")];
      if (channels % size) {
        let best = Math.min(size, channels);
        while (channels % best) best--;
        return { error: `Capsules cuts the ${channels} channels into groups of ${size}, and that does not come out even.`, fix: { kind: "set", key: "size", value: best, label: `Use groups of ${best}` } };
      }
      return { out: { shape: [n(p, "wholes"), n(p, "detail")] } };
    },
    params: ([t], p) => product(t.shape) * n(p, "wholes") * n(p, "detail"),
    summary: (p) => `${fmt([n(p, "wholes"), n(p, "detail")])}, ${p.rounds} round${p.rounds === 1 ? "" : "s"}`,
    ...both("CapsuleRouting", "CapsuleRouting", ["capsules"], (c) => `${product(c.ins[0].shape) / n(c.p, "size")}, ${c.p.size}, ${c.p.wholes}, ${c.p.detail}, ${c.p.rounds}`),
  },
];
