import { denseParams, last, n, need, num, tokensError, torchModule, kerasLayer, type EmitContext, type Fix, type LayerDef } from "./kit";

/** Layers that each found a different answer to the same question: how should the numbers mix? */

const SEQUENCE = "a sequence (steps×features)";
const LIST = "a list of numbers or a sequence";
const EITHER = "Turn it into a list of numbers with Flatten first.";
const FLAT: Fix = { kind: "insert", type: "Flatten", label: "Add a Flatten before it" };
const PATCHES: Fix = { kind: "insert", type: "PatchEmbed", label: "Add Patches before it" };

/** PascalCase class in PyTorch, snake_case function in Keras, same arguments. */
const both = (torchName: string, kerasName: string, helpers: string[], args: (c: EmitContext) => string): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torchName}(${args(c)})`), helpers }),
  keras: (c) => ({ ...kerasLayer(c, `${kerasName}(${args(c)})`), helpers }),
});

export const MIXING_DEFS: LayerDef[] = [
  {
    type: "Highway",
    stem: "highway",
    label: "Highway",
    category: "dense",
    what: "A dense layer with a gate that decides, number by number, whether to change the input or let it through.",
    why: "The first way to train networks fifty layers deep. ResNet kept the idea and dropped the gate.",
    analogy: "A road with an express lane past every exit.",
    fields: [],
    defaults: {},
    infer: ([t]) => need("Highway", t, [1, 2], `${LIST}. ${EITHER}`, FLAT) ?? { out: { shape: t.shape } },
    params: ([t]) => 2 * denseParams(last(t.shape), last(t.shape)),
    summary: () => "",
    ...both("Highway", "highway", ["highway"], (c) => `${last(c.ins[0].shape)}`),
  },
  {
    type: "KAN",
    stem: "kan",
    label: "KAN",
    category: "dense",
    what: "Learns a whole curve on every connection, where a dense layer learns one number.",
    why: "Small ones can match much larger dense networks on formulas, and you can plot what each connection does.",
    analogy: "Giving every wire its own dimmer instead of an on and off switch.",
    fields: [num("units", "Units", "How many numbers come out.", 1, 4096), num("grid", "Curve pieces", "How many pieces each curve is made of. More pieces bend more finely.", 1, 32)],
    defaults: { units: 8, grid: 5 },
    infer: ([t], p) => need("KAN", t, [1, 2], `${LIST}. ${EITHER}`, FLAT) ?? { out: { shape: [...t.shape.slice(0, -1), n(p, "units")] } },
    params: ([t], p) => last(t.shape) * n(p, "units") * (n(p, "grid") + 5),
    summary: (p) => `${p.units} units`,
    ...both("KAN", "kan", ["kan"], (c) => `${last(c.ins[0].shape)}, ${c.p.units}, grid=${c.p.grid}`),
  },
  {
    type: "FourierMix",
    stem: "fourier",
    label: "Fourier Mix",
    category: "sequence",
    what: "Mixes all the steps with a Fourier transform, the math that splits a sound into its notes.",
    why: "Has almost nothing to learn and is very fast, yet gets close to attention on reading tasks. This is FNet.",
    analogy: "Hearing the whole chord instead of asking about each note.",
    fields: [],
    defaults: {},
    peeks: () => true,
    peekFix: { kind: "swap", type: "CausalAttention", label: "Use GPT-2 Attention instead" },
    infer: ([t]) => need("Fourier Mix", t, [2], SEQUENCE, PATCHES) ?? { out: { shape: t.shape } },
    params: ([t]) => 2 * last(t.shape),
    summary: () => "",
    ...both("FourierMix", "fourier_mix", ["fourier"], (c) => `${last(c.ins[0].shape)}`),
  },
  {
    type: "GatedMLP",
    stem: "gated_mlp",
    label: "Gated MLP",
    category: "sequence",
    what: "Dense layers only. Half of the features, mixed across the steps, decide how much of the other half passes.",
    why: "One learned table of how steps relate replaces attention, and keeps up with it on pictures. This is gMLP.",
    analogy: "Half the team listens to the room and signals the other half when to speak.",
    fields: [num("inner", "Inner size", "How wide it gets in the middle. Must be even. The paper uses 6 times the input.", 2, 8192), { kind: "toggle", key: "causal", label: "Only look back", help: "Hides later steps. Needed when the job is to write the next letter." }],
    defaults: { inner: 256, causal: false },
    peeks: (p) => !p.causal,
    peekFix: { kind: "set", key: "causal", value: true, label: "Only look back" },
    infer: ([t], p) => {
      const bad = need("Gated MLP", t, [2], SEQUENCE, PATCHES);
      if (bad) return bad;
      if (n(p, "inner") % 2) return { error: "Gated MLP splits its inner size in half, so it must be even.", fix: { kind: "set", key: "inner", value: n(p, "inner") + 1, label: `Use ${n(p, "inner") + 1}` } };
      return { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const [s, d] = t.shape;
      const f = n(p, "inner");
      return 2 * d + denseParams(d, f) + f + s * s + s + denseParams(f / 2, d);
    },
    summary: (p) => `${p.inner} inside`,
    ...both("GatedMLP", "gated_mlp", ["gated_mlp"], (c) => `${c.ins[0].shape.join(", ")}, ${c.p.inner}, causal=${c.p.causal ? "True" : "False"}`),
  },
  {
    type: "WaveNetBlock",
    stem: "wavenet",
    label: "WaveNet Block",
    category: "sequence",
    what: "A filter that only looks back, with gaps between the steps it reads, and a gate on the result.",
    why: "Doubling the gap in every block covers a long history with few layers. It made computer voices sound human.",
    analogy: "Checking yesterday, then last week, then last month.",
    fields: [num("dilation", "Gap", "How far apart the steps it reads are. Double it from block to block: 1, 2, 4, 8.", 1, 512), num("kernel", "Steps read", "How many steps the filter reads at once.", 2, 9)],
    defaults: { dilation: 1, kernel: 2 },
    infer: ([t]) => need("WaveNet Block", t, [2], SEQUENCE) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = last(t.shape);
      return 2 * (n(p, "kernel") * d * d + d) + denseParams(d, d);
    },
    summary: (p) => `gap ${p.dilation}`,
    state: (d, p) => ({ fixed: d * n(p, "dilation") * (n(p, "kernel") - 1) }),
    ...both("WaveNetBlock", "wavenet_block", ["wavenet"], (c) => `${last(c.ins[0].shape)}, gap=${c.p.dilation}, kernel=${c.p.kernel}`),
  },
  {
    type: "TemporalBlock",
    stem: "temporal",
    label: "Temporal Block",
    category: "sequence",
    what: "Two filters that only look back, with gaps between the steps they read, and a shortcut around them.",
    why: "Plain convolutions, stacked with doubling gaps, matched or beat LSTMs on many tasks. This is the TCN.",
    analogy: "Reading a diary by checking this week, then this month, then this year.",
    fields: [num("filters", "Filters", "How many features come out per step.", 1, 2048), num("dilation", "Gap", "How far apart the steps it reads are. Double it from block to block.", 1, 512), num("kernel", "Steps read", "How many steps each filter reads at once.", 2, 9)],
    defaults: { filters: 64, dilation: 1, kernel: 3 },
    infer: ([t], p) => need("Temporal Block", t, [2], SEQUENCE) ?? { out: { shape: [t.shape[0], n(p, "filters")] } },
    params: ([t], p) => {
      const [i, o, k] = [last(t.shape), n(p, "filters"), n(p, "kernel")];
      return k * i * o + 2 * o + k * o * o + 2 * o + (i === o ? 0 : denseParams(i, o));
    },
    summary: (p) => `${p.filters} filters, gap ${p.dilation}`,
    state: (d, p) => ({ fixed: (d + n(p, "filters")) * n(p, "dilation") * (n(p, "kernel") - 1) }),
    ...both("TemporalBlock", "temporal_block", ["temporal"], (c) => `${last(c.ins[0].shape)}, ${c.p.filters}, gap=${c.p.dilation}, kernel=${c.p.kernel}`),
  },
  {
    type: "StateSpace",
    stem: "state_space",
    label: "State Space",
    category: "sequence",
    what: "Gives every channel a set of fading waves, and describes the past as a mix of them.",
    why: "Remembers over thousands of steps and trains as one long filter. This is S4, which Mamba grew out of.",
    analogy: "A row of tuning forks: strike them now, and you can still hear it later.",
    fields: [num("waves", "Waves per channel", "How many fading waves each channel remembers with. The paper uses 32.", 1, 128)],
    defaults: { waves: 16 },
    infer: ([t]) => need("State Space", t, [2], SEQUENCE) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = last(t.shape);
      return 2 * d * d + 4 * d * n(p, "waves") + 6 * d;
    },
    summary: (p) => `${p.waves} waves each`,
    state: (d, p) => ({ fixed: 2 * d * n(p, "waves") }),
    ...both("StateSpace", "state_space", ["long_filter", "state_space"], (c) => `${last(c.ins[0].shape)}, waves=${c.p.waves}`),
  },
  {
    type: "Hyena",
    stem: "hyena",
    label: "Hyena",
    category: "sequence",
    what: "A filter as long as the whole text, with gates before and after it. A small network writes the filter.",
    why: "Reaches back as far as attention does, but the work grows much more slowly with the length of the text.",
    analogy: "One long comb pulled through the whole text, instead of comparing every pair of words.",
    fields: [],
    defaults: {},
    infer: ([t]) => need("Hyena", t, [2], SEQUENCE) ?? { out: { shape: t.shape } },
    params: ([t]) => {
      const d = last(t.shape);
      return 2 * d + denseParams(d, 3 * d) + 12 * d + denseParams(d, d) + 256 + 2 * 4160 + 64 * d + d;
    },
    summary: () => "",
    state: (d) => ({ perStep: d }),
    ...both("Hyena", "hyena", ["long_filter", "hyena"], (c) => `${last(c.ins[0].shape)}, ${c.ins[0].shape[0]}`),
  },
  {
    type: "ShortConv",
    stem: "short_conv",
    label: "Short Convolution",
    category: "sequence",
    what: "Looks at the last few steps only, with a gate on the way in and another on the way out.",
    why: "Much of language is local, so many layers do not need a long view. LFM2 uses it to run fast on phones.",
    analogy: "Following a conversation by the last thing that was said.",
    fields: [num("kernel", "Steps read", "How many steps it sees. LFM2 uses 3.", 2, 9)],
    defaults: { kernel: 3 },
    infer: ([t]) => need("Short Convolution", t, [2], SEQUENCE) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = last(t.shape);
      return d + 4 * d * d + n(p, "kernel") * d;
    },
    summary: (p) => `last ${p.kernel} steps`,
    state: (d, p) => ({ fixed: d * (n(p, "kernel") - 1) }),
    ...both("ShortConv", "short_conv", ["short_conv"], (c) => `${last(c.ins[0].shape)}, kernel=${c.p.kernel}`),
  },
  {
    type: "Captions",
    stem: "captions",
    label: "Captions",
    category: "sequence",
    source: true,
    what: "Starts a second stream: one short caption for every class, spelled out in letters.",
    why: "A network that reads the names of its classes can learn what they mean, instead of treating them as numbers.",
    analogy: "The cards next to the paintings in a museum.",
    fields: [
      {
        kind: "select",
        key: "pattern",
        label: "Caption",
        help: "The class name goes where the dots are. CLIP did better with a whole sentence than with a bare name.",
        options: [
          { value: "photo", label: "a photo of a …" },
          { value: "name", label: "only the name" },
        ],
      },
      num("steps", "Letters", "How many letters of each caption are read. Short ones get empty steps in front.", 4, 128),
    ],
    defaults: { pattern: "photo", steps: 32 },
    infer: (_ins, p, ctx) =>
      ctx.task === "classify" && ctx.classes > 0
        ? { out: { shape: [n(p, "steps")], tokens: true, vocab: 96 } }
        : { error: "Captions are made from class names, so they need data where the answer is one of a few classes.", fix: { kind: "remove", label: "Remove this layer" } },
    params: () => 0,
    summary: (p) => (p.pattern === "photo" ? "a photo of a …" : "class names"),
    ...both("Captions", "Captions", ["captions"], (c) => `CLASSES, "${c.p.pattern === "photo" ? "a photo of a {}" : "{}"}", steps=${c.p.steps}`),
  },
  {
    type: "Match",
    stem: "match",
    label: "Match",
    category: "combine",
    multi: true,
    meets: true,
    what: "Compares the data with every caption and scores how well they fit.",
    why: "Pictures and words end up in the same space, so any sentence can become a class. This is the heart of CLIP.",
    analogy: "Laying a photo next to a stack of captions and pointing at the right one.",
    fields: [],
    defaults: {},
    infer: (ins, _p, ctx) => {
      const [data, captions] = [ins.filter((t) => !t.captions), ins.filter((t) => t.captions)];
      const bad = ins.find((t) => t.tokens || t.shape.length !== 1);
      if (bad) return bad.tokens ? tokensError("Match") : { error: `Match needs one list of numbers from each side, but it is receiving ${bad.shape.join("×")}. End both sides with a Global Average, a Last Step or a Flatten.` };
      if (data.length === 1 && !captions.length) return { error: "Match needs captions to compare with.", fix: { kind: "captions", size: data[0].shape[0], label: "Add captions" } };
      if (data.length !== 1 || captions.length !== 1) return { error: "Match compares exactly two things: one branch that saw the data and one that read the captions." };
      if (data[0].shape[0] !== captions[0].shape[0]) return { error: `Both sides must end in lists of the same length, but they have ${data[0].shape[0]} and ${captions[0].shape[0]} numbers. Set the units of their last Dense layers to the same number.` };
      return { out: { shape: [ctx.classes], scores: true } };
    },
    params: () => 1,
    summary: () => "by angle",
    torch: (c) => ({ init: [`self.${c.name} = Match()`], forward: [`${c.out} = self.${c.name}(${sides(c)})`], helpers: ["match"] }),
    keras: (c) => ({ lines: [`${c.out} = Match()(${sides(c)})`], helpers: ["match"] }),
  },
];

/** The data first, whichever was connected first. */
const sides = (c: EmitContext) => (c.ins[0].captions ? [c.xs[1], c.xs[0]] : c.xs).join(", ");
