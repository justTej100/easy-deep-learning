import { fmt, headsError, last, n, need, num, tokensError, type EmitContext, type Field, type Infer, type KerasCode, type LayerDef, type TorchCode } from "./kit";
import type { LayerType, Params, Tensor } from "./types";

/**
 * The parts that lead from GPT-2 to Kimi K3, small enough to train in Colab.
 * Each one normalizes its input and adds its result back on top (a skip
 * connection), so a network is simply a stack of them.
 */

export const SKIP: Field = { kind: "toggle", key: "skip", label: "Skip connection", help: "Adds the input back to the result. Deep stacks need it." };
export const HEADS = num("heads", "Heads", "Attention patterns learned side by side.", 1, 16);
const STYLE: Field = {
  kind: "select",
  key: "style",
  label: "Style",
  help: "Plain is what GPT-2 uses. The gated styles let one half decide how much of the other half passes.",
  options: [
    { value: "gelu", label: "Plain (GELU)" },
    { value: "swiglu", label: "Gated (SwiGLU)" },
    { value: "geglu", label: "Gated (GELU)" },
    { value: "situ", label: "Gated (SiTU)" },
  ],
};
const AFTER: Field = { kind: "toggle", key: "after", label: "Normalize again after", help: "A second norm on the result, before it is added back. Used in Gemma 3." };
const BEFORE: Field = { kind: "toggle", key: "before", label: "Normalize first", help: "Evens out the input. OLMo 2 leaves this out and only normalizes the result." };
const TERNARY: Field = { kind: "toggle", key: "ternary", label: "Three-value weights", help: "Every weight acts as minus one, zero or one. Used in BitNet, so the finished model needs no multiplying." };
/** Only settings that were changed show up in the code. */
const extras = (p: Params) => `${p.before ? "" : ", before=False"}${p.after ? ", after=True" : ""}${p.ternary ? ", dense=BitDense" : ""}`;

const wants = "a sequence (steps×features)";

export const emit = (c: EmitContext, call: string, helpers: string[]): { torch: TorchCode; keras: KerasCode } => {
  const [x] = c.xs;
  const plus = c.p.skip ? `${x} + ` : "";
  return {
    torch: { init: [`self.${c.name} = ${call}`], forward: [`${c.out} = ${plus}self.${c.name}(${x})`], helpers },
    keras: { lines: [`${c.out} = ${plus}${snake(call)}(${x})`], helpers },
  };
};

/** The Keras helpers are functions with the same arguments: MemoryAttention(…) becomes memory_attention(…). */
const snake = (call: string) => call.replace(/^\w+/, (name) => name.replace(/([a-z])([A-Z])/g, "$1_$2").toLowerCase());

type Text = { what: string; why: string; analogy: string };

/** DeltaProduct: more corrections at every step. */
const WRITES = num("writes", "Facts per step", "How many facts each step corrects in the memory. 2 or 3 make it a DeltaProduct, which can keep track of things that swap places.", 1, 4);

function memory(type: LayerType, label: string, rule: "linear" | "delta" | "gated" | "kimi", text: Text): LayerDef {
  const several = rule === "delta" || rule === "gated";
  const call = (c: EmitContext) => `MemoryAttention(${last(c.ins[0].shape)}, ${c.p.heads}, "${rule}"${n(c.p, "writes") > 1 ? `, writes=${c.p.writes}` : ""})`;
  return {
    type,
    stem: { linear: "linear_attention", delta: "delta", gated: "gated_delta", kimi: "kimi_delta" }[rule],
    label,
    category: "llm",
    ...text,
    fields: several ? [HEADS, WRITES, SKIP] : [HEADS, SKIP],
    defaults: { heads: 4, ...(several ? { writes: 1 } : {}), skip: true },
    infer: ([t], p) => need(label, t, [2], wants) ?? headsError(label, last(t.shape), n(p, "heads")) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = last(t.shape);
      const h = n(p, "heads");
      const facts = several ? n(p, "writes") : 1;
      const write = rule === "linear" ? 0 : facts * (d * h + h);
      const keep = rule === "gated" ? d * h + h : rule === "kimi" ? d * d + d : 0;
      // The gated rules also get a short convolution, a norm per head and an output gate.
      const extras = rule === "gated" || rule === "kimi" ? 4 * (1 + 2 * facts) * d + d / h + d * d : 0;
      return d + (2 + 2 * facts) * d * d + write + keep + extras;
    },
    summary: (p) => (n(p, "writes") > 1 ? `${p.heads} heads, ${p.writes} facts` : `${p.heads} heads`),
    state: (d, p) => ({ fixed: (d * d) / n(p, "heads") + (rule === "linear" ? d : rule === "delta" ? 0 : 3 * (1 + 2 * (several ? n(p, "writes") : 1)) * d) }),
    torch: (c) => emit(c, call(c), ["memory"]).torch,
    keras: (c) => emit(c, call(c), ["memory"]).keras,
  };
}

/** `size` must split evenly into `parts`; offer the nearest count that works. */
export function shareError(label: string, size: number, parts: number, key: string, word: string): Infer | null {
  if (size % parts === 0) return null;
  let best = parts;
  while (size % best) best--;
  return { error: `${label} splits ${size} features into ${parts} ${word}, and that does not come out even.`, fix: { kind: "set", key, value: best, label: `Use ${best}` } };
}

/** Rotary positions turn numbers in pairs, so every look needs an even size. */
export function turning(label: string, t: Tensor, heads: number, looks: number, wanted: string): Infer {
  const d = last(t.shape);
  const bad = need(label, t, [2], wanted);
  if (bad) return bad;
  const fits = (h: number) => d % ((looks / heads) * h * 2) === 0;
  if (fits(heads)) return { out: { shape: t.shape } };
  let best = heads;
  while (best > 0 && !fits(best)) best--;
  return { error: `${label} needs an even number of features per head, but ${d} features and ${heads} heads give ${Number((d / looks).toFixed(2))}.`, fix: best ? { kind: "set", key: "heads", value: best, label: `Use ${best}` } : undefined };
}

export const LLM_DEFS: LayerDef[] = [
  {
    type: "LearnedPosition",
    stem: "position",
    label: "Learned Position",
    category: "llm",
    slim: true,
    what: "Adds a learned vector to each step, so the network knows the order.",
    why: "GPT-2 marks positions this way instead of with fixed waves.",
    analogy: "Seat numbers the theater picked for itself.",
    fields: [],
    defaults: {},
    infer: ([t]) => need("Learned Position", t, [2], wants) ?? { out: { shape: t.shape } },
    params: ([t]) => t.shape[0] * t.shape[1],
    summary: () => "",
    torch: (c) => ({
      init: [`self.${c.name} = nn.Parameter(torch.randn(${c.ins[0].shape.join(", ")}) * 0.02)`],
      forward: [`${c.out} = ${c.xs[0]} + self.${c.name}`],
    }),
    keras: (c) => ({ lines: [`${c.out} = LearnedPosition()(${c.xs[0]})`], helpers: ["learned_position"] }),
  },
  {
    type: "RMSNorm",
    stem: "norm",
    label: "RMS Norm",
    category: "llm",
    slim: true,
    what: "Scales each step so its numbers have a typical size of one.",
    why: "Does the job of Layer Norm with half the weights. Most recent language models use it.",
    analogy: "Setting every speaker to the same volume.",
    fields: [],
    defaults: {},
    infer: ([t]) => need("RMS Norm", t, [1, 2], "a list of numbers or a sequence") ?? { out: { shape: t.shape } },
    params: ([t]) => last(t.shape),
    summary: () => "",
    torch: (c) => ({ init: [`self.${c.name} = nn.RMSNorm(${last(c.ins[0].shape)}, eps=1e-6)`], forward: [`${c.out} = self.${c.name}(${c.xs[0]})`] }),
    keras: (c) => ({ lines: [`${c.out} = layers.RMSNormalization(epsilon=1e-6)(${c.xs[0]})`] }),
  },
  {
    type: "CausalAttention",
    stem: "attention",
    label: "GPT-2 Attention",
    category: "llm",
    what: "Every step looks back at all the steps before it and gathers what is relevant.",
    why: "Finds any earlier detail exactly. The price is that it has to keep the whole history.",
    analogy: "Keeping every page you have read open on the desk.",
    fields: [HEADS, SKIP],
    defaults: { heads: 4, skip: true },
    infer: ([t], p) => need("GPT-2 Attention", t, [2], wants) ?? headsError("GPT-2 Attention", last(t.shape), n(p, "heads")) ?? { out: { shape: t.shape } },
    params: ([t]) => 4 * (last(t.shape) ** 2 + last(t.shape)) + 2 * last(t.shape),
    summary: (p) => `${p.heads} heads`,
    state: (d) => ({ perStep: 2 * d }),
    torch: (c) => emit(c, `CausalAttention(${last(c.ins[0].shape)}, ${c.p.heads})`, ["causal"]).torch,
    keras: (c) => emit(c, `CausalAttention(${last(c.ins[0].shape)}, ${c.p.heads})`, ["causal"]).keras,
  },
  {
    type: "GroupedAttention",
    stem: "attention",
    label: "Rotary Attention",
    category: "llm",
    what: "Attention that marks positions by turning the vectors, and lets several heads share one history.",
    why: "What Llama 3 and most open models use. Sharing makes the stored history several times smaller.",
    analogy: "A study group where two people share each textbook.",
    fields: [
      HEADS,
      num("groups", "Shared histories", "How many separate histories are kept. Same as Heads means no sharing.", 1, 16),
      num("window", "Look back at most", "Only the last so many steps are visible, which keeps memory small. 0 means all of them.", 0, 4096),
      { kind: "toggle", key: "rotary", label: "Rotary positions", help: "Turns each vector by an angle that depends on its place (RoPE), so order is known." },
      { kind: "toggle", key: "partial", label: "Turn only half", help: "Half of each vector marks the position, the other half is left to compare meaning alone. Used in GLM-4.5." },
      { kind: "toggle", key: "gate", label: "Gated", help: "Evens out queries and keys, and decides how much of each result passes. Used in Qwen3-Next." },
      { kind: "toggle", key: "level", label: "Even out queries and keys", help: "Normalizes both before they are compared, which keeps training steady. Used in Gemma 3." },
      { kind: "toggle", key: "exclusive", label: "Only what others say", help: "Takes out the part of each answer that the step already knew itself. Costs no weights (Exclusive Self Attention)." },
      BEFORE,
      AFTER,
      TERNARY,
      SKIP,
    ],
    defaults: { heads: 4, groups: 2, window: 0, rotary: true, partial: false, gate: false, level: false, exclusive: false, before: true, after: false, ternary: false, skip: true },
    infer: ([t], p) => {
      const d = t.shape[t.shape.length - 1];
      const bad = need("Rotary Attention", t, [2], wants) ?? headsError("Rotary Attention", d, n(p, "heads"));
      if (bad) return bad;
      if (n(p, "heads") % n(p, "groups")) {
        const fits = Array.from({ length: n(p, "heads") }, (_, i) => n(p, "heads") - i).find((g) => g <= n(p, "groups") && n(p, "heads") % g === 0)!;
        return { error: `${p.heads} heads cannot be shared evenly between ${p.groups} histories.`, fix: { kind: "set", key: "groups", value: fits, label: `Keep ${fits}` } };
      }
      if (p.rotary && p.partial && (d / n(p, "heads")) % 4) return { error: `Turning only half needs a size per head that divides by 4, but it is ${d / n(p, "heads")}.`, fix: { kind: "set", key: "partial", value: false, label: "Turn all of it" } };
      if (p.rotary && (d / n(p, "heads")) % 2) return { error: `Rotary positions need an even size per head, but it is ${d / n(p, "heads")}.`, fix: { kind: "set", key: "rotary", value: false, label: "Turn rotary positions off" } };
      return { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const d = last(t.shape);
      const h = d / n(p, "heads");
      return (p.before ? d : 0) + 2 * d * d + 2 * d * n(p, "groups") * h + (p.gate ? d * d : 0) + (p.gate || p.level ? 2 * h : 0) + (p.after ? d : 0);
    },
    summary: (p) => (p.window ? `${p.heads} heads, last ${p.window}` : `${p.heads} heads, ${p.groups} kept`),
    state: (d, p) => {
      const perStep = (2 * d * n(p, "groups")) / n(p, "heads");
      return p.window ? { fixed: perStep * n(p, "window") } : { perStep };
    },
    torch: (c) => emit(c, rotary(c), ["rotate", ...bits(c), "rotary"]).torch,
    keras: (c) => emit(c, rotary(c), ["rotate", ...bits(c), "rotary"]).keras,
  },
  {
    type: "Mamba",
    stem: "mamba",
    label: "Mamba",
    category: "llm",
    what: "Keeps a small running state and decides, step by step, what to write to it and how fast it fades.",
    why: "Reads long sequences without looking back at all, so cost and memory stay flat. The leading rival to attention.",
    analogy: "Following a story by keeping the plot in your head instead of rereading.",
    fields: [num("expand", "Widen by", "How many times wider it gets inside. The paper uses 2.", 1, 4), num("state", "State size", "How many numbers each channel remembers. The paper uses 16.", 1, 64), { kind: "toggle", key: "both", label: "Read both ways", help: "Runs a second state from the end to the start. Good for pictures, but not for writing. This is Vision Mamba." }, SKIP],
    defaults: { expand: 2, state: 8, both: false, skip: true },
    peeks: (p) => Boolean(p.both),
    peekFix: { kind: "set", key: "both", value: false, label: "Read forward only" },
    infer: ([t]) => need("Mamba", t, [2], wants) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = last(t.shape);
      const i = d * n(p, "expand");
      const s = n(p, "state");
      const r = Math.ceil(d / 16);
      return d + 2 * d * i + (p.both ? 2 : 1) * (5 * i + i * (r + 2 * s) + (r + 1) * i + i * s + i) + i * d;
    },
    summary: (p) => `${p.state} per channel${p.both ? ", both ways" : ""}`,
    state: (d, p) => ({ fixed: d * n(p, "expand") * (n(p, "state") + 3) }),
    torch: (c) => emit(c, mamba(c), ["running", "mamba"]).torch,
    keras: (c) => emit(c, mamba(c), ["running", "mamba"]).keras,
  },
  {
    type: "Mamba2",
    stem: "mamba",
    label: "Mamba-2",
    category: "llm",
    what: "Mamba with one fading speed per head, so all steps can be worked out in a single table.",
    why: "The math turns out to be a kind of attention. That makes it faster to train and lets it remember more.",
    analogy: "Finding out that two recipes from different countries are the same dish.",
    fields: [HEADS, num("state", "State size", "How many numbers each channel remembers. The paper uses 128.", 1, 256), num("expand", "Widen by", "How many times wider it gets inside.", 1, 4), SKIP],
    defaults: { heads: 4, state: 16, expand: 2, skip: true },
    infer: ([t], p) => need("Mamba-2", t, [2], wants) ?? shareError("Mamba-2", last(t.shape) * n(p, "expand"), n(p, "heads"), "heads", "heads") ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = last(t.shape);
      const [i, s, h] = [d * n(p, "expand"), n(p, "state"), n(p, "heads")];
      return d + d * (2 * i + 2 * s + h) + 5 * (i + 2 * s) + 3 * h + i + i * d;
    },
    summary: (p) => `${p.heads} heads, ${p.state} per channel`,
    state: (d, p) => ({ fixed: d * n(p, "expand") * (n(p, "state") + 3) + 6 * n(p, "state") }),
    torch: (c) => emit(c, `Mamba2(${last(c.ins[0].shape)}, ${c.p.heads}, state=${c.p.state}, expand=${c.p.expand})`, ["mamba2"]).torch,
    keras: (c) => emit(c, `Mamba2(${last(c.ins[0].shape)}, ${c.p.heads}, state=${c.p.state}, expand=${c.p.expand})`, ["mamba2"]).keras,
  },
  {
    type: "RWKVTime",
    stem: "time_mix",
    label: "RWKV Time Mix",
    category: "llm",
    what: "Keeps a table of facts. Each step fades it channel by channel, corrects one entry and reads an answer.",
    why: "A recurrent network that keeps up with transformers and needs the same small memory for any length. This is RWKV-7.",
    analogy: "A notebook that you tidy a little every time you write in it.",
    fields: [HEADS, SKIP],
    defaults: { heads: 4, skip: true },
    infer: ([t], p) => need("RWKV Time Mix", t, [2], wants) ?? headsError("RWKV Time Mix", last(t.shape), n(p, "heads")) ?? { out: { shape: t.shape } },
    params: ([t]) => {
      const d = last(t.shape);
      return 4 * d * d + 6 * d * Math.max(4, Math.floor(d / 8)) + 15 * d;
    },
    summary: (p) => `${p.heads} heads`,
    state: (d, p) => ({ fixed: (d * d) / n(p, "heads") + d }),
    torch: (c) => emit(c, `TimeMix(${last(c.ins[0].shape)}, ${c.p.heads})`, ["previous", "time_mix"]).torch,
    keras: (c) => emit(c, `TimeMix(${last(c.ins[0].shape)}, ${c.p.heads})`, ["previous", "time_mix"]).keras,
  },
  {
    type: "RWKVChannel",
    stem: "channel_mix",
    label: "RWKV Channel Mix",
    category: "llm",
    what: "Blends each step with the one before it, then widens, squares and narrows it.",
    why: "The thinking half of RWKV. The glance at the previous step gives it a little context for free.",
    analogy: "Thinking something over with the last remark still in your ear.",
    fields: [num("inner", "Inner size", "How wide it gets in the middle. RWKV uses 4 times the input.", 1, 8192), SKIP],
    defaults: { inner: 256, skip: true },
    infer: ([t]) => need("RWKV Channel Mix", t, [2], wants) ?? { out: { shape: t.shape } },
    params: ([t], p) => 3 * last(t.shape) + 2 * last(t.shape) * n(p, "inner"),
    summary: (p) => `${p.inner} inside`,
    state: (d) => ({ fixed: d }),
    torch: (c) => emit(c, `ChannelMix(${last(c.ins[0].shape)}, ${c.p.inner})`, ["previous", "channel_mix"]).torch,
    keras: (c) => emit(c, `ChannelMix(${last(c.ins[0].shape)}, ${c.p.inner})`, ["previous", "channel_mix"]).keras,
  },
  {
    type: "Retention",
    stem: "retention",
    label: "Retention",
    category: "llm",
    what: "Attention without the competition: older steps simply count less, by a fixed amount per step.",
    why: "The same math can run as one fixed-size memory when writing, so it never slows down. This is RetNet.",
    analogy: "Remembering last week clearly and last year faintly.",
    fields: [HEADS, SKIP],
    defaults: { heads: 4, skip: true },
    infer: ([t], p) => turning("Retention", t, n(p, "heads"), n(p, "heads"), wants),
    params: ([t]) => last(t.shape) + 5 * last(t.shape) ** 2,
    summary: (p) => `${p.heads} heads`,
    state: (d, p) => ({ fixed: (d * d) / n(p, "heads") }),
    torch: (c) => emit(c, `Retention(${last(c.ins[0].shape)}, ${c.p.heads})`, ["rotate", "retention"]).torch,
    keras: (c) => emit(c, `Retention(${last(c.ins[0].shape)}, ${c.p.heads})`, ["rotate", "retention"]).keras,
  },
  {
    type: "DiffAttention",
    stem: "diff_attention",
    label: "Differential Attention",
    category: "llm",
    what: "Looks back twice and subtracts the second look from the first.",
    why: "What both looks have in common is mostly noise, so it cancels out and the useful parts stand out.",
    analogy: "Headphones that remove the hum by playing it backwards.",
    fields: [num("heads", "Heads", "Each one looks twice, so use half as many as usual.", 1, 16), num("depth", "Layer number", "How many layers like this come before it. Deeper ones subtract more at the start.", 0, 100), SKIP],
    defaults: { heads: 2, depth: 0, skip: true },
    infer: ([t], p) => turning("Differential Attention", t, n(p, "heads"), 2 * n(p, "heads"), wants),
    params: ([t], p) => last(t.shape) + 4 * last(t.shape) ** 2 + (3 * last(t.shape)) / n(p, "heads"),
    summary: (p) => `${p.heads} heads, twice`,
    state: (d) => ({ perStep: 2 * d }),
    torch: (c) => emit(c, `DifferentialAttention(${last(c.ins[0].shape)}, ${c.p.heads}, depth=${c.p.depth})`, ["rotate", "differential"]).torch,
    keras: (c) => emit(c, `DifferentialAttention(${last(c.ins[0].shape)}, ${c.p.heads}, depth=${c.p.depth})`, ["rotate", "differential"]).keras,
  },
  {
    type: "GriffinBlock",
    stem: "recurrence",
    label: "Gated Recurrence",
    category: "llm",
    what: "Keeps one running average per channel and lets every channel choose how fast it forgets.",
    why: "About as simple as a memory can get, and it still rivals attention. Griffin uses two of these for every attention layer.",
    analogy: "A row of buckets, each with its own leak.",
    fields: [num("blocks", "Groups", "The gates are computed in separate groups, which saves weights.", 1, 16), SKIP],
    defaults: { blocks: 4, skip: true },
    infer: ([t], p) => {
      const bad = need("Gated Recurrence", t, [2], wants);
      if (bad) return bad;
      return shareError("Gated Recurrence", last(t.shape), n(p, "blocks"), "blocks", "groups") ?? { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const d = last(t.shape);
      return d + 3 * (d * d + d) + 5 * d + 2 * ((d * d) / n(p, "blocks") + d) + d;
    },
    summary: () => "one number per channel",
    state: (d) => ({ fixed: 4 * d }),
    torch: (c) => emit(c, `GatedRecurrence(${last(c.ins[0].shape)}, blocks=${c.p.blocks})`, ["running", "recurrence"]).torch,
    keras: (c) => emit(c, `GatedRecurrence(${last(c.ins[0].shape)}, blocks=${c.p.blocks})`, ["running", "recurrence"]).keras,
  },
  {
    type: "MatrixLSTM",
    stem: "xlstm",
    label: "Matrix LSTM",
    category: "llm",
    what: "An LSTM whose memory is a whole table, with gates that can grow very large.",
    why: "The 1997 idea rebuilt by its inventor to train as fast as a transformer. This is the main block of xLSTM.",
    analogy: "Swapping a sticky note for a filing cabinet, and keeping the same careful clerk.",
    fields: [HEADS, SKIP],
    defaults: { heads: 4, skip: true },
    infer: ([t], p) => {
      const d = last(t.shape);
      const bad = need("Matrix LSTM", t, [2], wants);
      if (bad) return bad;
      if (d % 2) return { error: `Matrix LSTM needs an even number of features, but it is receiving ${d}.` };
      return shareError("Matrix LSTM", 2 * d, n(p, "heads"), "heads", "heads") ?? { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const d = last(t.shape);
      const i = 2 * d;
      const h = n(p, "heads");
      return d + 2 * d * i + i * d + 2 * i + 12 * i + 5 * i + 2 * (3 * i * h + h);
    },
    summary: (p) => `${p.heads} heads`,
    state: (d, p) => ({ fixed: (4 * d * d) / n(p, "heads") + 8 * d + n(p, "heads") }),
    torch: (c) => emit(c, `MatrixLSTM(${last(c.ins[0].shape)}, ${c.p.heads})`, ["matrix_lstm"]).torch,
    keras: (c) => emit(c, `MatrixLSTM(${last(c.ins[0].shape)}, ${c.p.heads})`, ["matrix_lstm"]).keras,
  },
  memory("LinearAttention", "Linear Attention", "linear", {
    what: "Folds everything it has read into one fixed-size memory, then reads from that.",
    why: "The memory never grows, however long the text. But facts pile up on top of each other and blur.",
    analogy: "One whiteboard where new notes go straight over the old ones.",
  }),
  memory("DeltaNet", "DeltaNet", "delta", {
    what: "Before writing a fact, checks what the memory already says there and replaces it.",
    why: "Corrects old facts instead of piling onto them. It cannot clear many at once, though.",
    analogy: "Erasing one line on the whiteboard before rewriting it.",
  }),
  memory("GatedDeltaNet", "Gated DeltaNet", "gated", {
    what: "DeltaNet with a forget dial that fades the whole memory.",
    why: "Makes room when the topic changes. The dial fades every fact equally.",
    analogy: "Wiping the whiteboard lightly between meetings.",
  }),
  memory("KimiDelta", "Kimi Delta Attention", "kimi", {
    what: "Gated DeltaNet with a separate forget dial for every channel.",
    why: "Can drop one kind of detail while keeping another. Kimi Linear and Kimi K3 use it for three layers out of four.",
    analogy: "A whiteboard where each column has its own eraser.",
  }),
  {
    type: "LatentAttention",
    stem: "latent_attention",
    label: "Latent Attention",
    category: "llm",
    what: "Looks back at every earlier step, but stores each one in a compressed form.",
    why: "Keeps exact recall with a much smaller history. Kimi K3 uses one after every three delta layers.",
    analogy: "Keeping a one-line summary of every page instead of the page.",
    fields: [HEADS, num("latent", "Stored per step", "How many numbers are kept for each step.", 1, 1024), { kind: "toggle", key: "gate", label: "Output gate", help: "Decides how much of each found detail passes on. Added in Kimi K3." }, SKIP],
    defaults: { heads: 4, latent: 24, gate: true, skip: true },
    infer: ([t], p) => need("Latent Attention", t, [2], wants) ?? headsError("Latent Attention", last(t.shape), n(p, "heads")) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = last(t.shape);
      const r = n(p, "latent");
      return d + 2 * d * r + d * r + 2 * d * r + d * d + (p.gate ? d * d : 0);
    },
    summary: (p) => `${p.heads} heads, ${p.latent} stored`,
    state: (_d, p) => ({ perStep: n(p, "latent") }),
    torch: (c) => emit(c, `LatentAttention(${last(c.ins[0].shape)}, ${c.p.heads}, latent=${c.p.latent}, gate=${c.p.gate ? "True" : "False"})`, ["latent"]).torch,
    keras: (c) => emit(c, `LatentAttention(${last(c.ins[0].shape)}, ${c.p.heads}, latent=${c.p.latent}, gate=${c.p.gate ? "True" : "False"})`, ["latent"]).keras,
  },
  {
    type: "FeedForward",
    stem: "feed_forward",
    label: "Feed Forward",
    category: "llm",
    what: "Widens each step, bends it, and narrows it again.",
    why: "Attention gathers information; this is where the network works on it. Every attention layer is followed by one.",
    analogy: "Going back to your desk after a meeting to think it over.",
    fields: [num("inner", "Inner size", "How wide it gets in the middle. Often 2 to 4 times the input.", 1, 8192), STYLE, BEFORE, AFTER, TERNARY, SKIP],
    defaults: { inner: 256, style: "gelu", before: true, after: false, ternary: false, skip: true },
    infer: ([t]) => need("Feed Forward", t, [1, 2], "a list of numbers or a sequence") ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = last(t.shape);
      const f = n(p, "inner");
      return (p.style === "gelu" ? (p.before ? 2 * d : 0) + d * f + f + f * d + d : (p.before ? d : 0) + 3 * d * f) + (p.after ? d : 0);
    },
    summary: (p) => `${p.inner} inside${p.style === "gelu" ? "" : ", gated"}`,
    torch: (c) => emit(c, `FeedForward(${last(c.ins[0].shape)}, ${c.p.inner}, "${c.p.style}"${extras(c.p)})`, ["bend", ...bits(c), "feed_forward"]).torch,
    keras: (c) => emit(c, `FeedForward(${last(c.ins[0].shape)}, ${c.p.inner}, "${c.p.style}"${extras(c.p)})`, ["bend", ...bits(c), "feed_forward"]).keras,
  },
  {
    type: "MixtureOfExperts",
    stem: "experts",
    label: "Mixture of Experts",
    category: "llm",
    what: "A router sends each step to a few small specialist networks. A shared expert can see every step.",
    why: "Adds knowledge without using all of it every time. Kimi K3 has 898 experts and uses 18 per step.",
    analogy: "A front desk that sends you to the right two specialists.",
    fields: [
      num("experts", "Experts", "How many specialists to choose from.", 2, 64),
      num("active", "Used per step", "How many of them work on each step.", 1, 16),
      num("latent", "Compressed size", "Width of the smaller space the experts work in. 0 keeps the full width.", 0, 1024),
      num("inner", "Inner size", "How wide each expert gets in the middle.", 1, 2048),
      { ...STYLE, options: (STYLE as Extract<Field, { kind: "select" }>).options.slice(1), help: "Kimi Linear uses SwiGLU. Kimi K3 uses SiTU." } as Field,
      { kind: "toggle", key: "shared", label: "Shared expert", help: "One more expert that works on every step. DeepSeek and Kimi have it, Mixtral does not." },
      SKIP,
    ],
    defaults: { experts: 8, active: 2, latent: 48, inner: 96, style: "situ", shared: true, skip: true },
    infer: ([t], p) => {
      const bad = need("Mixture of Experts", t, [2], wants);
      if (bad) return bad;
      if (n(p, "active") > n(p, "experts")) {
        return { error: `It cannot use ${p.active} experts per step when there are only ${p.experts}.`, fix: { kind: "set", key: "active", value: n(p, "experts"), label: `Use ${p.experts}` } };
      }
      return { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const d = last(t.shape);
      const r = n(p, "latent");
      const f = n(p, "inner");
      // router, squeeze, norm and expand, the experts, and one shared expert at full width
      return d + d * n(p, "experts") + (r ? 2 * d * r + r : 0) + n(p, "experts") * 3 * (r || d) * f + (p.shared ? 3 * d * f : 0);
    },
    summary: (p) => `${p.active} of ${p.experts} experts`,
    torch: (c) => emit(c, moe(c), ["bend", "experts"]).torch,
    keras: (c) => emit(c, moe(c), ["bend", "experts"]).keras,
  },
  {
    type: "AttentionResidual",
    stem: "depth_attention",
    label: "Attention Residual",
    category: "llm",
    slim: true,
    multi: true,
    what: "Blends the results of several earlier layers, choosing how much of each to use.",
    why: "Lets a deep layer reach back to an early one directly. Kimi K3 does this every 12 layers.",
    analogy: "Checking your first draft again before writing the final one.",
    fields: [],
    defaults: {},
    infer: (ins) => {
      if (ins.some((t) => t.tokens)) return tokensError("Attention Residual");
      if (ins.length < 2) return { error: "Attention Residual needs a second branch. Pick an earlier layer to connect from in its details." };
      const odd = ins.find((t) => t.shape.length !== 2 || fmt(t.shape) !== fmt(ins[0].shape));
      if (odd) return { error: `Attention Residual needs sequences of the same shape, but it is receiving ${ins.map((t) => fmt(t.shape)).join(" and ")}.` };
      return { out: { shape: ins[0].shape } };
    },
    params: ([t]) => 2 * last(t.shape),
    summary: () => "",
    torch: (c) => ({ init: [`self.${c.name} = AttentionResidual(${last(c.ins[0].shape)})`], forward: [`${c.out} = self.${c.name}(${c.xs.join(", ")})`], helpers: ["depth"] }),
    keras: (c) => ({ lines: [`${c.out} = attention_residual()(${c.xs.join(", ")})`], helpers: ["depth"] }),
  },
];

const rotary = (c: EmitContext) => `RotaryAttention(${last(c.ins[0].shape)}, ${c.p.heads}, groups=${c.p.groups}, rotary=${c.p.rotary ? "True" : "False"}, gate=${c.p.gate ? "True" : "False"}${c.p.window ? `, window=${c.p.window}` : ""}${c.p.level ? ", level=True" : ""}${c.p.exclusive ? ", exclusive=True" : ""}${c.p.rotary && c.p.partial ? ", partial=True" : ""}${extras(c.p)})`;
const bits = (c: EmitContext) => (c.p.ternary ? ["bits"] : []);
const mamba = (c: EmitContext) => `Mamba(${last(c.ins[0].shape)}, expand=${c.p.expand}, state=${c.p.state}${c.p.both ? ", both=True" : ""})`;

function moe(c: EmitContext): string {
  const p: Params = c.p;
  return `MixtureOfExperts(${last(c.ins[0].shape)}, experts=${p.experts}, active=${p.active}, latent=${p.latent}, inner=${p.inner}, style="${p.style}"${p.shared ? "" : ", shared=False"})`;
}
