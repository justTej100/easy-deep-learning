import { denseParams, last, n, need, num, type EmitContext, type LayerDef } from "./kit";
import { HEADS, SKIP, emit, shareError } from "./llm";

/** Blocks of the recurrent family. Their Python is in recurrentCode.ts. */

const SEQUENCE = "a sequence (steps×features)";
const width = (c: EmitContext) => last(c.ins[0].shape);
const code = (call: (c: EmitContext) => string, ...helpers: string[]): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => emit(c, call(c), helpers).torch,
  keras: (c) => emit(c, call(c), helpers).keras,
});

export const RECURRENT_DEFS: LayerDef[] = [
  {
    type: "HeadwiseLSTM",
    stem: "headwise_lstm",
    label: "Headwise LSTM",
    category: "llm",
    what: "An LSTM with a table for a memory. It works at the normal width, and each head has one write gate and one forget gate.",
    why: "The first xLSTM block made everything twice as wide around its memory. Without that, and without the short filter, it runs much faster. This is the block of xLSTM 7B.",
    analogy: "The same filing cabinet in a smaller office, with less walking around.",
    fields: [HEADS, SKIP],
    defaults: { heads: 4, skip: true },
    infer: ([t], p) => {
      const bad = need("Headwise LSTM", t, [2], SEQUENCE);
      if (bad) return bad;
      const d = last(t.shape);
      if (d % 2) return { error: `Headwise LSTM needs an even number of features, but it is receiving ${d}.` };
      return shareError("Headwise LSTM", d / 2, n(p, "heads"), "heads", "heads") ?? { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const d = last(t.shape);
      return 4 * d * d + 2 * d + 2 * denseParams(d, n(p, "heads"));
    },
    summary: (p) => `${p.heads} heads`,
    state: (d, p) => ({ fixed: (d * d) / (2 * n(p, "heads")) + d / 2 + n(p, "heads") }),
    ...code((c) => `HeadwiseLSTM(${width(c)}, ${c.p.heads})`, "headwise_lstm"),
  },
  {
    type: "AttentiveSRU",
    stem: "sru",
    label: "SRU++",
    category: "sequence",
    what: "A light running state, one number at a time. Attention over earlier steps prepares what goes into it.",
    why: "The state keeps track of order, so attention needs no positions. The paper found that a few layers with attention are nearly as good as attention everywhere.",
    analogy: "Keeping a diary, and leafing back through it before writing the next line.",
    fields: [
      num("inner", "Inner size", "How many numbers the attention works with. The paper uses a quarter of the width.", 1, 2048),
      { kind: "toggle", key: "attend", label: "Look back", help: "Turn this off to leave out the attention and keep only the running state." },
    ],
    defaults: { inner: 64, attend: true },
    infer: ([t]) => need("SRU++", t, [2], SEQUENCE) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, i] = [last(t.shape), n(p, "inner")];
      return 4 * d * i + 2 * i + 4 * d + (p.attend ? 2 * i * i + 1 : 0);
    },
    summary: (p) => `${p.inner} inside${p.attend ? "" : ", no attention"}`,
    state: (d, p) => (p.attend ? { perStep: 2 * n(p, "inner") } : { fixed: d }),
    ...code((c) => `AttentiveSRU(${width(c)}, ${c.p.inner}${c.p.attend ? "" : ", attend=False"})`, "attentive_sru"),
  },
  {
    type: "OscillatorBank",
    stem: "oscillators",
    label: "Oscillators",
    category: "sequence",
    what: "A set of springs. Every step gives them a push, they swing and slowly calm down, and the layer reads where they are.",
    why: "Springs cannot blow up, so the memory stays stable over very long signals. The whole swing can be worked out at once. This is the LinOSS block.",
    analogy: "Wind chimes: you can hear from the sound how the wind blew.",
    fields: [num("state", "Oscillators", "How many springs it has, each with its own stiffness and pace.", 1, 2048)],
    defaults: { state: 64 },
    infer: ([t]) => need("Oscillators", t, [2], SEQUENCE) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, s] = [last(t.shape), n(p, "state")];
      return 2 * s + 4 * s * d + d + 2 * denseParams(d, d);
    },
    summary: (p) => `${p.state} springs`,
    // position and speed of every spring, both complex numbers
    state: (_d, p) => ({ fixed: 4 * n(p, "state") }),
    ...code((c) => `OscillatorBank(${width(c)}, ${c.p.state})`, "long_filter", "oscillator_bank"),
  },
  {
    type: "ClosedFormRNN",
    stem: "cfc",
    label: "Closed-form Continuous",
    category: "sequence",
    what: "A small network proposes two new states. A gate that depends on the time passed blends them.",
    why: "Liquid networks follow an equation over time, which needs a slow solver. This formula comes close to the solution in one go. It is the CfC cell.",
    analogy: "Using a formula for where the ball lands instead of filming its whole flight.",
    fields: [
      num("units", "Neurons", "How many numbers it remembers and passes on for every step.", 1, 2048),
      num("inner", "Inner size", "How wide the small shared network is.", 1, 2048),
      num("gap", "Time per step", "How much time passes between two steps. The gate multiplies by it.", 1, 60),
    ],
    defaults: { units: 64, inner: 64, gap: 1 },
    infer: ([t], p) => need("Closed-form Continuous", t, [2], SEQUENCE) ?? { out: { shape: [t.shape[0], n(p, "units")] } },
    params: ([t], p) => denseParams(last(t.shape) + n(p, "units"), n(p, "inner")) + denseParams(n(p, "inner"), 4 * n(p, "units")),
    summary: (p) => `${p.units} neurons, ${p.inner} inside`,
    state: (_d, p) => ({ fixed: n(p, "units") }),
    ...code((c) => `ClosedFormRNN(${width(c)}, ${c.p.units}, ${c.p.inner}, gap=${c.p.gap})`, "closed_form"),
  },
];
