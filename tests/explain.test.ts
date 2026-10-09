import { describe, expect, it } from "vitest";
import { EXPLAINED } from "@/core/explain";
import { insideOf, type Flow } from "@/core/inside";
import { LAYERS, LAYER_TYPES } from "@/core/layers";
import { PAGES, SHOWCASE } from "@/core/templates";

const ids = PAGES.map((p) => p.id);

describe("explanations", () => {
  it("there is one for every network, and none without a network", () => expect(Object.keys(EXPLAINED).sort()).toEqual([...ids].sort()));
  it("every card leads to a page", () => expect(SHOWCASE.filter((t) => !ids.includes(t.page)).map((t) => t.id)).toEqual([]));

  it.each(ids)("%s is complete", (id) => {
    const { problem, idea, legacy, tries, from = [] } = EXPLAINED[id];
    expect(Math.min(...[problem, legacy, ...idea, ...tries].map((s) => s.length))).toBeGreaterThan(20);
    expect(idea.length).toBeGreaterThan(1);
    expect(tries.length).toBeGreaterThan(1);
    expect(from.filter((f) => !ids.includes(f))).toEqual([]);
    const year = (x: string) => PAGES.find((p) => p.id === x)!.about.year;
    expect(from.filter((f) => f === id || year(f) > year(id))).toEqual([]);
  });

  it("names the layers and settings people can find in the builder", () => {
    const known = LAYER_TYPES.flatMap((t) => [LAYERS[t].label, ...LAYERS[t].fields.map((f) => f.label)]);
    const quoted = Object.values(EXPLAINED).flatMap((e) => e.tries.flatMap((t) => [...t.matchAll(/'([^']+)'/g)].map((m) => m[1])));
    const options = LAYER_TYPES.flatMap((t) => LAYERS[t].fields.flatMap((f) => (f.kind === "select" ? f.options.map((o) => o.label) : [])));
    expect(quoted.filter((q) => !known.includes(q) && !options.some((o) => o.startsWith(q)))).toEqual([]);
  });
});

/** Layers too simple for a drawing of their inside. */
const PLAIN: string[] = [
  "RunningNorm",
  "UpConv1d",
  "DynamicTanh",
];

describe("drawings of what is inside", () => {
  const steps = (flow: Flow): string[] => flow.flatMap((part) => (typeof part === "string" ? [part] : [part.join, ...part.lanes.flatMap(steps)]));
  const SINGLE = ["Input", ...PLAIN, "Output", "Captions", "LastStep", "Conv2d", "Conv1d", "Upsample", "PatchEmbed", "MaxPool2d", "AvgPool2d", "GlobalAvgPool", "GlobalMaxPool", "Flatten", "Reshape", "Linear", "Embedding", "PositionalEncoding", "LSTM", "GRU", "MultiheadAttention", "UpConv", "PixelShuffle", "LocalNorm", "Noise", "LearnedPosition", "RMSNorm", "ReLU", "LeakyReLU", "GELU", "SiLU", "SiTU", "Sigmoid", "Tanh", "Softmax", "Dropout", "BatchNorm", "LayerNorm", "Add", "Concat", "LoopBlock"];
  it("every block has one", () => expect(LAYER_TYPES.filter((t) => !SINGLE.includes(t) && !insideOf(t, LAYERS[t].defaults))).toEqual([]));

  it("is complete for every setting", () => {
    for (const type of LAYER_TYPES) {
      const { fields, defaults } = LAYERS[type];
      const variants = fields.flatMap((f) => (f.kind === "toggle" ? [true, false] : f.kind === "select" ? f.options.map((o) => o.value) : [f.min, f.max]).map((v) => ({ ...defaults, [f.key]: v })));
      for (const params of [defaults, ...variants])
        for (const same of [true, false]) {
          const all = steps(insideOf(type, params, same) ?? []);
          expect(all.filter((s) => !s || /undefined|NaN|>/.test(s)), type).toEqual([]);
        }
    }
  });
});
