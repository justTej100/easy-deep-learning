import { describe, expect, it } from "vitest";
import { netContext, resolveData } from "@/core/datasets";
import { analyze } from "@/core/graph";
import { LAYERS } from "@/core/layers";
import { cleanData } from "@/core/project";
import { buildChain, parseRecipe } from "@/core/recipe";
import { TEMPLATES } from "@/core/templates";
import type { LayerType, Params } from "@/core/types";

/**
 * The blocks are only worth showing off if they are the real ones. Built at
 * their original size, they must have the weight counts published for them.
 */
const names = Array.from({ length: 1000 }, (_, i) => `Class ${i}`);
const times = (n: number, text: string) => Array(n).fill(text).join(" > ");

/** `bias` is what our plain Conv 2D has on top: a bias before a batch norm, which the originals leave out. */
const weights = (recipe: string, bias = 0) => {
  const r = parseRecipe(recipe);
  expect(r.unknown).toEqual([]);
  const a = analyze(buildChain(r.layers, { name: "t", data: cleanData({ id: "images", size: 224, classNames: names }) }));
  expect(a.problem).toBeNull();
  return a.totalParams - bias;
};

const stem = "conv 64 7x7 s2 > batchnorm > relu > pool 3 s2";
const stages = (word: string, plan: Array<[filters: number, blocks: number]>) => plan.map(([f, n], i) => [`${word} ${f}${i ? " s2" : ""}`, ...Array(n - 1).fill(`${word} ${f}`)].join(" > ")).join(" > ");

describe("published weight counts", () => {
  it("AlexNet", () => expect(analyze(TEMPLATES.find((t) => t.id === "alexnet-full")!.build()).totalParams).toBe(60_965_224));
  it("VGG-16", () => {
    const vgg = [[64, 2], [128, 2], [256, 3], [512, 3], [512, 3]].map(([f, n]) => `${times(n, `conv ${f} > relu`)} > pool`).join(" > ");
    expect(weights(`${vgg} > flatten > dense 4096 > relu > dense 4096 > relu`)).toBe(138_357_544);
  });
  it("ResNet-18", () => expect(weights(`${stem} > ${stages("residual", [[64, 2], [128, 2], [256, 2], [512, 2]])} > globalavg`, 64)).toBe(11_689_512));
  it("ResNet-50", () => expect(weights(`${stem} > ${stages("bottleneck", [[256, 3], [512, 4], [1024, 6], [2048, 3]])} > globalavg`, 64)).toBe(25_557_032));
  it("ResNeXt-50 32x4d", () => {
    const wide = (plan: Array<[number, number]>) => plan.map(([f, n], i) => Array.from({ length: n }, (_, j) => `resnext ${f} ${i && !j ? 2 : 1} 32`).join(" > ")).join(" > ");
    expect(weights(`${stem} > ${wide([[256, 3], [512, 4], [1024, 6], [2048, 3]])} > globalavg`, 64)).toBe(25_028_904);
  });
  it("Wide ResNet-50-2", () => expect(weights(`${stem} > ${stages("widebottleneck", [[256, 3], [512, 4], [1024, 6], [2048, 3]])} > globalavg`, 64)).toBe(68_883_240));
  it("Wide ResNet-28-10", () => {
    const r = parseRecipe(`conv 16 > ${stages("preact", [[160, 4], [320, 4], [640, 4]])} > batchnorm > relu > globalavg`);
    const total = analyze(buildChain(r.layers, { name: "t", data: { id: "cifar10" } })).totalParams - 16;
    expect(total / 1e6).toBeCloseTo(36.5, 1);
  });
  it("SqueezeNet 1.1", () => {
    const fires = [[16, 64, 2], [32, 128, 2], [48, 192, 2], [64, 256, 2]].flatMap(([s, e, n]) => Array(n).fill(`fire ${s} ${e} ${e}`)).join(" > ");
    expect(weights(`conv 64 s2 > relu > pool 3 s2 > ${fires} > globalavg`)).toBe(1_235_496);
  });
  it("ShuffleNetV2", () => {
    const units = stages("shuffle", [[116, 4], [232, 8], [464, 4]]).replace("shuffle 116", "shuffle 116 s2");
    expect(weights(`conv 24 s2 > batchnorm > relu > pool 3 s2 > ${units} > conv 1024 1x1 > batchnorm > relu > globalavg`, 24 + 1024)).toBe(2_278_604);
  });
  it("ConvMixer-768/32", () => expect(weights(`conv 768 7x7 s7 pad0 > relu > batchnorm > ${times(32, "convmixer 7")} > globalavg`) / 1e6).toBeCloseTo(21.1, 1));
  it("PoolFormer-S12", () => {
    const plan = [[64, 2], [128, 2], [320, 6], [512, 2]];
    const body = plan.map(([f, n], i) => `conv ${f} ${i ? "3x3 s2" : "7x7 s4"} > ${times(n, "poolformer 4")}`).join(" > ");
    expect(weights(`${body} > globalavg > layernorm`)).toBe(11_915_176);
  });
  it("xLSTM 164M", () => {
    const write = (n: number) => analyze(buildChain(parseRecipe(`embed 768 > ${times(n, "xlstm 4")}`).layers, { name: "t", data: { id: "text" } })).totalParams;
    expect((24 * (write(2) - write(1)) + 2 * 50_304 * 768 + 768) / 1e6).toBeCloseTo(163.8, 1);
  });
  it("Mixtral 8x7B experts, at a quarter of the width", () => {
    const write = (n: number) => analyze(buildChain(parseRecipe(`embed 1024 > ${times(n, "mixtral 8 2 2048")}`).layers, { name: "t", data: { id: "text" } })).totalParams;
    expect(write(2) - write(1)).toBe(1024 + 8 * 1024 + 8 * 3 * 1024 * 2048);
  });
  it("DenseNet-121", () => {
    // The original does not shrink after its last block; that step is 2c + c²/2 weights and halves what follows.
    const all = weights(`${stem} > denseblock 6 32 > denseblock 12 32 > denseblock 24 32 > denseblock 16 32 > batchnorm > relu > globalavg`, 64);
    const c = 1024;
    const shrunk = 2 * c + (c * c) / 2;
    const head = (width: number) => 2 * width + width * 1000 + 1000;
    expect(all - shrunk - head(c / 2) + head(c)).toBe(7_978_856);
  });
  it("MobileNetV2", () => {
    const rows = [[1, 16, 1, 1], [6, 24, 2, 2], [6, 32, 3, 2], [6, 64, 4, 2], [6, 96, 3, 1], [6, 160, 3, 2], [6, 320, 1, 1]];
    const blocks = rows.flatMap(([t, c, n, s]) => Array.from({ length: n }, (_, i) => `inverted ${c} ${t} 3 ${i ? 1 : s}`)).join(" > ");
    expect(weights(`conv 32 s2 > batchnorm > relu > ${blocks} > conv 1280 1x1 > batchnorm > relu > globalavg`, 32 + 1280)).toBe(3_504_872);
  });
  it("EfficientNet-B0", () => {
    const rows = [[1, 3, 1, 16, 1], [6, 3, 2, 24, 2], [6, 5, 2, 40, 2], [6, 3, 2, 80, 3], [6, 5, 1, 112, 3], [6, 5, 2, 192, 4], [6, 3, 1, 320, 1]];
    const blocks = rows.flatMap(([t, k, s, c, n]) => Array.from({ length: n }, (_, i) => `mbconv ${c} ${t} ${k} ${i ? 1 : s}`)).join(" > ");
    expect(weights(`conv 32 s2 > batchnorm > silu > ${blocks} > conv 1280 1x1 > batchnorm > silu > globalavg`, 32 + 1280)).toBe(5_288_548);
  });
  it("MLP-Mixer B/16", () => expect(weights(`patches 16 768 > ${times(12, "mixer 384 3072")} > layernorm > globalavg`) - 769_000).toBe(59_111_472));
  it("Mamba 130M", () => {
    const write = (n: number) => analyze(buildChain(parseRecipe(`embed 768 > ${times(n, "mamba 2 16")}`).layers, { name: "t", data: { id: "text" } })).totalParams;
    const block = write(2) - write(1);
    const words = 50_280 * 768; // shared between reading and writing
    expect(words + 24 * block + 768).toBe(129_135_360);
  });
  it("Llama 3 8B, one layer", () => {
    const write = (n: number) => analyze(buildChain(parseRecipe(`embed 1024 > ${times(n, "rotary 16 4 > swiglu 3584")}`).layers, { name: "t", data: { id: "text" } })).totalParams;
    // At a quarter of the width: attention d² + d²/4·2 + d², gated layer 3·d·f, two norms.
    expect(write(2) - write(1)).toBe(2.5 * 1024 ** 2 + 3 * 1024 * 3584 + 2 * 1024);
  });
  it("RegNetY-400MF", () => {
    const plan = [[48, 1], [104, 3], [208, 6], [440, 6]];
    const body = plan.map(([f, n]) => Array.from({ length: n }, (_, i) => `regnet ${f} ${i ? 1 : 2} ${f / 8}`).join(" > ")).join(" > ");
    expect(weights(`conv 32 s2 > batchnorm > relu > ${body} > globalavg`, 32)).toBe(4_344_144);
  });
  it("ResNet-50 with CBAM", () => {
    // The paper counts 28.09 million.
    const plan = [[256, 3], [512, 4], [1024, 6], [2048, 3]] as const;
    const layers = parseRecipe(`${stem} > ${stages("bottleneck", plan.map(([f, n]) => [f, n]))} > globalavg`).layers.map((l) => (l.type === "ResidualBlock" ? { ...l, params: { ...l.params, cbam: true } } : l));
    const a = analyze(buildChain(layers, { name: "t", data: cleanData({ id: "images", size: 224, classNames: names }) }));
    expect((a.totalParams - 64) / 1e6).toBeCloseTo(28.09, 1);
  });
  it("EfficientNetV2-S", () => {
    const fused = [[24, 1, 2, 1], [48, 4, 4, 2], [64, 4, 4, 2]].flatMap(([f, e, n, s]) => Array.from({ length: n }, (_, i) => `fusedmbconv ${f} ${e} 3 ${i ? 1 : s}`));
    const slim = [[128, 4, 6, 2], [160, 6, 9, 1], [256, 6, 15, 2]].flatMap(([f, e, n, s]) => Array.from({ length: n }, (_, i) => `mbconv ${f} ${e} 3 ${i ? 1 : s}`));
    expect(weights(`conv 24 s2 > batchnorm > silu > ${[...fused, ...slim].join(" > ")} > conv 1280 1x1 > batchnorm > silu > globalavg`, 24 + 1280)).toBe(21_458_488);
  });
  it("GhostNet", () => {
    const rows = "3 16 16 0 1, 3 48 24 0 2, 3 72 24 0 1, 5 72 40 1 2, 5 120 40 1 1, 3 240 80 0 2, 3 200 80 0 1, 3 184 80 0 1, 3 184 80 0 1, 3 480 112 1 1, 3 672 112 1 1, 5 672 160 1 2, 5 960 160 0 1, 5 960 160 1 1, 5 960 160 0 1, 5 960 160 1 1";
    const body = rows.split(", ").map((r) => r.split(" ")).map(([k, inner, out, se, s]) => `${se === "1" ? "seghost" : "ghost"} ${out} ${inner} ${k} ${s}`).join(" > ");
    expect(weights(`conv 16 s2 > batchnorm > relu > ${body} > conv 960 1x1 > batchnorm > relu > globalavg > dense 1280 > relu`, 16 + 960)).toBe(5_182_508);
  });
  it("RepVGG-A0", () => {
    // Published after folding: every block becomes one 3×3 filter with a bias.
    const plan: Array<[number, number]> = [[48, 1], [48, 2], [96, 4], [192, 14], [1280, 1]];
    const body = plan.map(([f, n]) => Array.from({ length: n }, (_, i) => `repvgg ${f} ${i ? 1 : 2}`).join(" > ")).join(" > ");
    let [inputs, extra] = [3, 0];
    for (const [f, n] of plan) for (let i = 0; i < n; i++) [extra, inputs] = [extra + inputs * f + 3 * f + (i ? 2 * f : 0), f];
    expect(weights(`${body} > globalavg`, extra)).toBe(8_309_384);
  });
  it("FocalNet-T", () => {
    const plan = [[96, 2], [192, 2], [384, 6], [768, 2]];
    const body = plan.map(([f, n], i) => `conv ${f} ${i ? "2x2 s2" : "4x4 s4"} pad0 > ${times(n, "focal 2")}`).join(" > ");
    // The norms after each downsampling (and the last one) sit on channels, which our Layer Norm does after pooling.
    expect(weights(`${body} > globalavg > layernorm`) + 2 * (96 + 192 + 384 + 768)).toBe(28_427_116);
  });
  it("StarNet-S1", () => {
    const body = [[24, 2], [48, 2], [96, 8], [192, 3]].map(([f, n]) => `conv ${f} s2 > batchnorm > ${times(n, "star 4")}`).join(" > ");
    expect(weights(`conv 32 s2 > batchnorm > relu > ${body} > batchnorm > globalavg`) / 1e6).toBeCloseTo(2.9, 1);
  });
  const text = (recipe: string) => {
    const r = parseRecipe(recipe);
    expect(r.unknown).toEqual([]);
    return analyze(buildChain(r.layers, { name: "t", data: { id: "text" } })).totalParams;
  };
  /** What `block` adds at a width of `d`. */
  const block = (d: number, recipe: string) => text(`embed ${d} > ${recipe} > ${recipe}`) - text(`embed ${d} > ${recipe}`);
  /** The same for sizes beyond what the sliders reach. */
  const big = (d: number, type: LayerType, params: Params) => LAYERS[type].params([{ shape: [64, d] }], { ...LAYERS[type].defaults, ...params }, netContext(resolveData({ id: "text" })));
  it("Mamba-2 130M", () => expect(24 * big(768, "Mamba2", { heads: 24, state: 128 }) + 50_288 * 768 + 768).toBe(128_989_632));
  it("LFM2-350M", () => {
    // 10 short convolutions and 6 attention layers, each followed by a dense part; word table shared with the output.
    const dense = block(1024, "swiglu 4608");
    expect(10 * block(1024, "shortconv 3") + 6 * (block(1024, "qwenattention 16 8")) + 16 * dense + 65_536 * 1024 + 1024).toBe(354_483_968);
  });
  it("OLMo 2 7B", () => {
    // Off by the size of a few norms: the original evens out questions and keys before splitting them into heads.
    const layer = big(4096, "GroupedAttention", { heads: 32, groups: 32, level: true, after: true, before: false }) + big(4096, "FeedForward", { inner: 11008, style: "swiglu", after: true, before: false });
    expect((32 * layer + 2 * 100_352 * 4096 + 4096) / 1e9).toBeCloseTo(7.3, 1);
  });
  it("DeepSeek-V3", () => {
    const d = 7168;
    const look = big(d, "RotaryLatentAttention", { heads: 128, latent: 512, size: 128, turn: 64, query: 1536 });
    const experts = big(d, "MixtureOfExperts", { experts: 256, active: 8, inner: 2048, latent: 0 });
    const total = 61 * look + 3 * big(d, "FeedForward", { inner: 18_432, style: "swiglu" }) + 58 * experts + 2 * 129_280 * d + d;
    expect(total / 1e9).toBeCloseTo(671, 0);
  });
  it("Kimi K2", () => {
    const d = 7168;
    const look = big(d, "RotaryLatentAttention", { heads: 64, latent: 512, size: 128, turn: 64, query: 1536 });
    const experts = big(d, "MixtureOfExperts", { experts: 384, active: 8, inner: 2048, latent: 0 });
    expect((61 * look + big(d, "FeedForward", { inner: 18_432, style: "swiglu" }) + 60 * experts) / 1e12).toBeCloseTo(1.04, 1);
  });
  it("GLM-4.5", () => {
    // The head size is 128, so 96 heads are wider than the 5,120 numbers that come in. Its table counts everything but the word tables.
    const d = 5120;
    const look = 2 * 96 * 128 * d + 2 * 8 * 128 * d;
    const experts = big(d, "MixtureOfExperts", { experts: 160, active: 8, inner: 1536, latent: 0 });
    expect((92 * look + 3 * big(d, "FeedForward", { inner: 12_288, style: "swiglu" }) + 90 * experts) / 1e9).toBeCloseTo(355, -1);
  });
  it("GLM-130B", () => expect(Math.round((big(12_288, "DeepNormStack", { layers: 70, heads: 96, inner: 32_768 }) + 150_528 * 12_288) / 1e10)).toBe(13));
  it("Res2Net-50", () => expect(weights(`${stem} > ${stages("res2net", [[256, 3], [512, 4], [1024, 6], [2048, 3]])} > globalavg`, 64) / 1e6).toBeCloseTo(25.7, 1));
  it("SKNet-50", () => {
    const body = [[256, 3], [512, 4], [1024, 6], [2048, 3]].map(([f, n], i) => Array.from({ length: n }, (_, j) => `sknet ${f} ${i && !j ? 2 : 1} 32`).join(" > ")).join(" > ");
    expect(weights(`${stem} > ${body} > globalavg`, 64) / 1e6).toBeCloseTo(27.5, 1);
  });
  it("ECA-Net-50", () => {
    // The paper counts about 80 weights on top of ResNet-50.
    const extra = weights(`${stem} > ${stages("ecabottleneck", [[256, 3], [512, 4], [1024, 6], [2048, 3]])} > globalavg`, 64) - 25_557_032;
    expect(extra).toBe(3 * 5 + 4 * 5 + 6 * 5 + 3 * 7);
  });
  it("RepLKNet-31B", () => {
    const norm = "batchnorm > relu";
    const down = (f: number) => `conv ${f} 1x1 > ${norm} > conv ${f} s2 g${f} > ${norm}`;
    const body = [[128, 2, 31], [256, 2, 29], [512, 18, 27], [1024, 2, 13]].map(([f, n, k], i) => `${i ? `${down(f)} > ` : ""}${times(n, `replk ${k}`)}`).join(" > ");
    expect(weights(`conv 128 s2 > ${norm} > conv 128 g128 > ${norm} > ${down(128)} > ${body} > batchnorm > globalavg`, 4096) / 1e6).toBeCloseTo(79.86, 1);
  });
  it("VAN-B0", () => {
    const body = [[32, 3, 8], [64, 3, 8], [160, 5, 4], [256, 2, 4]].map(([f, n, r], i) => `conv ${f} ${i ? "3x3 s2" : "7x7 s4"} > batchnorm > ${times(n, `van ${r}`)}`).join(" > ");
    expect(weights(`${body} > globalavg > layernorm`) / 1e6).toBeCloseTo(4.1, 1);
  });
  it("InceptionNeXt-T", () => {
    const body = [[96, 3, 4], [192, 3, 4], [384, 9, 4], [768, 3, 3]].map(([f, n, r], i) => `${i ? `batchnorm > conv ${f} 2x2 s2 pad0` : "conv 96 4x4 s4 pad0 > batchnorm"} > ${times(n, `inceptionnext 11 ${r}`)}`).join(" > ");
    expect(weights(`${body} > globalavg > dense 2304 > gelu > layernorm`) / 1e6).toBeCloseTo(28, 0);
  });
  it("MobileNetV4 small", () => {
    const body = ["96 3 5 5 2", ...Array(4).fill("96 2 0 3"), "96 4 3 0", "128 6 3 3 2", "128 4 5 5", "128 4 0 5", "128 3 0 5", "128 4 0 3", "128 4 0 3"].map((b) => `universal ${b}`).join(" > ");
    const conv = (text: string) => `conv ${text} > batchnorm > relu`;
    expect(weights(`${conv("32 s2")} > ${conv("32 s2")} > ${conv("32 1x1")} > ${conv("96 s2")} > ${conv("64 1x1")} > ${body} > ${conv("960 1x1")} > globalavg > dense 1280 > batchnorm`) / 1e6).toBeCloseTo(3.8, 1);
  });
  /** The same for a layer that works on feature maps. */
  const onMaps = (c: number, type: LayerType, params: Params) => LAYERS[type].params([{ shape: [c, 64, 64] }], { ...LAYERS[type].defaults, ...params }, netContext(resolveData({ id: "cifar10" })));
  it("SegFormer MiT-B1, the part that sees", () => {
    const body = "segformer 64 1 8 2 4 7 > segformer 128 2 4 2 2 3 > segformer 320 5 2 2 2 3 > segformer 512 8 1 2 2 3";
    // The paper gives 13.1 million, cut off after one digit.
    expect(Math.floor((weights(`${body} > globalavg`) - 513_000) / 1e5) / 10).toBe(13.1);
  });
  it("Perceiver", () => {
    // The first reading has its own weights. Pixels come with 258 numbers that describe their place.
    const reader = (layers: number) => LAYERS.LatentReader.params([{ shape: [50_176, 261] }], { latents: 512, dim: 1024, heads: 8, layers, rounds: 8 }, netContext(resolveData({ id: "cifar10" })));
    const read = reader(1) - (reader(2) - reader(1)) - 512 * 1024;
    expect((reader(6) + read + 2 * 1024 + 1_025_000) / 1e6).toBeCloseTo(44.9, 1);
  });
  it("CaiT-XXS-24", () => expect(weights(`patches 16 192 > learnedpos > ${times(24, "talkingheads 4 768")} > classattention 2 4 768 > layernorm`)).toBe(11_956_264));
  it("MobileViT-XXS", () => {
    const start = "conv 16 s2 > batchnorm > silu > siluinverted 16 2 3 1 > siluinverted 24 2 3 2 > siluinverted 24 2 3 1 > siluinverted 24 2 3 1";
    const rest = "siluinverted 48 2 3 2 > mobilevit 64 4 128 2 > siluinverted 64 2 3 2 > mobilevit 80 4 160 4 > siluinverted 80 2 3 2 > mobilevit 96 4 192 3";
    expect(weights(`${start} > ${rest} > conv 320 1x1 > batchnorm > silu > globalavg`, 16 + 320)).toBe(1_272_024);
  });
  it("RCAN ×4, given as 16 million", () => {
    const conv = (i: number, o: number) => 9 * i * o + o;
    const body = 10 * onMaps(64, "ResidualGroup", { blocks: 20, ratio: 16 });
    expect((body + conv(3, 64) + conv(64, 64) + 2 * conv(64, 256) + conv(64, 3)) / 1e6).toBeCloseTo(15.6, 1);
  });
  it("Restormer", () => {
    const blocks = [[48, 1, 4], [96, 2, 6], [192, 4, 6], [384, 8, 8], [192, 4, 6], [96, 2, 6], [96, 1, 4], [96, 1, 4]];
    const body = blocks.reduce((sum, [d, heads, layers]) => sum + onMaps(d, "RestormerBlock", { heads, layers }), 0);
    // Filters that change the size: half the channels on the way down, twice as many on the way up.
    const sizes = 9 * [48, 96, 192].reduce((sum, d) => sum + (d * d) / 2, 0) + 9 * [96, 192, 384].reduce((sum, d) => sum + 2 * d * d, 0);
    expect((body + sizes + 384 * 192 + 192 * 96 + 9 * 3 * 48 + 9 * 96 * 3) / 1e6).toBeCloseTo(26.13, 2);
  });
  it("BLOOM 560M", () => {
    const layer = big(1024, "AlibiAttention", { heads: 16 }) + big(1024, "FeedForward", { inner: 4096 });
    expect(24 * layer + 250_880 * 1024 + 2 * 2 * 1024).toBe(559_214_592);
  });
  it("ALBERT base", () => {
    // Narrow word, place and sentence tables, a norm, the widening layer and a last dense layer.
    const table = (30_000 + 512 + 2 + 2) * 128;
    expect(big(768, "SharedEncoder", { rounds: 12, heads: 12, inner: 3072 }) + table + 129 * 768 + 769 * 768).toBe(11_683_584);
  });
  it("nGPT 0.5B", () => {
    // Two word tables, and a learned scale for every word piece.
    const layer = big(1024, "SphereAttention", { heads: 16 }) + big(1024, "SphereFeedForward", { inner: 4096 });
    expect((24 * layer + 2 * 32_000 * 1024 + 32_000) / 1e8).toBeCloseTo(4.684, 2);
  });
  it("SmolLM3 3B", () => {
    const layer = big(2048, "GroupedAttention", { heads: 16, groups: 4 }) + big(2048, "FeedForward", { inner: 11_008, style: "swiglu" });
    expect(36 * layer + 128_256 * 2048 + 2048).toBe(3_075_098_624);
  });
  it("RWKV-4 169M", () => {
    // Reading and writing tables, a norm after reading and one before writing. 169 million is how the model is named.
    const total = 12 * big(768, "RWKV4Block", { inner: 3072 }) + 2 * 50_277 * 768 + 4 * 768;
    expect(total / 1e6).toBeCloseTo(169.3, 1);
  });
  it("CapsNet", () => {
    // 6.8 million in the paper, without the part that redraws the digit.
    const total = analyze(buildChain(parseRecipe("conv 256 9x9 pad0 > relu > conv 256 9x9 s2 pad0 > capsules 10 16 8 3").layers, { name: "t", data: cleanData({ id: "digits" }) }));
    expect(total.info.get("output")!.ins.length).toBe(1);
    const reader = 16 * 10 + 10;
    expect(Math.abs(total.totalParams - reader) / 1e6).toBeCloseTo(6.8, 1);
  });
  const plain = (rows: number[][]) => rows.reduce((sum, [i, o, k]) => sum + i * o * k * k + 2 * o, 0);
  it("HRNet-W32 for poses", async () => {
    const { enterParams, exchangeParams } = await import("@/core/classics");
    const start = plain([[3, 64, 3], [64, 64, 3], [64, 64, 1], [64, 64, 3], [64, 256, 1], [64, 256, 1]]) + 3 * plain([[256, 64, 1], [64, 64, 3], [64, 256, 1]]);
    const body = enterParams(256, 32, 4) + exchangeParams(32, 2, 4) + 4 * exchangeParams(32, 3, 4) + 2 * exchangeParams(32, 4, 4) + exchangeParams(32, 4, 4, 1);
    expect((start + body + 17 * 33) / 1e6).toBeCloseTo(28.5, 1);
  });
  it("NFNet-F0", () => {
    const at = (d: number, type: LayerType, params: Params) => LAYERS[type].params([{ shape: [d, 56, 56] }], { ...LAYERS[type].defaults, ...params }, netContext(resolveData({ id: "cifar10" })));
    const body = [[128, 256, 1, 1], [256, 512, 2, 2], [512, 1536, 6, 2], [1536, 1536, 3, 2]].reduce((sum, [d, filters, layers, stride]) => sum + at(d, "NormFreeStage", { filters, layers, stride, share: 128 }), 0);
    expect((plain([[3, 16, 3], [16, 32, 3], [32, 64, 3], [64, 128, 3], [1536, 3072, 1]]) + body + 3073 * 1000) / 1e6).toBeCloseTo(71.49, 2);
  });
  it("UniRepLKNet-T, with its filters merged", () => {
    const at = (d: number, kernel: string) => LAYERS.UniRepLKBlock.params([{ shape: [d, 56, 56] }], { kernel }, netContext(resolveData({ id: "cifar10" }))) - (kernel === "13" ? d * (25 + 49 + 27) + 12 * d : 0);
    const body = 3 * at(80, "3") + 3 * at(160, "13") + 9 * at(320, "13") + 9 * at(320, "3") + 3 * at(640, "13");
    const between = plain([[3, 40, 3], [40, 80, 3], [80, 160, 3], [160, 320, 3], [320, 640, 3]]);
    expect(Math.abs((body + between + 641_000) / 1e6 - 31)).toBeLessThan(0.2);
  });
  it("MobileNetV1", () => {
    const units = [[64, 1], [128, 2], [128, 1], [256, 2], [256, 1], [512, 2], [512, 1], [512, 1], [512, 1], [512, 1], [512, 1], [1024, 2], [1024, 1]].map(([f, s]) => `separableunit ${f} ${s}`).join(" > ");
    expect(weights(`conv 32 s2 > batchnorm > relu > ${units} > globalavg`, 32)).toBe(4_231_976);
  });
  it("MobileOne-S1", () => {
    const units = [[96, 2], [192, 8], [512, 10], [1280, 1]].flatMap(([f, count]) => Array.from({ length: count }, (_, i) => `mobileone ${f} 1 ${i ? 1 : 2}`)).join(" > ");
    expect(weights(`repvgg 64 2 > ${units} > globalavg`) / 1e6).toBeCloseTo(4.8, 1);
  });
  it("FasterNet-T0", () => {
    const body = [[40, 1], [80, 2], [160, 8], [320, 2]].map(([f, count], i) => `conv ${f} ${i ? "2x2 s2" : "4x4 s4"} pad0 > batchnorm > ${times(count, "partialconv 4 2")}`).join(" > ");
    expect(weights(`${body} > globalavg > dense 1280 > gelu`, 40 + 80 + 160 + 320 + 1280) / 1e6).toBeCloseTo(3.9, 1);
  });
  it("RepViT-M0.9", () => {
    const stage = (f: number, count: number, down: boolean) => [...(down ? [`repvit ${f} 2`] : []), ...Array.from({ length: count }, (_, i) => `${i % 2 || i === 14 ? "" : "squeeze"}repvit ${f}`)].join(" > ");
    const body = [stage(48, 3, false), stage(96, 3, true), stage(192, 15, true), stage(384, 2, true)].join(" > ");
    expect(weights(`conv 24 s2 > batchnorm > gelu > conv 48 s2 > batchnorm > ${body} > globalavg > batchnorm`, 24 + 48) / 1e6).toBeCloseTo(5.1, 1);
  });
  it("DeepLabV3 on ResNet-50", () => {
    // Published with a second helper answer (1024 > 256 > 21) and 21 kinds of objects.
    const conv = (i: number, o: number, k: number) => i * o * k * k + 2 * o;
    const answer = 256 * 21 + 21;
    const scales = LAYERS.AtrousPyramid.params([{ shape: [2048, 28, 28] }], { filters: 256, gap: 12, light: false }, netContext(resolveData({ id: "cifar10" })));
    expect(25_557_032 - (2048 * 1000 + 1000) + scales + conv(256, 256, 3) + answer + conv(1024, 256, 3) + answer).toBe(42_004_074);
  });
  it("U²-Net", () => {
    const u = (i: number, inner: number, filters: number, levels: number) => LAYERS.NestedUBlock.params([{ shape: [i, 320, 320] }], { filters, inner, levels, gaps: false }, netContext(resolveData({ id: "cifar10" })));
    const count = (rows: number[][], sides: number[]) => rows.reduce((sum, [i, m, o, l]) => sum + u(i, m, o, l), 0) + sides.reduce((sum, c) => sum + 9 * c + 1, 0) + 7;
    const full = count([[3, 32, 64, 7], [64, 32, 128, 6], [128, 64, 256, 5], [256, 128, 512, 4], [512, 256, 512, 4], [512, 256, 512, 4], [1024, 256, 512, 4], [1024, 128, 256, 4], [512, 64, 128, 5], [256, 32, 64, 6], [128, 16, 64, 7]], [64, 64, 128, 256, 512, 512]);
    const small = count([[3, 7], [64, 6], [64, 5], [64, 4], [64, 4], [64, 4], [128, 4], [128, 4], [128, 5], [128, 6], [128, 7]].map(([i, l]) => [i, 16, 64, l]), Array(6).fill(64));
    // The files of 176.3 and 4.7 MB hold four bytes per weight, plus some bookkeeping.
    expect(full / 1e6).toBeCloseTo(44.0, 1);
    expect(small / 1e6).toBeCloseTo(1.13, 1);
  });
  it("SegNeXt-T, the part that reads the picture", () => {
    const body = [[32, 3, 8], [64, 3, 8], [160, 5, 4], [256, 2, 4]].map(([f, n, r], i) => `${i ? `conv ${f} s2` : "conv 16 s2 > batchnorm > gelu > conv 32 s2"} > batchnorm > ${times(n, `segnext ${r}`)}`).join(" > ");
    expect(weights(`${body} > globalavg > layernorm`) / 1e6).toBeCloseTo(4.2, 1);
  });
  describe("detectors, block by block", () => {
    const at = (type: LayerType, i: number, params: Params) => LAYERS[type].params([{ shape: [i, 64, 64] }], { ...LAYERS[type].defaults, ...params }, netContext(resolveData({ id: "shapes" })));
    const conv = (i: number, filters: number, k = 1) => at("ConvBlock", i, { filters, kernel: String(k) });
    const plain = (i: number, o: number) => i * o + o;
    it("YOLOX-S", () => {
      const csp = (i: number, filters: number, depth = 1) => at("CrossStageBlock", i, { filters, depth });
      const body = conv(12, 32, 3) + conv(32, 64, 3) + csp(64, 64) + conv(64, 128, 3) + csp(128, 128, 3) + conv(128, 256, 3) + csp(256, 256, 3) + conv(256, 512, 3) + at("PyramidPool", 512, {}) + csp(512, 512);
      const neck = conv(512, 256) + csp(512, 256) + conv(256, 128) + csp(256, 128) + conv(128, 128, 3) + csp(256, 256) + conv(256, 256, 3) + csp(512, 512);
      const heads = [128, 256, 512].reduce((sum, i) => sum + at("DecoupledHead", i, { filters: 128 }) + plain(128, 85), 0);
      expect((body + neck + heads) / 1e6).toBeCloseTo(9.0, 1);
    });
    it("YOLOv7", () => {
      const elan = (i: number, filters: number, inner: number, style = "backbone") => at("ELANBlock", i, { filters, inner, style });
      const down = (i: number, filters: number) => at("TwoWayDown", i, { filters, style: "full" });
      const body = conv(3, 32, 3) + conv(32, 64, 3) + conv(64, 64, 3) + conv(64, 128, 3) + elan(128, 256, 64) + down(256, 256) + elan(256, 512, 128) + down(512, 512) + elan(512, 1024, 256) + down(1024, 1024) + elan(1024, 1024, 256);
      const pool = 3 * conv(1024, 512) + 2 * conv(512, 512, 3) + conv(512, 512) + conv(2048, 512);
      const neck = conv(512, 256) + conv(1024, 256) + elan(512, 256, 256, "neck") + conv(256, 128) + conv(512, 128) + elan(256, 128, 128, "neck") + down(128, 256) + elan(512, 256, 256, "neck") + down(256, 512) + elan(1024, 512, 512, "neck");
      // While training, the last convolutions have a 1×1 one alongside, and the outputs two small lists of numbers.
      const heads = [128, 256, 512].reduce((sum, i) => sum + conv(i, 2 * i, 3) + conv(i, 2 * i) + plain(2 * i, 255) + 2 * i + 255, 0);
      expect(body + pool + neck + heads).toBe(37_622_682);
    });
    it("YOLOv9-C", () => {
      const gelan = (i: number, filters: number, inner: number) => at("GELANBlock", i, { filters, inner });
      const down = (d: number) => at("TwoWayDown", d, { filters: d, style: "split" });
      const body = conv(3, 64, 3) + conv(64, 128, 3) + gelan(128, 256, 128) + down(256) + gelan(256, 512, 256) + down(512) + gelan(512, 512, 512) + down(512) + gelan(512, 512, 512) + at("PyramidPool", 512, {});
      const neck = gelan(1024, 512, 512) + gelan(1024, 256, 256) + down(256) + gelan(768, 512, 512) + down(512) + gelan(1024, 512, 512);
      const heads = [256, 512, 512].reduce((sum, i) => sum + conv(i, 64, 3) + conv(64, 64, 3) + plain(64, 64) + conv(i, 256, 3) + conv(256, 256, 3) + plain(256, 80), 16);
      expect(body + neck + heads).toBe(25_590_912);
    });
    it("YOLOv10-N", () => {
      const csp = (i: number, filters: number, depth = 1) => at("CSPBlock", i, { filters, depth });
      const down = (i: number, filters: number) => at("SeparateDown", i, { filters });
      const body = conv(3, 16, 3) + conv(16, 32, 3) + csp(32, 32) + conv(32, 64, 3) + csp(64, 64, 2) + down(64, 128) + csp(128, 128, 2) + down(128, 256) + csp(256, 256) + at("PyramidPool", 256, {}) + at("AttentionCSP", 256, { depth: 1 });
      const neck = csp(384, 128) + csp(192, 64) + conv(64, 64, 3) + csp(192, 128) + down(128, 128) + at("InvertedCSP", 384, { filters: 256 });
      const each = (d: number) => 11 * d; // a 3×3 filter per channel and its norm
      const heads = [64, 128, 256].reduce((sum, i) => sum + conv(i, 64, 3) + conv(64, 64, 3) + plain(64, 64) + each(i) + conv(i, 80) + each(80) + conv(80, 80) + plain(80, 80), 16);
      expect((body + neck + heads) / 1e6).toBeCloseTo(2.3, 1);
    });
  });
  it("U-ViT-S/2 for CIFAR-10", () => {
    const d = 512;
    const layers = LAYERS.LongSkipTransformer.params([{ shape: [257, d] }], { layers: 13, heads: 8, inner: 4 * d, far: true }, netContext(resolveData({ id: "cifar10" })));
    expect((layers + (12 * d + d) + 257 * d + 2 * d + (12 * d + 12) + 84) / 1e6).toBeCloseTo(44.26, 2); // the paper says 44M
  });
  it("Masked Autoencoder, ViT-B encoder", () => {
    const [d, size] = [768, 512];
    const layers = LAYERS.MaskedEncoder.params([{ shape: [197, d] }], { layers: 12, heads: 12, inner: 4 * d, hide: 0.75, size }, netContext(resolveData({ id: "cifar10" })));
    // Without the step to the second half; with tiles, positions, class token and a classifier it is ViT-B/16.
    expect(layers - (d * size + size) - size + (768 * d + d) + 197 * d + d + 1000 * d + 1000).toBe(86_567_656);
  });
  it("DDPM for CIFAR-10", () => {
    const c = 128;
    const conv = (i: number, o: number) => 9 * i * o + o;
    // The amount of noise enters every block through a dense layer, which our block leaves out.
    const made = (i: number, o: number, look = false) => LAYERS.DiffusionBlock.params([{ shape: [i, 8, 8] }], { filters: o, groups: 32, look }, netContext(resolveData({ id: "cifar10" }))) + 512 * o + o;
    const down = made(c, c) * 2 + conv(c, c) + made(c, 256, true) + made(256, 256, true) + conv(256, 256) + 2 * made(256, 256) + conv(256, 256) + 2 * made(256, 256);
    const up = 3 * made(512, 256) + conv(256, 256) + 3 * made(512, 256) + conv(256, 256) + 2 * made(512, 256, true) + made(384, 256, true) + conv(256, 256) + made(384, c) + 2 * made(256, c);
    const total = conv(3, c) + (c * 512 + 512) + (512 * 512 + 512) + down + made(256, 256, true) + made(256, 256) + up + 2 * c + conv(c, 3);
    expect(total / 1e6).toBeCloseTo(35.7, 1);
  });
  it("PVT-Tiny", () => expect(weights("pvt 64 1 8 2 4 8 > pvt 128 2 4 2 2 8 > pvt 320 5 2 2 2 4 > pvt 512 8 1 2 2 4 > globalavg > layernorm") / 1e6).toBeCloseTo(13.2, 1));
  it("CvT-13", () => expect(weights("cvt 64 1 1 4 7 > cvt 192 3 2 2 3 > cvt 384 6 10 2 3 > globalavg > layernorm") / 1e6).toBeCloseTo(20.0, 1));
  it("CSWin-S", () => {
    // The table gives 35 million, without a digit after the point.
    // A stage here has at most 24 layers and the original has one with 32, so the last eight are added by hand.
    const deep = (layers: number) => weights(`cswin 64 1 1 2 4 7 > cswin 128 2 2 4 2 3 > cswin 256 4 7 ${layers} 2 3 > cswin 512 8 7 2 2 3 > globalavg > layernorm`);
    expect(Math.round((deep(24) + 8 * (deep(24) - deep(23))) / 1e6)).toBe(35);
  });
  it("DaViT-Tiny", () => {
    // The original puts the norm before each later shrinking step, where there are fewer channels.
    const norms = 2 * (192 + 384 + 768) - 2 * (96 + 192 + 384);
    expect(weights("davit 96 3 7 1 4 7 > davit 192 6 7 1 2 2 > davit 384 12 7 3 2 2 > davit 768 24 7 1 2 2 > globalavg > layernorm") - norms).toBe(28_360_168);
  });
  it("BoTNet-50, given as 20.8 million", () => {
    const body = `${stages("bottleneck", [[256, 3], [512, 4], [1024, 6]])} > botnet 2048 2 > botnet 2048 > botnet 2048`;
    expect(Math.abs(weights(`${stem} > ${body} > globalavg`, 64) / 1e6 - 20.8)).toBeLessThan(0.06);
  });
  it("CCT-2/3×2, given as 0.28 million", () => {
    const total = analyze(buildChain(parseRecipe("convtokens 128 2 > learnedpos > transformer 2 2 128 > layernorm > sequencepool").layers, { name: "t", data: { id: "cifar10" } })).totalParams;
    // The original leaves out the bias where attention makes questions, keys and values.
    expect(total - 2 * 3 * 128).toBe(283_723);
  });
  it("UniFormer-S, given as 22 million", () => {
    const rows: Array<[number, number, string, number]> = [[64, 3, "near", 1], [128, 4, "near", 1], [320, 8, "far", 5], [512, 3, "far", 8]];
    const body = rows.reduce((sum, [d, blocks, look, heads]) => sum + blocks * onMaps(d, "UniFormerBlock", { look, heads }), 0);
    const shrink = [[3 * 16, 64], [64 * 4, 128], [128 * 4, 320], [320 * 4, 512]].reduce((sum, [i, o]) => sum + i * o + 3 * o, 0);
    expect(Math.round((body + shrink + 2 * 512 + 513 * 1000) / 1e6)).toBe(22);
  });
  it("EfficientViT-B1", () => {
    const body = 3 * onMaps(128, "MultiScaleLinearBlock", { heads: 8 }) + 4 * onMaps(256, "MultiScaleLinearBlock", { heads: 16 });
    // First filters, blocks without attention, and the wide last layers, which need no attention.
    const rest = 464 + 464 + 3968 + 9920 + 14_080 + 2 * 36_224 + 52_224 + 202_752;
    const end = 256 * 1536 + 2 * 1536 + 1536 * 1600 + 2 * 1600 + 1601 * 1000;
    expect((body + rest + end) / 1e6).toBeCloseTo(9.1, 1);
  });
  it("ResNeSt-50", () => {
    const start = "conv 32 s2 > batchnorm > relu > conv 32 > batchnorm > relu > conv 64 > batchnorm > relu > pool 3 s2";
    expect(weights(`${start} > ${stages("resnest", [[256, 3], [512, 4], [1024, 6], [2048, 3]])} > globalavg`, 128) / 1e6).toBeCloseTo(27.48, 2);
  });
  it("RedNet-50", () => {
    const start = "conv 32 s2 > batchnorm > relu > involution 3 16 > batchnorm > relu > conv 64 > batchnorm > relu > pool 3 s2";
    expect(weights(`${start} > ${stages("rednet", [[256, 3], [512, 4], [1024, 6], [2048, 3]])} > globalavg`, 96) / 1e6).toBeCloseTo(15.54, 2);
  });
  it("ResNet-18 with ODConv, one and four sets", () => {
    const body = (banks: number) => [64, 64, 128, 128, 256, 256, 512, 512].map((f, i) => `odconv ${f} ${i && i % 2 === 0 ? 2 : 1} ${banks}`).join(" > ");
    expect(weights(`${stem} > ${body(1)} > globalavg`, 64) / 1e6).toBeCloseTo(11.94, 2);
    expect(weights(`${stem} > ${body(4)} > globalavg`, 64) / 1e6).toBeCloseTo(44.9, 2);
  });
  it("InternImage-T", () => {
    const plan = [[64, 4], [128, 4], [256, 18], [512, 4]];
    const body = plan.reduce((sum, [d, count]) => sum + count * LAYERS.DeformableBlock.params([{ shape: [d, 14, 14] }], { groups: d / 16, ratio: 4 }, netContext(resolveData({ id: "cifar10" }))), 0);
    const between = [64, 128, 256].reduce((sum, d) => sum + 18 * d * d + 4 * d, 0) + 2 * (64 + 128 + 256 + 512);
    const start = 9 * 3 * 32 + 32 + 64 + 9 * 32 * 64 + 64 + 128;
    const end = 512 * 768 + 2 * 768 + 769_000;
    expect((start + body + between + end) / 1e6).toBeCloseTo(29.9, 1);
  });
  it("ResMLP-S12", () => expect(weights(`patches 16 384 > ${times(12, "resmlp 4")} > layernorm > globalavg`) / 1e6).toBeCloseTo(15.4, 1));
  it("GFNet-XS", () => {
    const block = LAYERS.GlobalFilterBlock.params([{ shape: [384, 14, 14] }], { ratio: 4 }, netContext(resolveData({ id: "cifar10" })));
    const tiles = 16 * 16 * 3 * 384 + 384;
    expect((tiles + 14 * 14 * 384 + 12 * block + 2 * 384 + 385_000) / 1e6).toBeCloseTo(16, 0);
  });
  it("S2-MLP wide, without the last layer", () => {
    expect((16 * 16 * 3 * 768 + 3 * 768 + 12 * onMaps(768, "SpatialShiftBlock", { ratio: 4 })) / 1e6).toBeCloseTo(71, 0);
  });
  it("HorNet-T 7x7", () => {
    const stages = [[64, 2, 2], [128, 3, 3], [256, 18, 4], [512, 2, 5]];
    const body = stages.reduce((sum, [d, blocks, order]) => sum + blocks * onMaps(d, "RecursiveGateBlock", { order, kernel: "7" }), 0);
    const down = [64, 128, 256].reduce((sum, d) => sum + 2 * d + 4 * d * 2 * d + 2 * d, 0);
    expect((4 * 4 * 3 * 64 + 3 * 64 + body + down + 1024 + 513_000) / 1e6).toBeCloseTo(22, 0);
  });
  it("Whisper tiny, the half that listens and the whole", () => {
    const d = 384;
    const front = 3 * 80 * d + d + 3 * d * d + d;
    const listens = front + big(d, "WhisperEncoder", { layers: 4, heads: 6 }) + 2 * d;
    expect(listens).toBe(7_632_384);
    // The writing half has the same layers, plus attention to what was heard, a word table and places.
    const look = 4 * d * d + 3 * d + 2 * d;
    expect(listens + big(d, "WhisperEncoder", { layers: 4, heads: 6 }) + 4 * look + 51_865 * d + 448 * d + 2 * d).toBe(37_184_640);
  });
  it("ECAPA-TDNN in both sizes", () => {
    const total = (c: number) => {
      const front = 80 * 5 * c + c + 2 * c;
      const blocks = 3 * big(c, "SpeakerBlock", { groups: 8, kernel: 3, squeeze: 128 });
      const end = 3 * c * 1536 + 1536 + big(1536, "StatisticsPooling", { size: 128 }) + 2 * 3072 + 3072 * 192 + 192 + 2 * 192;
      return (front + blocks + end) / 1e6;
    };
    expect(total(512)).toBeCloseTo(6.2, 1);
    expect(total(1024)).toBeCloseTo(14.7, 1);
  });
  it("xLSTM 7B", () => {
    const layer = LAYERS.HeadwiseLSTM.params([{ shape: [64, 4096] }], { heads: 8, skip: true }, netContext(resolveData({ id: "text" }))) + 3 * 4096 * 10_944 + 4096;
    expect(32 * layer + 2 * 50_304 * 4096 + 4096).toBe(6_865_424_896);
  });
  it("SRU++ on enwik8", () => {
    // Ten layers and 205 signs, read and written with separate tables. The paper gives whole millions.
    const layer = (d: number, inner: number, attend = true) => LAYERS.AttentiveSRU.params([{ shape: [64, d] }], { inner, attend }, netContext(resolveData({ id: "text" })));
    const total = (d: number, inner: number, looks = 10) => Math.round((looks * layer(d, inner) + (10 - looks) * layer(d, inner, false) + 2 * 205 * d) / 1e6);
    expect([total(3072, 768), total(3072, 768, 2), total(4096, 1024), total(6016, 752)]).toEqual([108, 98, 191, 195]);
  });
  it("DeBERTa base", () => expect(big(768, "DisentangledEncoder", { layers: 12, heads: 12, inner: 3072, reach: 512 }) / 1e6).toBeCloseTo(100, 1));
  it("ModernBERT base", () => {
    // 22 layers, the word table, and a norm before and after. The first layer goes without its first norm.
    const all = 22 * big(768, "ModernBertLayer", { heads: 12, inner: 1152 }) - 768 + 50_368 * 768 + 2 * 768;
    expect(Math.round(all / 1e6)).toBe(149);
  });
  it("PaLM 8B and 62B", () => {
    // One word table of 256 thousand rows, used for reading and writing, and a last norm.
    const total = (d: number, heads: number, layers: number) => layers * big(d, "PalmBlock", { heads, inner: 4 * d }) + 256_000 * d + d;
    expect(total(4096, 16, 32) / 1e9).toBeCloseTo(8.63, 2);
    expect(total(8192, 32, 64) / 1e9).toBeCloseTo(62.5, 2);
  });
  it("Gemma 2 2B, 9B and 27B", () => {
    // Without the word table, as the report counts them.
    const total = (d: number, heads: number, groups: number, size: number, inner: number, layers: number) => layers * (big(d, "CappedAttention", { heads, groups, size }) + big(d, "FeedForward", { inner, style: "geglu", after: true })) + d;
    expect(total(2304, 8, 4, 256, 9216, 26)).toBe(2_024_517_888);
    expect(total(3584, 16, 8, 256, 14_336, 42)).toBe(8_324_201_984);
    expect(total(4608, 32, 16, 128, 36_864, 46)).toBe(26_047_480_320);
  });
  it("OLMoE 1B-7B", () => {
    const layer = big(2048, "GroupedAttention", { heads: 16, groups: 16, level: true }) + big(2048, "MixtureOfExperts", { experts: 64, active: 8, inner: 1024, latent: 0, style: "swiglu", shared: false });
    expect((16 * layer + 2 * 50_304 * 2048 + 2048) / 1e9).toBeCloseTo(6.9, 1);
  });
  it("Step-3", () => {
    // The language part. All layers but the first four and the last have experts: 48, plus one shared.
    const d = 7168;
    const look = big(d, "SharedKeyAttention", { heads: 64, size: 256, query: 2048 });
    const experts = big(d, "MixtureOfExperts", { experts: 48, active: 3, inner: 5120, latent: 0 });
    const total = 61 * look + 5 * big(d, "FeedForward", { inner: 18_432, style: "swiglu" }) + 56 * experts + 2 * 128_815 * d + d;
    expect(total / 1e9).toBeCloseTo(316, 0);
  });
  it("Trinity Large", () => {
    // 48 heads of 128 numbers are twice as wide as what comes in, so attention is counted by hand.
    const d = 3072;
    const look = 3 * d * 48 * 128 + 2 * d * 8 * 128 + 2 * 128 + 2 * d;
    const experts = big(d, "SigmoidExperts", { experts: 256, active: 4, inner: 3072, even: true, after: true });
    const total = 60 * look + 6 * big(d, "FeedForward", { inner: 12_288, style: "swiglu", after: true }) + 54 * experts + 2 * 200_192 * d + d;
    expect(Math.round(total / 1e10)).toBe(40);
  });
  it("Transformer-XL on enwik8", () => {
    // 41 and 277 million in the paper. The letter table is shared with the output, the two leanings between the layers.
    const model = (d: number, heads: number, inner: number, layers: number) => layers * (big(d, "TransformerXLBlock", { heads, inner }) - 2 * d) + 2 * d + 205 * d;
    expect(Math.round(model(512, 8, 2048, 12) / 1e6)).toBe(41);
    expect(Math.round(model(1024, 8, 3072, 24) / 1e6)).toBe(277);
  });
  it("RWKV-6 1.6B", () => {
    const layer = big(2048, "FinchBlock", { heads: 32, inner: 7168, rank: 32 });
    // Word tables for reading and writing, and a norm before and after the blocks.
    expect((24 * layer + 2 * 65_536 * 2048 + 4 * 2048) / 1e9).toBeCloseTo(1.6, 2);
  });
  it("Mega on enwik8, 39M", () => {
    const layer = big(512, "MegaBlock", { inner: 1024, size: 128, waves: 16 }) + big(512, "FeedForward", { inner: 1024 });
    expect((12 * layer) / 1e6).toBeCloseTo(39, 0);
  });
  it("FT-Transformer, default blocks", () => {
    // Counted from the default settings of the official code: 3 blocks, width 192, inner size 256.
    const total = analyze(buildChain(parseRecipe("flatten > featuretokens 192 > columntransformer 3 8 256 > laststep").layers, { name: "t", data: { id: "waves" } })).totalParams;
    const one = 4 * (192 * 192 + 192) + (192 * 512 + 512) + (256 * 192 + 192) + 4 * 192;
    expect(total - (2 * 48 + 1) * 192 - (192 * 4 + 4)).toBe(3 * one - 2 * 192);
  });
  it("DLinear, 96 steps in and 720 out", () => expect(LAYERS.SplitLinear.params([{ shape: [96, 7] }], { ...LAYERS.SplitLinear.defaults, horizon: 720 }, netContext(resolveData({ id: "waves" })))).toBe(139_680));
  it("AlphaGo Zero, 40 blocks", () => {
    // Counted from the paper: 17 planes in, 39 residual blocks, a part that picks moves and one that guesses who wins.
    const tower = 17 * 256 * 9 + 512 + 39 * LAYERS.ResidualBlock.params([{ shape: [256, 19, 19] }], { ...LAYERS.ResidualBlock.defaults, filters: 256, stride: 1 }, netContext(resolveData({ id: "digits" })));
    const heads = 512 + 4 + 722 * 362 + 362 + 256 + 2 + 361 * 256 + 256 + 257;
    expect((tower + heads) / 1e6).toBeCloseTo(46.4, 1);
  });
  it("the gates of GTrXL", () => {
    // The paper lists 66.4 million weights with gates and 28.6 million without.
    const size = { heads: 8, size: 64, inner: 1024 };
    expect((12 * (big(512, "GatedTransformerXL", size) - big(512, "GatedTransformerXL", { ...size, gate: false }))) / 1e6).toBeCloseTo(66.4 - 28.6, 1);
  });
  it("SigLIP B/16", () => {
    const layers = 12 * big(768, "TransformerEncoder", { heads: 12, ff: 3072, layers: 1 });
    const see = 768 * 16 * 16 * 3 + 768 + 196 * 768 + layers + 2 * 768 + big(768, "ProbePool", { heads: 12 });
    const read = 32_000 * 768 + 64 * 768 + layers + 2 * 768 + 768 * 768 + 768;
    expect(see + read + 2).toBe(203_155_970); // the 2 are the sharpness and the bias of its loss
  });
  it("Fourier Neural Operator, the 2D one", () => {
    // 414,517 in the paper. It reads 10 earlier moments and 2 numbers for the place, and has a batch norm per layer.
    expect(4 * LAYERS.FourierOperator.params([{ shape: [20, 64, 64] }], { modes: 8 }, netContext(resolveData({ id: "cifar10" }))) + 4 * 40 + (12 * 20 + 20) + (20 * 128 + 128) + 129).toBe(414_517);
  });
  it("ViG-Ti, given as 7.1 million", () => {
    const block = LAYERS.VisionGraphBlock.params([{ shape: [192, 14, 14] }], LAYERS.VisionGraphBlock.defaults, netContext(resolveData({ id: "cifar10" })));
    const stem = [[3, 24], [24, 48], [48, 96], [96, 192], [192, 192]].reduce((sum, [i, o]) => sum + 9 * i * o + 3 * o, 0);
    const total = 12 * block + stem + 192 * 196 + (192 * 1024 + 3 * 1024) + 1_025_000;
    expect(Math.floor(total / 1e5) / 10).toBe(7.1);
  });
  it("DINOv2 S/14 with registers, for 518 pixels", () => {
    const body = LAYERS.SelfTaughtTransformer.params([{ shape: [1369, 384] }], { ...LAYERS.SelfTaughtTransformer.defaults, layers: 12, heads: 6, inner: 1536 }, netContext(resolveData({ id: "cifar10" })));
    const start = 14 * 14 * 3 * 384 + 384 + 1369 * 384; // tiles, and a place for each
    expect(body + start + 2 * 384).toBe(22_057_344);
  });
  it("DINOv3 S/16", () => {
    const body = LAYERS.SelfTaughtTransformer.params([{ shape: [256, 384] }], { ...LAYERS.SelfTaughtTransformer.defaults, layers: 12, heads: 6, inner: 1536, rotary: true }, netContext(resolveData({ id: "cifar10" })));
    expect(body + 16 * 16 * 3 * 384 + 384 + 2 * 384).toBe(21_586_944);
  });
  it("EVA-02 B/14", () => {
    const body = LAYERS.EvaTransformer.params([{ shape: [256, 768] }], { layers: 12, heads: 12, inner: 2048, level: true }, netContext(resolveData({ id: "cifar10" })));
    const start = 14 * 14 * 3 * 768 + 768 + 258 * 768; // tiles, the class token, and a place for each
    expect(body + start + 2 * 768).toBe(85_758_720);
  });
  it("SAM 2 tiny encoder", () => {
    const blocks = ["hiera 96 1 8", "halfhiera 192 2 8", "hiera 192 2 4", "halfhiera 384 4 4", times(6, "hiera 384 4 14"), "halfhiera 768 8 14", "hiera 768 8 7"].join(" > ");
    expect(weights(`conv 96 7x7 s4 > tiledposition 8 7 > ${blocks} > globalavg > layernorm`, 769_000)).toBe(26_851_008);
  });
  it("SANA 1.6B", () => {
    // Our block at the original size, plus what we leave out: reading the text, and being told the amount of noise.
    const d = 2240;
    const write = (n: number) => {
      const r = parseRecipe(`patches 4 8 > dense ${d} > sana ${n} 16 ${2.5 * d}`);
      return analyze(buildChain(r.layers, { name: "t", data: { id: "cifar10" } })).totalParams;
    };
    const dense = (i: number, o: number) => i * o + o;
    const layer = write(2) - write(1) - 4 * d + 6 * d + 4 * dense(d, d);
    const around = dense(32, d) + dense(256, d) + dense(d, d) + dense(d, 6 * d) + dense(2304, d) + dense(d, d) + dense(d, 32) + 2 * d;
    expect((20 * layer + around) / 1e6).toBeCloseTo(1604, -1);
  });
  // The backbone of RTMDet, as published for ImageNet.
  it.each([[1, 1, 27.16], [0.75, 0.67, 13.05], [0.5, 0.33, 4.89]])("CSPNeXt at width %f", (wide, deep, millions) => {
    const c = (v: number) => v * wide;
    const rounds = (v: number) => Math.max(1, Math.round(v * deep));
    const stage = (v: number, depth: number) => `convblock ${c(v)} 3 2 > cspnext ${c(v)} ${rounds(depth)}`;
    const net = `convblock ${c(32)} 3 2 > convblock ${c(32)} 3 > convblock ${c(64)} 3 > ${stage(128, 3)} > ${stage(256, 6)} > ${stage(512, 6)} > conv ${c(1024)} 3x3 s2 > batchnorm > silu > sppf > plaincspnext ${c(1024)} ${rounds(3)} > globalavg`;
    expect(weights(net, c(1024)) / 1e6).toBeCloseTo(millions, 2);
  });
  it("DINO-WM predictor", () => {
    // 384 features from DINOv2 and 10 for the move. The paper says 19 million.
    const layers = (count: number) => weights(`patches 16 394 > framepredictor ${count} 16 64 2048 1 > globalavg`);
    expect(Math.round((6 * (layers(2) - layers(1))) / 1e6)).toBe(19);
  });
  it("V-JEPA 2 ViT-L", () => {
    // The paper rounds it to 300 million.
    const layers = (count: number) => weights(`patches 16 1024 > videorotary ${count} 16 4096 1 14 > layernorm > globalavg`);
    expect((layers(1) + 23 * (layers(2) - layers(1))) / 1e8).toBeCloseTo(3.04, 2);
  });
  it("the two experts of pi0", () => {
    const pair = LAYERS.TwoExperts.params([{ shape: [256, 2048] }], { moves: 50, small: 1024, heads: 8, inner: 16_384, smallInner: 4096, layers: 18 }, netContext(resolveData({ id: "cifar10" })));
    const gemma = 2_506_172_416 - 256_000 * 2048 - 2048; // Gemma 2B without its word list and last norm
    const unread = 2 * 2048 ** 2 + 2048 + 3 * 2048 * 16_384; // what we leave out of its last layer, because only words need it
    expect(Math.round((pair - (gemma - unread)) / 1e6)).toBe(312); // "about 300M" for the action expert
  });
  it("Tensor Product Attention, 7.7 million at width 2048", () => {
    // The paper counts the layer without its norm, with 16 pieces per question and one each for keys and values.
    expect((big(2048, "TensorProductAttention", { heads: 32, ask: 16, keep: 1 }) - 2048) / 1e6).toBeCloseTo(7.7, 1);
  });
  /** Weights of a layer at its original size, beyond what the sliders reach. */
  const series = (type: LayerType, shape: number[], params: Params) => LAYERS[type].params([{ shape }], { ...LAYERS[type].defaults, ...params }, netContext(resolveData({ id: "waves" })));
  it("TimesFM 2.5", () => {
    // Every reading comes with a mark for missing ones, so pieces of 32 are 64 numbers. The two ends are dense parts with a shortcut, without biases.
    const [d, wide] = [1280, 10_240];
    const start = series("SeriesPatches", [64, 1], { size: 64, dim: d, inner: d });
    const ends = 3 * d * d + d * d + 2 * d * wide;
    expect(start + 20 * series("TimesBlock", [32, d], { heads: 16, inner: d }) + ends).toBe(231_289_280);
  });
  it("Tiny Time Mixers R2", () => {
    const mix = (d: number, pieces: number) => series("AdaptivePatchMixer", [8, d], { pieces, layers: 2 });
    const start = series("SeriesPatches", [512, 1], { size: 64, dim: 192, inner: 0 });
    expect(start + mix(192, 4) + mix(192, 2) + mix(192, 1) + (192 * 128 + 128) + mix(128, 1) + (8 * 128 * 96 + 96)).toBe(805_280);
  });
  it("Chronos-2", () => {
    // A piece of 16 readings comes with 16 time stamps and 16 marks. The end is built like the start, for 21 guesses of 16 readings.
    const [d, inner] = [768, 3072];
    const start = series("SeriesPatches", [48, 1], { size: 48, dim: d, inner });
    const end = series("SeriesPatches", [d, 1], { size: d, dim: 21 * 16, inner });
    expect(start + 12 * series("GroupSeriesBlock", [64, d], { heads: 12, inner }) + d + 2 * d + end).toBe(119_477_664);
  });
  it("Ouro 1.4B", () => {
    // Word tables for reading and writing, and the little layer that decides when to stop.
    const body = big(2048, "LoopedTransformer", { layers: 24, heads: 16, inner: 5632 });
    expect(body + 2 * 49_152 * 2048 + 2049).toBe(1_434_652_673);
  });
  it("Tiny Recursive Model", () => expect(big(512, "RecursiveReasoner", { heads: 8, inner: 1536 }) / 1e6).toBeCloseTo(6.8, 1));
  it("ViT-5 B/16", () => {
    const parts = 768 * 16 * 16 * 3 + 768 + 196 * 768 + 768; // patches, positions and the class token
    const body = big(768, "PictureTransformer", { layers: 12, heads: 12, inner: 3072, registers: 4 });
    expect((parts + body + 768 + 769_000) / 1e6).toBeCloseTo(86.5, 1);
  });
  it("CLIP ViT-B/32", () => {
    const layers = (d: number) => 12 * big(d, "TransformerEncoder", { heads: d / 64, ff: 4 * d, layers: 1 });
    const see = 768 * 32 * 32 * 3 + 768 + 50 * 768 + 4 * 768 + layers(768) + 768 * 512;
    const read = 49_408 * 512 + 77 * 512 + 2 * 512 + layers(512) + 512 * 512;
    expect(see + read + big(512, "Match", {})).toBe(151_277_313);
  });
  it("one hyper-connection of DeepSeek-V4", () => {
    const parts = (layers: number, mix: boolean) => big(4096, "HyperStreams", { layers, heads: 64, inner: 8, streams: 4, mix });
    const plain = 4 * 4096 ** 2 + 3 * 4096 * 8 + 2 * 4096;
    expect(parts(2, true) - parts(1, true) - plain).toBe(2 * (24 * 4 * 4096 + 27));
    expect(parts(2, false) - parts(1, false) - plain).toBe(2 * (8 * 4 * 4096 + 10));
  });
  it("Mistral 7B", () => {
    const layer = big(4096, "GroupedAttention", { heads: 32, groups: 8 }) + big(4096, "FeedForward", { inner: 14336, style: "swiglu" });
    expect(32 * layer + 2 * 32_000 * 4096 + 4096).toBe(7_241_732_096);
  });
});
