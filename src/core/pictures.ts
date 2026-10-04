import { convNorm, denseParams, headsError, last, n, need, num, oddKernel, torchModule, kerasLayer, type EmitContext, type Fix, type LayerDef } from "./kit";
import { HEADS, shareError } from "./llm";
import type { Tensor } from "./types";

/** Vision transformers, and networks that rebuild or repair pictures. Their Python is in picturesCode.ts. */

const MAPS = "feature maps (channels×height×width)";
const TILES = "a sequence of picture tiles (steps×features)";
const PATCHES: Fix = { kind: "insert", type: "PatchEmbed", label: "Add Patches before it" };
const INNER = num("inner", "Inner size", "How wide the dense part gets in the middle.", 1, 8192);
const LAYERS = num("layers", "Layers", "How many of these blocks run in a row.", 1, 24);

/** Keras blocks that share the same small attention function. */
const LOOKS = ["segformer", "class_attention", "latent_reader"];
const code = (torchName: string, kerasName: string, helpers: string[], args: (c: EmitContext) => string, own: (c: EmitContext) => string = (c) => `${c.ins[0].shape.length === 3 ? c.ins[0].shape[0] : last(c.ins[0].shape)}, `): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torchName}(${own(c)}${args(c)})`), helpers: helpers.filter((h) => h !== "learned_start") }),
  keras: (c) => ({ ...kerasLayer(c, `${kerasName}(${args(c)})`), helpers: helpers.some((h) => LOOKS.includes(h)) ? ["attend", ...helpers] : helpers }),
});

/** Attention, its dense part and both norms, all with a bias. */
const block = (d: number, inner: number) => 4 * (d * d + d) + denseParams(d, inner) + denseParams(inner, d) + 4 * d;
const gated = (d: number) => Math.floor(d * 2.66);
const less = (c: number, ratio: number) => Math.max(1, Math.floor(c / ratio));
const cells = (t: Tensor) => t.shape[1] * t.shape[2];

export const PICTURES_DEFS: LayerDef[] = [
  {
    type: "SegFormerStage",
    stem: "segformer",
    label: "SegFormer Stage",
    category: "conv",
    what: "Shrinks the picture a little, then runs attention in which every spot looks at a much smaller copy of the picture.",
    why: "With a copy 4 times smaller on each side, there are 16 times fewer spots to compare with. That makes attention affordable while the picture is still large.",
    analogy: "Looking things up on a small map instead of walking the whole city.",
    fields: [
      num("filters", "Filters", "How many channels come out.", 1, 2048),
      HEADS,
      num("shrink", "Shrink the copy by", "How many times smaller the copy is on each side. 1 looks at every spot.", 1, 16),
      LAYERS,
      num("stride", "Step", "How far the first filter moves. 2 halves the image.", 1, 8),
      oddKernel("Size of the first filter. It is larger than its step, so neighboring tiles overlap."),
    ],
    defaults: { filters: 32, heads: 1, shrink: 4, layers: 2, stride: 2, kernel: "3" },
    infer: ([t], p) => {
      const bad = need("SegFormer Stage", t, [3], MAPS) ?? shareError("SegFormer Stage", n(p, "filters"), n(p, "heads"), "heads", "heads");
      if (bad) return bad;
      const [h, w] = [t.shape[1], t.shape[2]].map((s) => Math.ceil(s / n(p, "stride")));
      const most = Math.min(h, w);
      if (n(p, "shrink") > most) return { error: `The picture is only ${h}×${w} here, so a copy ${p.shrink} times smaller would be empty.`, fix: { kind: "set", key: "shrink", value: most, label: `Use ${most}` } };
      return { out: { shape: [n(p, "filters"), h, w] } };
    },
    params: ([t], p) => {
      const [d, s] = [n(p, "filters"), n(p, "shrink")];
      const copy = s > 1 ? d * d * s * s + d + 2 * d : 0;
      return t.shape[0] * d * n(p, "kernel") ** 2 + d + 4 * d + n(p, "layers") * (block(d, 4 * d) + 10 * 4 * d + copy);
    },
    summary: (p) => `${p.filters} filters, ${p.layers} layer${p.layers === 1 ? "" : "s"}`,
    ...code("SegFormerStage", "segformer_stage", ["segformer"], (c) => `${c.p.filters}, kernel=${c.p.kernel}, stride=${c.p.stride}, heads=${c.p.heads}, shrink=${c.p.shrink}, layers=${c.p.layers}`),
  },
  {
    type: "TalkingHeads",
    stem: "talking_heads",
    label: "Talking Heads",
    category: "sequence",
    what: "Attention whose heads compare notes before and after they decide where to look, then a dense part.",
    why: "Usually every head works alone. Two tiny tables let them share. A volume dial per channel, close to zero at the start, lets dozens of these blocks train well.",
    analogy: "Judges who talk to each other before they vote.",
    peeks: () => true,
    peekFix: { kind: "swap", type: "CausalAttention", label: "Use GPT-2 Attention instead" },
    fields: [HEADS, INNER],
    defaults: { heads: 4, inner: 384 },
    infer: ([t], p) => need("Talking Heads", t, [2], TILES, PATCHES) ?? headsError("Talking Heads", last(t.shape), n(p, "heads")) ?? { out: { shape: t.shape } },
    params: ([t], p) => block(last(t.shape), n(p, "inner")) + 2 * last(t.shape) + 2 * (n(p, "heads") ** 2 + n(p, "heads")),
    summary: (p) => `${p.heads} heads`,
    ...code("TalkingHeads", "talking_heads", ["quiet_start", "talking"], (c) => `${c.p.heads}, inner=${c.p.inner}`),
  },
  {
    type: "ClassAttention",
    stem: "class_attention",
    label: "Class Attention",
    category: "sequence",
    what: "One learned vector looks at all the tiles and collects what matters for the answer. The tiles themselves do not change.",
    why: "Averaging treats every tile the same. Here the network chooses which tiles count. Only one vector asks, so it is cheap.",
    analogy: "A reporter who interviews every witness and writes one summary.",
    peeks: () => true,
    fields: [LAYERS, HEADS, INNER],
    defaults: { layers: 2, heads: 4, inner: 384 },
    infer: ([t], p) => need("Class Attention", t, [2], TILES, PATCHES) ?? headsError("Class Attention", last(t.shape), n(p, "heads")) ?? { out: { shape: [last(t.shape)] } },
    params: ([t], p) => last(t.shape) + n(p, "layers") * (block(last(t.shape), n(p, "inner")) + 2 * last(t.shape)),
    summary: (p) => `${p.layers} layer${p.layers === 1 ? "" : "s"}, ${p.heads} heads`,
    ...code("ClassAttention", "class_attention", ["quiet_start", "learned_start", "class_attention"], (c) => `layers=${c.p.layers}, heads=${c.p.heads}, inner=${c.p.inner}`),
  },
  {
    type: "MobileViTBlock",
    stem: "mobilevit",
    label: "MobileViT Block",
    category: "conv",
    what: "A filter looks at the neighborhood, then a small transformer links spots far apart, and the result is merged with the input.",
    why: "Filters are good at detail and attention at the big picture. Each spot only compares itself with the spots at the same place in the other tiles, which saves work.",
    analogy: "Talking to your neighbors first, then calling your counterpart in every other town.",
    fields: [num("dim", "Transformer width", "How many numbers describe a spot inside the transformer.", 1, 2048), HEADS, INNER, LAYERS, num("patch", "Tile size", "Width of the tiles in pixels. MobileViT uses 2.", 1, 16)],
    defaults: { dim: 64, heads: 4, inner: 128, layers: 2, patch: 2 },
    infer: ([t], p) => {
      const bad = need("MobileViT Block", t, [3], MAPS) ?? shareError("MobileViT Block", n(p, "dim"), n(p, "heads"), "heads", "heads");
      if (bad) return bad;
      const [, h, w] = t.shape;
      const fits = (s: number) => h % s === 0 && w % s === 0;
      if (fits(n(p, "patch"))) return { out: { shape: t.shape } };
      const best = [...Array(n(p, "patch")).keys()].reverse().find((s) => s > 0 && fits(s))!;
      return { error: `A ${h}×${w} picture cannot be cut into tiles of ${p.patch}×${p.patch} without a rest.`, fix: { kind: "set", key: "patch", value: best, label: `Use ${best}` } };
    },
    params: ([t], p) => {
      const [c, d] = [t.shape[0], n(p, "dim")];
      return convNorm(c, c, 3) + c * d + n(p, "layers") * block(d, n(p, "inner")) + 2 * d + convNorm(d, c, 1) + convNorm(2 * c, c, 3);
    },
    summary: (p) => `${p.layers} layer${p.layers === 1 ? "" : "s"}, ${p.dim} wide`,
    torch: (c) => ({ ...torchModule(c, `MobileViTBlock(${c.ins[0].shape[0]}, ${mobile(c)})`), helpers: ["squeeze", "mobilevit"] }),
    keras: (c) => ({ ...kerasLayer(c, `mobilevit_block(${mobile(c)})`), helpers: ["squeeze", "attend", "mobilevit"] }),
  },
  {
    type: "AttentionGate",
    stem: "gate",
    label: "Attention Gate",
    category: "conv",
    multi: true,
    what: "Takes detailed maps and deeper ones that guide it. The deeper ones decide which places of the detailed maps get through. If both are equally large, the first one you connect is the one that gets filtered.",
    why: "A U-Net copies all detail across, useful or not. The gate dims the places that do not matter.",
    analogy: "A guard with a guest list at the door of a shortcut.",
    fields: [num("inner", "Inner filters", "How many channels are used to compare the two. The original uses half of the detailed maps' channels.", 1, 2048)],
    defaults: { inner: 16 },
    infer: (ins) => {
      const bad = ins.map((t) => need("Attention Gate", t, [3], MAPS)).find(Boolean);
      if (bad) return bad;
      if (ins.length !== 2) return { error: "Attention Gate takes exactly two inputs: detailed maps, and maps from deeper in the network that guide it." };
      const [fine, guide] = bySize(ins).map((i) => ins[i]);
      const scale = fine.shape[1] / guide.shape[1];
      if (scale !== fine.shape[2] / guide.shape[2] || !Number.isInteger(scale)) return { error: `The detailed maps must be a whole number of times larger than the guide, but they are ${fine.shape[1]}×${fine.shape[2]} and ${guide.shape[1]}×${guide.shape[2]}.` };
      return { out: { shape: fine.shape } };
    },
    params: (ins, p) => {
      const [fine, guide] = bySize(ins).map((i) => ins[i].shape);
      const [c, s, i] = [fine[0], fine[1] / guide[1], n(p, "inner")];
      return c * i * s * s + denseParams(guide[0], i) + i + 1 + denseParams(c, c) + 2 * c;
    },
    summary: (p) => `${p.inner} inner filters`,
    torch: (c) => {
      const [fine, guide] = bySize(c.ins);
      const [a, b] = [c.ins[fine].shape, c.ins[guide].shape];
      return { init: [`self.${c.name} = AttentionGate(${a[0]}, ${b[0]}, inner=${c.p.inner}, scale=${a[1] / b[1]})`], forward: [`${c.out} = self.${c.name}(${c.xs[fine]}, ${c.xs[guide]})`], helpers: ["attention_gate"] };
    },
    keras: (c) => {
      const [fine, guide] = bySize(c.ins);
      return { lines: [`${c.out} = attention_gate(inner=${c.p.inner}, scale=${c.ins[fine].shape[1] / c.ins[guide].shape[1]})(${c.xs[fine]}, ${c.xs[guide]})`], helpers: ["attention_gate"] };
    },
  },
  {
    type: "Codebook",
    stem: "codebook",
    label: "Codebook",
    category: "conv",
    what: "Swaps the vector at every spot for the closest one from a fixed list, so a picture becomes a small grid of code numbers.",
    why: "A grid of code numbers takes little space, and other networks can learn to write it like text. The list follows the data as a running average, so it holds no trained weights.",
    analogy: "Painting by numbers: every spot has to use a color from the box.",
    fields: [num("codes", "Codes", "How many different vectors are on the list. The paper uses 512.", 2, 8192)],
    defaults: { codes: 256 },
    infer: ([t]) => need("Codebook", t, [3], MAPS) ?? { out: { shape: t.shape } },
    params: () => 0,
    summary: (p) => `${p.codes} codes`,
    ...code("Codebook", "Codebook", ["codebook"], (c) => `${c.p.codes}`),
  },
  {
    type: "ResidualGroup",
    stem: "group",
    label: "Residual Group",
    category: "conv",
    what: "A row of small blocks, each with two filters and a dial per channel. Every block has a skip connection, and so does the whole row.",
    why: "Skips inside skips let plain parts of the picture pass by, so hundreds of filters can work on fine detail.",
    analogy: "Local roads with a highway running next to them.",
    fields: [num("blocks", "Blocks", "How many small blocks are in the row. RCAN uses 20.", 1, 32), num("ratio", "Squeeze by", "How much smaller the middle of the channel dials is. RCAN uses 16.", 1, 64)],
    defaults: { blocks: 4, ratio: 16 },
    infer: ([t]) => need("Residual Group", t, [3], MAPS) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const c = t.shape[0];
      const small = less(c, n(p, "ratio"));
      const conv = 9 * c * c + c;
      return n(p, "blocks") * (2 * conv + denseParams(c, small) + denseParams(small, c)) + conv;
    },
    summary: (p) => `${p.blocks} blocks`,
    ...code("ResidualGroup", "residual_group", ["squeeze", "residual_group"], (c) => `blocks=${c.p.blocks}, small=${less(c.ins[0].shape[0], n(c.p, "ratio"))}`),
  },
  {
    type: "RestormerBlock",
    stem: "restormer",
    label: "Restormer Block",
    category: "conv",
    what: "Attention in which channels look at channels instead of spots at spots, then a gated part with small filters.",
    why: "Comparing all pixels gets far too slow on large photos. The number of channels stays the same however large the photo is.",
    analogy: "Mixing a song by comparing the instruments, not every single second.",
    fields: [HEADS, LAYERS],
    defaults: { heads: 1, layers: 1 },
    infer: ([t], p) => need("Restormer Block", t, [3], MAPS) ?? shareError("Restormer Block", t.shape[0], n(p, "heads"), "heads", "heads") ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = t.shape[0];
      const wide = gated(d);
      return n(p, "layers") * (4 * d + n(p, "heads") + 4 * d * d + 27 * d + 3 * d * wide + 18 * wide);
    },
    summary: (p) => `${p.layers} layer${p.layers === 1 ? "" : "s"}, ${p.heads} head${p.heads === 1 ? "" : "s"}`,
    ...code("Restormer", "restormer", ["restormer"], (c) => `heads=${c.p.heads}, inner=${gated(c.ins[0].shape[0])}, layers=${c.p.layers}`),
  },
  {
    type: "LatentReader",
    stem: "reader",
    label: "Latent Reader",
    category: "sequence",
    what: "A few learned vectors read the whole input, think among themselves, and read it again.",
    why: "Only the few vectors ask questions, so the cost grows slowly with the input. It can read every pixel of a picture.",
    analogy: "A small committee that skims a thick report, talks it over, and goes back to check.",
    peeks: () => true,
    fields: [
      num("latents", "Learned vectors", "How many vectors do the reading. The paper uses 512.", 1, 1024),
      num("dim", "Vector size", "How many numbers each of them holds.", 1, 2048),
      { ...HEADS, help: "Attention patterns learned side by side while they think. Reading always uses one." },
      num("layers", "Layers per round", "How many attention blocks they think with after each reading.", 1, 12),
      num("rounds", "Rounds", "How often they read and think. All rounds use the same weights.", 1, 8),
    ],
    defaults: { latents: 32, dim: 96, heads: 4, layers: 2, rounds: 2 },
    infer: ([t], p) => need("Latent Reader", t, [2], TILES, PATCHES) ?? shareError("Latent Reader", n(p, "dim"), n(p, "heads"), "heads", "heads") ?? { out: { shape: [n(p, "latents"), n(p, "dim")] } },
    params: ([t], p) => {
      const [c, d] = [last(t.shape), n(p, "dim")];
      // Reading happens at the width of the input, thinking at the width of the vectors.
      const read = denseParams(d, c) + 2 * denseParams(c, c) + denseParams(c, d) + 2 * denseParams(d, d) + 2 * c + 4 * d;
      return n(p, "latents") * d + read + n(p, "layers") * block(d, d);
    },
    summary: (p) => `${p.latents} vectors, ${p.rounds} round${p.rounds === 1 ? "" : "s"}`,
    ...code("LatentReader", "latent_reader", ["learned_start", "latent_reader"], (c) => `latents=${c.p.latents}, width=${c.p.dim}, heads=${c.p.heads}, layers=${c.p.layers}, rounds=${c.p.rounds}`),
  },
];

const mobile = (c: EmitContext) => `${c.p.dim}, heads=${c.p.heads}, inner=${c.p.inner}, layers=${c.p.layers}, patch=${c.p.patch}`;
/** Places of the inputs, the detailed maps first, whichever was connected first. */
const bySize = (ins: Tensor[]) => (cells(ins[0]) >= cells(ins[1]) ? [0, 1] : [1, 0]);
