import { denseParams, headsError, kerasLayer, last, n, need, num, torchModule, type EmitContext, type Fix, type Infer, type LayerDef } from "./kit";
import { HEADS } from "./llm";
import type { Tensor } from "./types";

/** Blocks of the imagegen family. Their Python is in imagegenCode.ts. */

const MAPS = "feature maps (channels×height×width)";
const TILES = "a sequence of picture tiles (steps×features)";
const PATCHES: Fix = { kind: "insert", type: "PatchEmbed", label: "Add Patches before it" };
const INNER = num("inner", "Inner size", "How wide the dense part gets in the middle.", 1, 8192);
const LAYERS = num("layers", "Layers", "How many of these blocks run in a row.", 1, 24);
const FACTOR = num("factor", "Step", "How many times smaller or larger each side gets.", 2, 8);

const width = (c: EmitContext) => last(c.ins[0].shape);
const side = (steps: number) => Math.round(Math.sqrt(steps));
const grid = ({ shape: [steps] }: Tensor): Infer | null =>
  side(steps) ** 2 === steps ? null : { error: `It has to know the row and column of every tile, so it needs a square picture, but ${steps} tiles do not make a square.` };
const code = (torchName: string, kerasName: string, torch: string[], keras: string[], args: (c: EmitContext) => string, own: (c: EmitContext) => number = width): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torchName}(${own(c)}, ${args(c)})`), helpers: torch }),
  keras: (c) => ({ ...kerasLayer(c, `${kerasName}(${args(c)})`), helpers: keras }),
});
/** A plain transformer layer: attention, dense part and both norms, all with a bias. */
const plain = (d: number, inner: number) => 4 * (d * d + d) + denseParams(d, inner) + denseParams(inner, d) + 4 * d;

/** The allowed number of filters that is closest to the wanted one. */
const nearest = (wanted: number, fits: (filters: number) => boolean) => Array.from({ length: 2048 }, (_, i) => i + 1).filter(fits).sort((a, b) => Math.abs(a - wanted) - Math.abs(b - wanted))[0];
const filtersFix = (value: number | undefined): Fix | undefined => (value ? { kind: "set", key: "filters", value, label: `Use ${value} filters` } : undefined);

export const IMAGEGEN_DEFS: LayerDef[] = [
  {
    type: "ParallelStream",
    stem: "parallel_stream",
    label: "FLUX Single-Stream Block",
    category: "sequence",
    what: "Every tile looks at every other tile and passes through a dense part at the same time. One table feeds both, and one table joins the results.",
    why: "Usually the two parts wait for each other and need four tables. Side by side they share two, which computers can work through faster.",
    analogy: "Two cooks who share one cutting board and fill the same plate.",
    peeks: () => true,
    peekFix: { kind: "swap", type: "CausalAttention", label: "Use GPT-2 Attention instead" },
    fields: [LAYERS, HEADS, INNER],
    defaults: { layers: 2, heads: 4, inner: 512 },
    infer: ([t], p) => {
      const bad = need("FLUX Single-Stream Block", t, [2], TILES, PATCHES) ?? grid(t);
      if (bad) return bad;
      const d = last(t.shape);
      const fits = (h: number) => d % (4 * h) === 0;
      if (fits(n(p, "heads"))) return { out: { shape: t.shape } };
      const best = [...Array(n(p, "heads")).keys()].reverse().find((h) => h > 0 && fits(h));
      return { error: `Rows and columns each turn pairs of numbers, so the size per head must be a multiple of 4, but ${d} features and ${p.heads} heads give ${Number((d / n(p, "heads")).toFixed(2))}.`, fix: best ? { kind: "set", key: "heads", value: best, label: `Use ${best} head${best === 1 ? "" : "s"}` } : undefined };
    },
    params: ([t], p) => {
      const [d, f] = [last(t.shape), n(p, "inner")];
      return n(p, "layers") * (2 * d + denseParams(d, 3 * d + f) + (2 * d) / n(p, "heads") + denseParams(d + f, d));
    },
    summary: (p) => `${p.layers} layer${p.layers === 1 ? "" : "s"}, ${p.heads} heads`,
    ...code("ParallelStream", "parallel_stream", ["spin", "parallel_stream"], ["spin", "parallel_stream"], (c) => `side=${side(c.ins[0].shape[0])}, layers=${c.p.layers}, heads=${c.p.heads}, inner=${c.p.inner}`),
  },
  {
    type: "SanaBlock",
    stem: "sana",
    label: "SANA Block",
    category: "sequence",
    what: "Attention that keeps one small summary of the whole picture instead of comparing all pairs of tiles, then a gated dense part with a small filter inside.",
    why: "With twice as many tiles, usual attention takes four times the work and this one only twice. The small filter brings back the fine detail that such a summary loses.",
    analogy: "Reading the minutes of a meeting, then talking to your neighbors about the details.",
    peeks: () => true,
    peekFix: { kind: "swap", type: "LinearAttention", label: "Use Linear Attention instead" },
    fields: [LAYERS, HEADS, INNER],
    defaults: { layers: 2, heads: 4, inner: 240 },
    infer: ([t], p) => need("SANA Block", t, [2], TILES, PATCHES) ?? grid(t) ?? headsError("SANA Block", last(t.shape), n(p, "heads")) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, f] = [last(t.shape), n(p, "inner")];
      return n(p, "layers") * (4 * d * d + 5 * d + 3 * d * f + 22 * f);
    },
    summary: (p) => `${p.layers} layer${p.layers === 1 ? "" : "s"}, ${p.heads} heads`,
    ...code("SanaTransformer", "sana_transformer", ["sana_block"], ["sana_block"], (c) => `side=${side(c.ins[0].shape[0])}, layers=${c.p.layers}, heads=${c.p.heads}, inner=${c.p.inner}`),
  },
  {
    type: "SpaceToChannelDown",
    stem: "pack",
    label: "Space to Channel",
    category: "conv",
    what: "Makes the picture smaller by moving neighboring pixels into channels. A shortcut without any weights does the same and is added.",
    why: "The shortcut already carries most of the picture. The filters only have to learn what it misses, so a network can shrink pictures a lot and still learn well.",
    analogy: "Folding a map: it gets smaller and thicker, but nothing is cut off.",
    fields: [num("filters", "Filters", "How many channels come out.", 4, 2048), FACTOR],
    defaults: { filters: 64, factor: 2 },
    infer: ([t], p) => {
      const bad = need("Space to Channel", t, [3], MAPS);
      if (bad) return bad;
      const [c, h, w] = t.shape;
      const [f, out] = [n(p, "factor"), n(p, "filters")];
      if (h % f || w % f) {
        const best = [2, 3, 4, 5, 6, 7, 8].filter((s) => h % s === 0 && w % s === 0).sort((a, b) => Math.abs(a - f) - Math.abs(b - f))[0];
        return { error: `A ${h}×${w} picture cannot be made ${f} times smaller without a rest.`, fix: best ? { kind: "set", key: "factor", value: best, label: `Use ${best}` } : { kind: "remove", label: "Remove this layer" } };
      }
      const fits = (o: number) => o % (f * f) === 0 && (c * f * f) % o === 0;
      if (fits(out)) return { out: { shape: [out, h / f, w / f] } };
      return { error: `Moving pixels into channels turns ${c} channels into ${c * f * f}. The shortcut averages them in equal groups, and that does not come out even for ${out} filters.`, fix: filtersFix(nearest(out, fits)) };
    },
    params: ([t], p) => {
      const o = n(p, "filters") / n(p, "factor") ** 2;
      return 9 * t.shape[0] * o + o;
    },
    summary: (p) => `${p.filters} filters, ${p.factor}× smaller`,
    ...code("SpaceToChannelDown", "space_to_channel_down", ["space_to_channel"], ["space_to_channel"], (c) => `${c.p.filters}, factor=${c.p.factor}`, (c) => c.ins[0].shape[0]),
  },
  {
    type: "ChannelToSpaceUp",
    stem: "unpack",
    label: "Channel to Space",
    category: "conv",
    what: "Makes the picture larger by laying channels out as neighboring pixels. A shortcut without any weights does the same and is added.",
    why: "It undoes Space to Channel. The shortcut gives a rough larger picture for free, and the filters learn to fill in the detail.",
    analogy: "Unfolding the map again and smoothing out the creases.",
    fields: [num("filters", "Filters", "How many channels come out.", 1, 2048), FACTOR],
    defaults: { filters: 32, factor: 2 },
    infer: ([t], p) => {
      const bad = need("Channel to Space", t, [3], MAPS);
      if (bad) return bad;
      const [c, h, w] = t.shape;
      const [f, out] = [n(p, "factor"), n(p, "filters")];
      const fits = (o: number) => (o * f * f) % c === 0;
      if (fits(out)) return { out: { shape: [out, h * f, w * f] } };
      return { error: `The shortcut copies each of the ${c} channels equally often to get ${out * f * f} of them, and that does not come out even.`, fix: filtersFix(nearest(out, fits)) };
    },
    params: ([t], p) => {
      const o = n(p, "filters") * n(p, "factor") ** 2;
      return 9 * t.shape[0] * o + o;
    },
    summary: (p) => `${p.filters} filters, ${p.factor}× larger`,
    ...code("ChannelToSpaceUp", "channel_to_space_up", ["channel_to_space"], ["channel_to_space"], (c) => `${c.p.filters}, factor=${c.p.factor}`, (c) => c.ins[0].shape[0]),
  },
  {
    type: "TiTokEncoder",
    stem: "titok_encoder",
    label: "TiTok Encoder",
    category: "sequence",
    what: "Adds a few learned vectors to the tiles and lets all of them look at each other. Then it drops the tiles and swaps each remaining vector for the closest one from a fixed list.",
    why: "Codes on a grid must each describe one spot, even a patch of empty sky. These are tied to no spot, so a few of them can describe the whole picture.",
    analogy: "Describing a photo in a few words instead of square by square.",
    peeks: () => true,
    fields: [
      num("tokens", "Codes per picture", "How many code numbers describe the whole picture. The paper gets by with 32.", 1, 256),
      num("codes", "Codes", "How many different vectors are on the list. The paper uses 4096.", 2, 8192),
      num("size", "Code size", "How many numbers each code vector has. The released models use 12.", 1, 256),
      LAYERS,
      HEADS,
      INNER,
    ],
    defaults: { tokens: 32, codes: 512, size: 12, layers: 2, heads: 4, inner: 384 },
    infer: ([t], p) => need("TiTok Encoder", t, [2], TILES, PATCHES) ?? headsError("TiTok Encoder", last(t.shape), n(p, "heads")) ?? { out: { shape: [n(p, "tokens"), n(p, "size")] } },
    params: ([t], p) => {
      const d = last(t.shape);
      return n(p, "tokens") * d + 4 * d + n(p, "layers") * plain(d, n(p, "inner")) + denseParams(d, n(p, "size"));
    },
    summary: (p) => `${p.tokens} of ${p.codes} codes`,
    ...code("TiTokEncoder", "titok_encoder", ["codebook", "titok_encoder"], ["attend", "learned_start", "codebook", "titok_layers", "titok_encoder"], (c) => `${c.p.tokens}, codes=${c.p.codes}, size=${c.p.size}, layers=${c.p.layers}, heads=${c.p.heads}, inner=${c.p.inner}`),
  },
  {
    type: "TiTokDecoder",
    stem: "titok_decoder",
    label: "TiTok Decoder",
    category: "sequence",
    what: "Starts with empty tiles that only know their place. They look at the codes and at each other until every tile knows what to show.",
    why: "The codes belong to no spot. This turns them back into one vector per tile, ready to be drawn.",
    analogy: "Painters who each fill one square of a wall from the same short description.",
    peeks: () => true,
    fields: [num("tiles", "Tiles", "How many tiles come out. A 32×32 picture in tiles of 4×4 has 64.", 1, 1024), num("dim", "Vector size", "How many numbers describe a tile.", 1, 2048), LAYERS, HEADS, INNER],
    defaults: { tiles: 64, dim: 96, layers: 2, heads: 4, inner: 384 },
    infer: ([t], p) => need("TiTok Decoder", t, [2], "a sequence of codes (steps×features)") ?? headsError("TiTok Decoder", n(p, "dim"), n(p, "heads")) ?? { out: { shape: [n(p, "tiles"), n(p, "dim")] } },
    params: ([t], p) => {
      const d = n(p, "dim");
      return denseParams(last(t.shape), d) + (1 + n(p, "tiles") + t.shape[0]) * d + 4 * d + n(p, "layers") * plain(d, n(p, "inner"));
    },
    summary: (p) => `${p.tiles} tiles, ${p.layers} layer${p.layers === 1 ? "" : "s"}`,
    torch: (c) => ({ ...torchModule(c, `TiTokDecoder(${c.ins[0].shape.join(", ")}, ${drawer(c)})`), helpers: ["titok_decoder"] }),
    keras: (c) => ({ ...kerasLayer(c, `titok_decoder(${drawer(c)})`), helpers: ["attend", "learned_start", "titok_layers", "titok_decoder"] }),
  },
];

const drawer = (c: EmitContext) => `tiles=${c.p.tiles}, width=${c.p.dim}, layers=${c.p.layers}, heads=${c.p.heads}, inner=${c.p.inner}`;
