import { convNorm, denseParams, headsError, kerasLayer, last, n, need, num, product, py, torchModule, type EmitContext, type Fix, type LayerDef } from "./kit";
import { HEADS } from "./llm";

/** Blocks of networks that make pictures. Their Python is in generateCode.ts. */

const MAPS = "feature maps (channels×height×width)";
const TILES = "a sequence of picture tiles (steps×features)";
const PATCHES: Fix = { kind: "insert", type: "PatchEmbed", label: "Add Patches before it" };
const INNER = num("inner", "Inner size", "How wide the dense part gets in the middle.", 1, 8192);
const plural = (count: number) => `${count} layer${count === 1 ? "" : "s"}`;

const code = (torchName: string, kerasName: string, torchHelpers: string[], kerasHelpers: string[], args: (c: EmitContext) => string): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torchName}(${c.ins[0].shape.length === 2 ? last(c.ins[0].shape) : c.ins[0].shape[0]}, ${args(c)})`), helpers: torchHelpers }),
  keras: (c) => ({ ...kerasLayer(c, `${kerasName}(${args(c)})`), helpers: kerasHelpers }),
});

/** How many values each channel may take, for a wanted number of codes. From table 1 of the FSQ paper. */
const LEVELS: Record<string, number[]> = { "256": [8, 6, 5], "1024": [8, 5, 5, 5], "4096": [7, 5, 5, 5, 5], "16384": [8, 8, 8, 6, 5], "65536": [8, 8, 8, 5, 5, 5] };
const levels = (codes: unknown) => LEVELS[String(codes)] ?? LEVELS["256"];

/** A transformer layer with its norms first. U-ViT leaves the bias out of questions, keys and values. */
const tile = (d: number, inner: number, bias: boolean) => 4 * d * d + (bias ? 4 : 1) * d + denseParams(d, inner) + denseParams(inner, d) + 4 * d;

export const GENERATE_DEFS: LayerDef[] = [
  {
    type: "GaussianSample",
    stem: "sample",
    label: "Variational Sample",
    category: "dense",
    what: "Describes the input as a small cloud instead of one point: a middle and a spread for every number. In training it passes on a random point of the cloud.",
    why: "Clouds near each other overlap, so the space between them has a meaning too. An extra loss keeps all clouds close to the center. After training you can pick a random point there and draw something new.",
    analogy: "Telling a friend the neighborhood, not the exact address.",
    fields: [
      num("size", "Numbers kept", "How many numbers describe the input. For maps, how many channels.", 1, 1024),
      num("pull", "Pull to the center", "How strong the extra loss is. Too much and every input gets the same cloud. 0 turns it off.", 0, 1, 0.0001),
    ],
    defaults: { size: 16, pull: 0.0002 },
    infer: ([t], p) => need("Variational Sample", t, [1, 3], "a plain list of numbers or feature maps", { kind: "insert", type: "Flatten", label: "Add a Flatten before it" }) ?? { out: { shape: [n(p, "size"), ...t.shape.slice(1)] } },
    params: ([t], p) => denseParams(t.shape[0], 2 * n(p, "size")),
    summary: (p) => `${p.size} numbers`,
    ...code("VariationalSample", "VariationalSample", ["variational_sample"], ["variational_sample"], (c) => `${c.p.size}, pull=${c.p.pull}`),
  },
  {
    type: "FiniteScalar",
    stem: "rounding",
    label: "Finite Scalar Codes",
    category: "conv",
    what: "Rounds every channel to one of a few fixed values. Together the channels of a spot then form one code number.",
    why: "It does the job of a codebook without having one. There is no list to learn, so no code can go unused.",
    analogy: "Writing down a color by rounding its red, green and blue.",
    fields: [
      {
        kind: "select",
        key: "codes",
        label: "Number of codes",
        help: "About how many different codes there are. It decides how many channels have to come in: 3 to 6.",
        options: Object.entries(LEVELS).map(([value, l]) => ({ value, label: `About ${value}: ${l.join("×")}` })),
      },
    ],
    defaults: { codes: "256" },
    infer: ([t], p) => {
      const bad = need("Finite Scalar Codes", t, [3], MAPS);
      if (bad) return bad;
      const want = levels(p.codes).length;
      if (t.shape[0] === want) return { out: { shape: t.shape } };
      const other = Object.keys(LEVELS).find((k) => LEVELS[k].length === t.shape[0]);
      return { error: `With this many codes it needs exactly ${want} channels, but it is receiving ${t.shape[0]}. Put 1×1 filters in front that leave ${want}.`, fix: other ? { kind: "set", key: "codes", value: other, label: `Use about ${other} codes` } : undefined };
    },
    params: () => 0,
    summary: (p) => `${product(levels(p.codes))} codes`,
    torch: (c) => ({ ...torchModule(c, `FiniteScalar([${levels(c.p.codes).join(", ")}])`), helpers: ["finite_scalar"] }),
    keras: (c) => ({ ...kerasLayer(c, `finite_scalar([${levels(c.p.codes).join(", ")}])`), helpers: ["finite_scalar"] }),
  },
  {
    type: "MaskedEncoder",
    stem: "masked_encoder",
    label: "Masked Encoder",
    category: "sequence",
    what: "Hides most of the picture tiles at random during training and runs a transformer on the rest. Every hidden place then gets the same learned stand-in.",
    why: "To fill the gaps, the network has to understand what the picture shows. It needs no labels, and reading only a quarter of the tiles is cheap.",
    analogy: "Guessing a jigsaw picture from a quarter of its pieces.",
    peeks: () => true,
    fields: [
      num("layers", "Layers", "How many transformer layers read the visible tiles.", 1, 32),
      HEADS,
      INNER,
      num("hide", "Share hidden", "How much of the picture is hidden while training. The paper hides 0.75. Afterwards nothing is hidden.", 0, 0.95, 0.05),
      num("size", "Size handed on", "How many numbers per tile go to the part that redraws the picture. It can be small.", 1, 2048),
    ],
    defaults: { layers: 4, heads: 4, inner: 384, hide: 0.75, size: 64 },
    infer: ([t], p) => need("Masked Encoder", t, [2], TILES, PATCHES) ?? headsError("Masked Encoder", last(t.shape), n(p, "heads")) ?? { out: { shape: [t.shape[0], n(p, "size")] } },
    params: ([t], p) => n(p, "layers") * tile(last(t.shape), n(p, "inner"), true) + 2 * last(t.shape) + denseParams(last(t.shape), n(p, "size")) + n(p, "size"),
    summary: (p) => `${plural(n(p, "layers"))}, hides ${Math.round(n(p, "hide") * 100)}%`,
    ...code("MaskedEncoder", "masked_encoder", ["tile_layer", "masked_encoder"], ["tile_layer", "masked_encoder"], (c) => `${c.p.size}, depth=${c.p.layers}, heads=${c.p.heads}, inner=${c.p.inner}, hide=${c.p.hide}`),
  },
  {
    type: "LongSkipTransformer",
    stem: "long_skips",
    label: "Long Skip Transformer",
    category: "sequence",
    what: "A stack of transformer layers in which the first is wired to the last, the second to the one before the last, and so on.",
    why: "Drawing needs fine detail, and detail fades on the way through many layers. The long wires bring it straight to the end, as in a U-Net.",
    analogy: "Keeping your first sketch next to you while you finish the painting.",
    peeks: () => true,
    peekFix: { kind: "swap", type: "TransformerDecoder", label: "Use a Causal Transformer" },
    fields: [
      num("layers", "Layers", "How many layers are stacked. With long skips it has to be an odd number, because the middle one has no partner.", 1, 31),
      HEADS,
      INNER,
      { kind: "toggle", key: "far", label: "Long skips", help: "Wire early layers to late ones. Without it this is a plain vision transformer." },
    ],
    defaults: { layers: 5, heads: 4, inner: 384, far: true },
    infer: ([t], p) => {
      const bad = need("Long Skip Transformer", t, [2], TILES, PATCHES) ?? headsError("Long Skip Transformer", last(t.shape), n(p, "heads"));
      if (bad) return bad;
      const layers = n(p, "layers");
      return p.far && layers % 2 === 0 ? { error: `Long skips pair the layers around a middle one, so their number must be odd, but it is ${layers}.`, fix: { kind: "set", key: "layers", value: layers + 1, label: `Use ${layers + 1} layers` } } : { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const d = last(t.shape);
      return n(p, "layers") * tile(d, n(p, "inner"), !p.far) + (p.far ? Math.floor(n(p, "layers") / 2) * denseParams(2 * d, d) : 0);
    },
    summary: (p) => `${plural(n(p, "layers"))}, ${p.heads} heads`,
    ...code("LongSkipTransformer", "long_skip_transformer", ["tile_layer", "long_skip"], ["tile_layer", "long_skip"], (c) => `depth=${c.p.layers}, heads=${c.p.heads}, inner=${c.p.inner}, far=${py(Boolean(c.p.far))}`),
  },
  {
    type: "DiffusionBlock",
    stem: "diffusion",
    label: "Diffusion Block",
    category: "conv",
    what: "Two filters with group norms and a skip connection. If you like, every spot then looks at the whole picture.",
    why: "Group norm does not depend on the other pictures in the batch. The last filter starts at zero, so at first the block changes nothing and deep networks start calmly.",
    analogy: "Cleaning a window pane by pane, then stepping back to see the whole.",
    fields: [
      num("filters", "Filters", "How many channels come out.", 1, 2048),
      num("groups", "Norm groups", "Channels are put on a common scale in this many groups. Large networks use 32.", 1, 64),
      { kind: "toggle", key: "look", label: "Look everywhere", help: "Adds attention between all spots. It gets expensive on large maps, so use it on small ones." },
    ],
    defaults: { filters: 32, groups: 8, look: false },
    infer: ([t], p) => {
      const bad = need("Diffusion Block", t, [3], MAPS);
      if (bad) return bad;
      const [i, o, g] = [t.shape[0], n(p, "filters"), n(p, "groups")];
      const fits = (k: number) => i % k === 0 && o % k === 0;
      if (fits(g)) return { out: { shape: [o, ...t.shape.slice(1)] } };
      let best = g;
      while (!fits(best)) best--;
      return { error: `${i} channels come in and ${o} go out, and they cannot both be split into ${g} equal groups.`, fix: { kind: "set", key: "groups", value: best, label: `Use ${best} group${best === 1 ? "" : "s"}` } };
    },
    params: ([t], p) => {
      const [i, o] = [t.shape[0], n(p, "filters")];
      // A bias per filter; the first norm works on what comes in.
      return 2 * i + convNorm(i, o, 3) + o + convNorm(o, o, 3) - o + (i === o ? 0 : denseParams(i, o)) + (p.look ? 2 * o + 4 * denseParams(o, o) : 0);
    },
    summary: (p) => `${p.filters} filters${p.look ? ", looks everywhere" : ""}`,
    ...code("DiffusionBlock", "diffusion_block", ["diffusion_block"], ["diffusion_block"], (c) => `${c.p.filters}, groups=${c.p.groups}, look=${py(Boolean(c.p.look))}`),
  },
];
