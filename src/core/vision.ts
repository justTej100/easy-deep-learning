import type { Params } from "./types";
import { convNorm, denseParams, half, headsError, kerasLayer, n, need, num, oddKernel, product, torchModule, type EmitContext, type Field, type LayerDef } from "./kit";

/**
 * The building blocks behind well-known vision networks. Each one is the whole
 * block from its paper, shortcut included, so a network is a short list of them.
 */

const MAPS = "feature maps (channels×height×width)";
const STRIDE = num("stride", "Step", "How far the filter moves. 2 halves the image.", 1, 4);
const FILTERS = num("filters", "Filters", "How many channels come out.", 1, 2048);
const shrink = (sizes: number[], stride: number) => sizes.map((s) => Math.ceil(s / stride));
const squeezeParams = (c: number, small: number) => 2 * c * small + small + c;
const quote = (v: unknown) => `"${v}"`;
const flag = (v: unknown) => (v ? "True" : "False");

/** PyTorch blocks are told their input width first; Keras works it out. */
const emit = (c: EmitContext, torchName: string, kerasName: string, args: string, helpers: string[]) => ({
  torch: { ...torchModule(c, `${torchName}(${[c.ins[0].shape[0], args].filter(Boolean).join(", ")})`), helpers },
  keras: { ...kerasLayer(c, `${kerasName}(${args})`), helpers },
});

type Emitter = (c: EmitContext) => ReturnType<typeof emit>;
const code = (e: Emitter): Pick<LayerDef, "torch" | "keras"> => ({ torch: (c) => e(c).torch, keras: (c) => e(c).keras });

const squeezed = (filters: number) => Math.max(4, Math.floor(filters / 16));
/** Two dials for every channel, then one for every place. */
const cbamParams = (c: number, ratio = 16) => squeezeParams(c, Math.max(1, Math.floor(c / ratio))) + 100;
/** Multiples of four, and never much less than asked for. */
const byFour = (v: number) => {
  const near = Math.max(4, Math.floor((v + 2) / 4) * 4);
  return near < 0.9 * v ? near + 4 : near;
};
const middle = (p: Params) => (p.style === "regnet" ? n(p, "filters") : inner(n(p, "filters"), n(p, "narrow")));
const inner = (filters: number, narrow: number) => Math.max(1, Math.floor(filters / narrow));

/** Half the channels, and one head for every 64 of them. */
function attentionSizes(channels: number): [half: number, heads: number] {
  const half = Math.floor(channels / 2);
  let heads = Math.max(1, Math.floor(half / 64));
  while (half % heads) heads--;
  return [half, heads];
}

const ACTS: Field = {
  kind: "select",
  key: "act",
  label: "Activation",
  help: "MobileNetV2 uses ReLU6, V3 mixes ReLU and Hard Swish, and EfficientNet uses SiLU.",
  options: [
    { value: "relu6", label: "ReLU6" },
    { value: "relu", label: "ReLU" },
    { value: "hardswish", label: "Hard Swish" },
    { value: "silu", label: "SiLU" },
  ],
};

export const VISION_DEFS: LayerDef[] = [
  {
    type: "ResidualBlock",
    stem: "residual",
    label: "Residual Block",
    category: "conv",
    what: "Two or three convolutions whose result is added to what came in.",
    why: "The block only has to learn a correction, so networks can be very deep and still train. This is ResNet.",
    analogy: "Marking up a draft instead of rewriting it from scratch.",
    fields: [
      FILTERS,
      STRIDE,
      {
        kind: "select",
        key: "style",
        label: "Style",
        help: "Basic is used in ResNet-18. Bottleneck narrows, filters, then widens, as in ResNet-50. Norm first is used in Wide ResNet.",
        options: [
          { value: "basic", label: "Basic (two 3×3)" },
          { value: "bottleneck", label: "Bottleneck (1×1, 3×3, 1×1)" },
          { value: "preact", label: "Norm first (two 3×3)" },
          { value: "regnet", label: "Even width, grouped (RegNet)" },
        ],
      },
      num("narrow", "Narrow by", "Bottleneck only: how much thinner the middle is. ResNet uses 4, wide and grouped versions 2.", 1, 8),
      num("groups", "Groups", "Bottleneck and RegNet only: splits the middle filter into parallel paths. ResNeXt uses 32.", 1, 64),
      { kind: "toggle", key: "squeeze", label: "Squeeze and excite", help: "Turns whole channels up or down before the add. This makes it an SENet." },
      { kind: "toggle", key: "cbam", label: "Channel and place attention", help: "Turns channels up or down, then places. This is CBAM." },
    ],
    defaults: { filters: 32, stride: 1, style: "basic", narrow: 4, groups: 1, squeeze: false, cbam: false },
    infer: ([t], p) =>
      need("Residual Block", t, [3], MAPS) ??
      (["bottleneck", "regnet"].includes(String(p.style)) && middle(p) % n(p, "groups")
        ? { error: `The middle has ${middle(p)} channels, which cannot be split into ${p.groups} groups.`, fix: { kind: "set", key: "groups", value: 1, label: "Use one group" } as const }
        : null) ?? { out: { shape: [n(p, "filters"), ...shrink(t.shape.slice(1), n(p, "stride"))] } },
    params: ([t], p) => {
      const [i, o] = [t.shape[0], n(p, "filters")];
      const small = inner(o, n(p, "narrow"));
      const boost = (p.squeeze ? squeezeParams(o, p.style === "regnet" ? Math.floor((i + 2) / 4) : squeezed(o)) : 0) + (p.cbam ? cbamParams(o) : 0);
      const matched = i === o && p.stride === 1;
      if (p.style === "preact") return 2 * i + 9 * i * o + 2 * o + 9 * o * o + boost + (matched ? 0 : i * o);
      if (p.style === "regnet") return convNorm(i, o, 1) + (9 * o * o) / n(p, "groups") + 2 * o + convNorm(o, o, 1) + boost + (matched ? 0 : convNorm(i, o, 1));
      const main = p.style === "bottleneck" ? convNorm(i, small, 1) + (small * small * 9) / n(p, "groups") + 2 * small + convNorm(small, o, 1) : convNorm(i, o, 3) + convNorm(o, o, 3);
      return main + boost + (matched ? 0 : convNorm(i, o, 1));
    },
    summary: (p) => `${p.filters} filters${p.stride === 1 ? "" : `, step ${p.stride}`}`,
    ...code((c) => emit(c, "ResidualBlock", "residual_block", `${c.p.filters}, stride=${c.p.stride}, style=${quote(c.p.style)}, squeeze=${flag(c.p.squeeze)}${c.p.style === "bottleneck" && (c.p.narrow !== 4 || c.p.groups !== 1) ? `, narrow=${c.p.narrow}, groups=${c.p.groups}` : c.p.style === "regnet" ? `, groups=${c.p.groups}` : ""}${c.p.cbam ? ", cbam=True" : ""}`, ["squeeze", ...(c.p.cbam ? ["cbam"] : []), "residual"])),
  },
  {
    type: "InvertedResidual",
    stem: "inverted",
    label: "Inverted Residual",
    category: "conv",
    what: "Widens the channels, filters each one on its own, then narrows them again.",
    why: "Very few weights for what it learns. MobileNet and EfficientNet are stacks of these.",
    analogy: "Spreading your notes across the desk, sorting them, then filing them away.",
    fields: [
      FILTERS,
      num("expand", "Widen by", "How many times wider it gets inside.", 1, 10),
      oddKernel("Width of the square each channel is filtered with."),
      STRIDE,
      ACTS,
      { kind: "toggle", key: "squeeze", label: "Squeeze and excite", help: "Turns whole channels up or down. Used in MobileNetV3 and EfficientNet." },
      { kind: "toggle", key: "fused", label: "One full filter", help: "Widens and filters in one ordinary convolution. More weights, but faster on graphics cards. Used in EfficientNetV2." },
    ],
    defaults: { filters: 32, expand: 6, kernel: "3", stride: 1, act: "relu6", squeeze: false, fused: false },
    infer: ([t], p) => need("Inverted Residual", t, [3], MAPS) ?? { out: { shape: [n(p, "filters"), ...shrink(t.shape.slice(1), n(p, "stride"))] } },
    params: ([t], p) => {
      const [i, o] = [t.shape[0], n(p, "filters")];
      const wide = i * n(p, "expand");
      const small = Math.max(1, Math.floor((p.act === "silu" ? i : wide) / 4));
      if (p.fused) {
        const first = wide === i ? o : wide;
        return convNorm(i, first, n(p, "kernel")) + (p.squeeze ? squeezeParams(first, Math.max(1, Math.floor((p.act === "silu" ? i : first) / 4))) : 0) + (wide === i ? 0 : convNorm(wide, o, 1));
      }
      return (wide === i ? 0 : convNorm(i, wide, 1)) + wide * n(p, "kernel") ** 2 + 2 * wide + (p.squeeze ? squeezeParams(wide, small) : 0) + convNorm(wide, o, 1);
    },
    summary: (p) => `${p.filters} filters, ${p.expand}× wide${p.stride === 1 ? "" : `, step ${p.stride}`}`,
    ...code((c) =>
      emit(c, "InvertedResidual", "inverted_residual", `${c.p.filters}, expand=${c.p.expand}, kernel=${c.p.kernel}, stride=${c.p.stride}, act=${quote(c.p.act)}, squeeze=${flag(c.p.squeeze)}${c.p.fused ? ", fused=True" : ""}`, ["squeeze", "inverted"]),
    ),
  },
  {
    type: "SqueezeExcite",
    stem: "squeeze_excite",
    label: "Squeeze and Excite",
    category: "conv",
    what: "Looks at the average of every channel, then turns each channel up or down.",
    why: "A cheap way to let the network say which patterns matter for this picture. It won ImageNet in 2017.",
    analogy: "A mixing desk with one slider per instrument.",
    fields: [num("ratio", "Squeeze by", "How much smaller the middle is. The paper uses 16.", 1, 64)],
    defaults: { ratio: 16 },
    infer: ([t]) => need("Squeeze and Excite", t, [3], MAPS) ?? { out: { shape: t.shape } },
    params: ([t], p) => squeezeParams(t.shape[0], Math.max(1, Math.floor(t.shape[0] / n(p, "ratio")))),
    summary: (p) => `squeezed ${p.ratio}×`,
    ...code((c) => {
      const small = Math.max(1, Math.floor(c.ins[0].shape[0] / n(c.p, "ratio")));
      return emit(c, "SqueezeExcite", "squeeze_excite", `${small}`, ["squeeze"]);
    }),
  },
  {
    type: "Inception",
    stem: "inception",
    label: "Inception",
    category: "conv",
    what: "Looks with small, medium and large filters at the same time, then stacks the results.",
    why: "You do not have to guess the right filter size. The 1×1 filters in front keep it cheap. This is GoogLeNet.",
    analogy: "Asking a jeweler, a carpenter and an architect to look at the same house.",
    fields: [
      num("one", "1×1 filters", "Channels from the 1×1 path.", 1, 512),
      num("reduce3", "Before the 3×3", "The 1×1 filters that make the 3×3 path cheaper.", 1, 512),
      num("three", "3×3 filters", "Channels from the 3×3 path.", 1, 512),
      num("reduce5", "Before the 5×5", "The 1×1 filters that make the 5×5 path cheaper.", 1, 512),
      num("five", "5×5 filters", "Channels from the 5×5 path.", 1, 512),
      num("pool", "After the pool", "Channels from the pooling path.", 1, 512),
    ],
    defaults: { one: 16, reduce3: 24, three: 32, reduce5: 4, five: 8, pool: 8 },
    infer: ([t], p) => need("Inception", t, [3], MAPS) ?? { out: { shape: [n(p, "one") + n(p, "three") + n(p, "five") + n(p, "pool"), ...t.shape.slice(1)] } },
    params: ([t], p) => {
      const i = t.shape[0];
      return (
        denseParams(i, n(p, "one")) +
        denseParams(i, n(p, "reduce3")) +
        denseParams(n(p, "reduce3") * 9, n(p, "three")) +
        denseParams(i, n(p, "reduce5")) +
        denseParams(n(p, "reduce5") * 25, n(p, "five")) +
        denseParams(i, n(p, "pool"))
      );
    },
    summary: (p) => `${n(p, "one") + n(p, "three") + n(p, "five") + n(p, "pool")} filters, 4 paths`,
    ...code((c) => emit(c, "Inception", "inception", ["one", "reduce3", "three", "reduce5", "five", "pool"].map((k) => c.p[k]).join(", "), ["inception"])),
  },
  {
    type: "DenseBlock",
    stem: "dense_block",
    label: "Dense Block",
    category: "conv",
    what: "Every convolution inside sees the results of all the ones before it.",
    why: "Nothing learned early gets lost, so each layer can be very thin. This is DenseNet.",
    analogy: "A group chat where everyone can scroll up.",
    fields: [
      num("layers", "Layers inside", "How many convolutions are chained.", 1, 32),
      num("growth", "New filters each", "How many channels every layer adds.", 1, 128),
      { kind: "toggle", key: "shrink", label: "Shrink after", help: "Halves the channels and the image at the end. DenseNet does this between blocks." },
    ],
    defaults: { layers: 4, growth: 12, shrink: true },
    infer: ([t], p) => {
      const bad = need("Dense Block", t, [3], MAPS);
      if (bad) return bad;
      const [c, h, w] = t.shape;
      const wide = c + n(p, "layers") * n(p, "growth");
      if (!p.shrink) return { out: { shape: [wide, h, w] } };
      if (h < 2 || w < 2) return { error: `The ${h}×${w} maps are too small to halve again.`, fix: { kind: "set", key: "shrink", value: false, label: "Do not shrink" } };
      return { out: { shape: [half(wide), Math.floor(h / 2), Math.floor(w / 2)] } };
    },
    params: ([t], p) => {
      const k = n(p, "growth");
      let c = t.shape[0];
      let total = 0;
      for (let i = 0; i < n(p, "layers"); i++, c += k) total += 2 * c + convNorm(c, 4 * k, 1) + 36 * k * k;
      return total + (p.shrink ? 2 * c + c * half(c) : 0);
    },
    summary: (p) => `${p.layers} layers, +${p.growth} each`,
    ...code((c) => emit(c, "DenseBlock", "dense_block", `depth=${c.p.layers}, growth=${c.p.growth}, shrink=${flag(c.p.shrink)}`, ["dense_block"])),
  },
  {
    type: "ConvNeXtBlock",
    stem: "convnext",
    label: "ConvNeXt Block",
    category: "conv",
    what: "One large filter per channel, then a small dense network on every pixel.",
    why: "A convolution block rebuilt with everything transformers taught us. It matches them on images.",
    analogy: "An old engine tuned with modern parts.",
    fields: [
      oddKernel("Width of the square each channel is filtered with. The paper uses 7."),
      {
        kind: "select",
        key: "version",
        label: "Version",
        help: "V2 makes channels compete, so they do not all learn the same thing.",
        options: [
          { value: "1", label: "V1" },
          { value: "2", label: "V2" },
        ],
      },
    ],
    defaults: { kernel: "7", version: "2" },
    infer: ([t]) => need("ConvNeXt Block", t, [3], MAPS) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = t.shape[0];
      return d * n(p, "kernel") ** 2 + d + 2 * d + 8 * d * d + 5 * d + (p.version === "1" ? d : 8 * d);
    },
    summary: (p) => `V${p.version}, ${p.kernel}×${p.kernel}`,
    ...code((c) => emit(c, "ConvNeXtBlock", "convnext_block", `kernel=${c.p.kernel}, version=${c.p.version}`, ["convnext"])),
  },
  {
    type: "PatchMerge",
    stem: "merge",
    label: "Patch Merge",
    category: "pool",
    what: "Joins every 2×2 group of pixels into one, with more channels.",
    why: "A learned way to halve the image. ConvNeXt and Swin use one between stages.",
    analogy: "Summing up four small tiles in one bigger tile.",
    fields: [num("filters", "Filters", "How many channels come out. Usually twice as many.", 1, 2048)],
    defaults: { filters: 64 },
    infer: ([t], p) => {
      const bad = need("Patch Merge", t, [3], MAPS);
      if (bad) return bad;
      const [, h, w] = t.shape;
      if (h < 2 || w < 2) return { error: `The ${h}×${w} maps are too small to halve again.`, fix: { kind: "remove", label: "Remove this layer" } };
      return { out: { shape: [n(p, "filters"), Math.floor(h / 2), Math.floor(w / 2)] } };
    },
    params: ([t], p) => 2 * t.shape[0] + denseParams(4 * t.shape[0], n(p, "filters")),
    summary: (p) => `${p.filters} filters, half size`,
    ...code((c) => emit(c, "PatchMerge", "patch_merge", `${c.p.filters}`, ["merge"])),
  },
  {
    type: "SwinBlock",
    stem: "swin",
    label: "Swin Block",
    category: "conv",
    what: "Cuts the maps into windows and lets the pixels in each window look at each other.",
    why: "Attention over a whole image is expensive. Windows keep it cheap, and shifting every other block lets them talk.",
    analogy: "Table talk at a dinner where people change tables between courses.",
    fields: [
      num("heads", "Heads", "Attention patterns learned side by side.", 1, 32),
      num("window", "Window", "Width of each window in pixels.", 2, 16),
      { kind: "toggle", key: "shift", label: "Shift the windows", help: "Turn this on for every second block, so neighboring windows can share." },
      { kind: "toggle", key: "grid", label: "Spread the window out", help: "Each group is made of pixels spaced evenly over the whole picture, so far ends can talk. Used in MaxViT." },
    ],
    defaults: { heads: 4, window: 4, shift: false, grid: false },
    infer: ([t], p) => {
      const bad = need("Swin Block", t, [3], MAPS) ?? headsError("Swin Block", t.shape[0], n(p, "heads"));
      if (bad) return bad;
      const [, h, w] = t.shape;
      const size = n(p, "window");
      if (h % size || w % size) {
        const fits = [8, 7, 6, 5, 4, 3, 2, 9, 10, 11, 12, 13, 14, 15, 16].find((s) => h % s === 0 && w % s === 0);
        return {
          error: `${size}×${size} windows do not divide ${h}×${w} maps evenly.`,
          fix: fits ? { kind: "set", key: "window", value: fits, label: `Use ${fits}×${fits} windows` } : { kind: "remove", label: "Remove this layer" },
        };
      }
      return { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const d = t.shape[0];
      return 4 * d + 4 * d * d + 4 * d + (2 * n(p, "window") - 1) ** 2 * n(p, "heads") + 8 * d * d + 5 * d;
    },
    summary: (p) => `${p.window}×${p.window} ${p.grid ? "grid" : `windows${p.shift ? ", shifted" : ""}`}`,
    ...code((c) => emit(c, "SwinBlock", "SwinBlock", `heads=${c.p.heads}, window=${c.p.window}, shift=${flag(c.p.shift && !c.p.grid)}${c.p.grid ? ", grid=True" : ""}`, ["swin"])),
  },
  {
    type: "FireModule",
    stem: "fire",
    label: "Fire Module",
    category: "conv",
    what: "Squeezes the channels with 1×1 filters, then expands with a mix of 1×1 and 3×3 ones.",
    why: "Reaches AlexNet accuracy with fifty times fewer weights. This is SqueezeNet.",
    analogy: "Taking notes in shorthand, then writing them out in full.",
    fields: [num("squeeze", "Squeeze to", "How many 1×1 filters come first. Keep it small.", 1, 512), num("one", "1×1 filters", "Channels from the 1×1 path.", 1, 1024), num("three", "3×3 filters", "Channels from the 3×3 path.", 1, 1024)],
    defaults: { squeeze: 8, one: 32, three: 32 },
    infer: ([t], p) => need("Fire Module", t, [3], MAPS) ?? { out: { shape: [n(p, "one") + n(p, "three"), ...t.shape.slice(1)] } },
    params: ([t], p) => denseParams(t.shape[0], n(p, "squeeze")) + denseParams(n(p, "squeeze"), n(p, "one")) + denseParams(9 * n(p, "squeeze"), n(p, "three")),
    summary: (p) => `${p.squeeze} to ${n(p, "one") + n(p, "three")} filters`,
    ...code((c) => emit(c, "FireModule", "fire_module", `${c.p.squeeze}, ${c.p.one}, ${c.p.three}`, ["fire"])),
  },
  {
    type: "XceptionBlock",
    stem: "xception",
    label: "Xception Block",
    category: "conv",
    what: "A few depthwise convolutions in a row, with a shortcut around them.",
    why: "Takes the Inception idea to its limit: look at each channel alone, then mix. Fewer weights, better results.",
    analogy: "Separate sound checks for every instrument, then one full rehearsal.",
    fields: [FILTERS, num("layers", "Layers inside", "How many depthwise convolutions are chained.", 1, 6), STRIDE],
    defaults: { filters: 64, layers: 2, stride: 1 },
    infer: ([t], p) => need("Xception Block", t, [3], MAPS) ?? { out: { shape: [n(p, "filters"), ...shrink(t.shape.slice(1), n(p, "stride"))] } },
    params: ([t], p) => {
      const [i, o] = [t.shape[0], n(p, "filters")];
      const separable = (a: number) => 9 * a + a * o + 2 * o;
      return separable(i) + (n(p, "layers") - 1) * separable(o) + (i !== o || p.stride !== 1 ? convNorm(i, o, 1) : 0);
    },
    summary: (p) => `${p.filters} filters, ${p.layers} deep${p.stride === 1 ? "" : `, step ${p.stride}`}`,
    ...code((c) => emit(c, "XceptionBlock", "xception_block", `${c.p.filters}, depth=${c.p.layers}, stride=${c.p.stride}`, ["squeeze", "xception"])),
  },
  {
    type: "ShuffleUnit",
    stem: "shuffle",
    label: "Shuffle Unit",
    category: "conv",
    what: "Works on half the channels, keeps the other half, then shuffles the two together.",
    why: "Half the work is free, and shuffling lets the halves share. ShuffleNet is among the fastest on phones.",
    analogy: "Dealing a deck into two piles, working on one, and shuffling them back.",
    fields: [num("filters", "Filters", "How many channels come out. Must be even.", 2, 2048), STRIDE],
    defaults: { filters: 32, stride: 1 },
    infer: ([t], p) => {
      const bad = need("Shuffle Unit", t, [3], MAPS);
      if (bad) return bad;
      if (n(p, "filters") % 2) return { error: "Shuffle Unit needs an even number of filters, to split them in half.", fix: { kind: "set", key: "filters", value: n(p, "filters") + 1, label: `Use ${n(p, "filters") + 1}` } };
      return { out: { shape: [n(p, "filters"), ...shrink(t.shape.slice(1), n(p, "stride"))] } };
    },
    params: ([t], p) => {
      const [i, c] = [t.shape[0], n(p, "filters") / 2];
      const split = p.stride === 1 && i === 2 * c;
      return convNorm(split ? c : i, c, 1) + 11 * c + convNorm(c, c, 1) + (split ? 0 : 11 * i + convNorm(i, c, 1));
    },
    summary: (p) => `${p.filters} filters${p.stride === 1 ? "" : `, step ${p.stride}`}`,
    ...code((c) => emit(c, "ShuffleUnit", "shuffle_unit", `${c.p.filters}, stride=${c.p.stride}`, ["squeeze", "shuffle"])),
  },
  {
    type: "ConvMixerBlock",
    stem: "conv_mixer",
    label: "ConvMixer Block",
    category: "conv",
    what: "One large filter per channel with a shortcut, then a 1×1 convolution to mix the channels.",
    why: "Asks if vision transformers work because of the patches, not the attention. Three lines of code, strong results.",
    analogy: "Stripping a recipe down to two steps and finding it still tastes great.",
    fields: [oddKernel("Width of the square each channel is filtered with. The paper uses 7 to 9.")],
    defaults: { kernel: "7" },
    infer: ([t]) => need("ConvMixer Block", t, [3], MAPS) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = t.shape[0];
      return d * n(p, "kernel") ** 2 + d + 2 * d + denseParams(d, d) + 2 * d;
    },
    summary: (p) => `${p.kernel}×${p.kernel}`,
    ...code((c) => emit(c, "ConvMixerBlock", "conv_mixer_block", `kernel=${c.p.kernel}`, ["conv_mixer"])),
  },
  {
    type: "PoolFormerBlock",
    stem: "pool_former",
    label: "PoolFormer Block",
    category: "conv",
    what: "A transformer block where plain average pooling takes the place of attention.",
    why: "Shows that the shape of the block matters more than the clever part inside it.",
    analogy: "Swapping the star player for a rookie and still winning.",
    fields: [num("ratio", "Widen by", "How much wider the dense part gets inside.", 1, 8)],
    defaults: { ratio: 4 },
    infer: ([t]) => need("PoolFormer Block", t, [3], MAPS) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, r] = [t.shape[0], n(p, "ratio")];
      return 4 * d + denseParams(d, r * d) + denseParams(r * d, d) + 2 * d;
    },
    summary: (p) => `${p.ratio}× wide inside`,
    ...code((c) => emit(c, "PoolFormerBlock", "pool_former_block", `ratio=${c.p.ratio}`, ["pool_former"])),
  },
  {
    type: "AttentionCSP",
    stem: "area_attention",
    label: "CSP Attention",
    category: "conv",
    what: "Lets every spot in the picture look at every other spot, but only with half the channels.",
    why: "Attention sees the whole scene at once; using half the channels keeps it fast. YOLO11 has one near the end.",
    analogy: "Half the crew scans the horizon while the other half keeps working.",
    fields: [num("depth", "Rounds", "How many attention steps run in a row.", 1, 6)],
    defaults: { depth: 1 },
    infer: ([t]) => {
      const bad = need("CSP Attention", t, [3], MAPS);
      if (bad) return bad;
      return t.shape[0] < 4 ? { error: `CSP Attention needs at least 4 channels, but it is receiving ${t.shape[0]}.` } : { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const [half, heads] = attentionSizes(t.shape[0]);
      const keys = 2 * heads * Math.floor(half / heads / 2);
      const look = convNorm(half, half + keys, 1) + convNorm(half, half, 1) + 11 * half;
      return convNorm(t.shape[0], 2 * half, 1) + convNorm(2 * half, t.shape[0], 1) + n(p, "depth") * (look + convNorm(half, 2 * half, 1) + convNorm(2 * half, half, 1));
    },
    summary: (p) => `${p.depth} round${p.depth === 1 ? "" : "s"}`,
    ...code((c) => emit(c, "CSPAttention", "csp_attention", `heads=${attentionSizes(c.ins[0].shape[0])[1]}, depth=${c.p.depth}`, ["squeeze", "conv_block", "csp_attention"])),
  },
  {
    type: "CBAM",
    stem: "cbam",
    label: "Channel and Place Attention",
    category: "conv",
    what: "Turns each channel up or down, then does the same for each place in the picture.",
    why: "Squeeze and Excite only says which patterns matter. This also says where to look. This is CBAM.",
    analogy: "Choosing which instruments to listen to, then which side of the stage.",
    fields: [num("ratio", "Squeeze by", "How much smaller the middle is. The paper uses 16.", 1, 64)],
    defaults: { ratio: 16 },
    infer: ([t]) => need("Channel and Place Attention", t, [3], MAPS) ?? { out: { shape: t.shape } },
    params: ([t], p) => cbamParams(t.shape[0], n(p, "ratio")),
    summary: (p) => `squeezed ${p.ratio}×`,
    ...code((c) => emit(c, "CBAM", "channel_and_place", `${Math.max(1, Math.floor(c.ins[0].shape[0] / n(c.p, "ratio")))}`, ["squeeze", "cbam"])),
  },
  {
    type: "GhostUnit",
    stem: "ghost",
    label: "Ghost Unit",
    category: "conv",
    what: "Makes half of its channels the normal way and derives the other half from them with tiny filters.",
    why: "Many channels in a network look like copies of each other, so it makes the copies cheaply. This is GhostNet.",
    analogy: "Painting one portrait and making prints of it instead of painting it twice.",
    fields: [FILTERS, num("inner", "Inner channels", "How many channels it works with inside.", 2, 4096), oddKernel("Width of the filter that is used when the image is halved."), STRIDE, { kind: "toggle", key: "squeeze", label: "Squeeze and excite", help: "Turns whole channels up or down in the middle." }],
    defaults: { filters: 24, inner: 48, kernel: "3", stride: 1, squeeze: false },
    infer: ([t], p) => need("Ghost Unit", t, [3], MAPS) ?? { out: { shape: [n(p, "filters"), ...shrink(t.shape.slice(1), n(p, "stride"))] } },
    params: ([t], p) => {
      const [i, m, o] = [t.shape[0], n(p, "inner"), n(p, "filters")];
      const alone = (c: number) => c * n(p, "kernel") ** 2 + 2 * c;
      const ghost = (from: number, to: number) => convNorm(from, Math.ceil(to / 2), 1) + 11 * Math.ceil(to / 2);
      return ghost(i, m) + ghost(m, o) + (p.stride === 1 ? 0 : alone(m)) + (p.squeeze ? squeezeParams(m, byFour(m / 4)) : 0) + (i === o && p.stride === 1 ? 0 : alone(i) + convNorm(i, o, 1));
    },
    summary: (p) => `${p.filters} filters${p.stride === 1 ? "" : `, step ${p.stride}`}`,
    ...code((c) => emit(c, "GhostUnit", "ghost_unit", `${c.p.filters}, inner=${c.p.inner}, kernel=${c.p.kernel}, stride=${c.p.stride}, squeeze=${c.p.squeeze ? byFour(n(c.p, "inner") / 4) : 0}`, ["squeeze", "ghost"])),
  },
  {
    type: "RepVGGBlock",
    stem: "repvgg",
    label: "RepVGG Block",
    category: "conv",
    what: "Trains a 3×3 filter, a 1×1 filter and a shortcut side by side, and adds them up.",
    why: "After training, all three can be merged into one 3×3 filter. You get ResNet training with VGG speed.",
    analogy: "Scaffolding that comes down once the building stands.",
    fields: [FILTERS, STRIDE],
    defaults: { filters: 32, stride: 1 },
    infer: ([t], p) => need("RepVGG Block", t, [3], MAPS) ?? { out: { shape: [n(p, "filters"), ...shrink(t.shape.slice(1), n(p, "stride"))] } },
    params: ([t], p) => convNorm(t.shape[0], n(p, "filters"), 3) + convNorm(t.shape[0], n(p, "filters"), 1) + (t.shape[0] === p.filters && p.stride === 1 ? 2 * t.shape[0] : 0),
    summary: (p) => `${p.filters} filters${p.stride === 1 ? "" : `, step ${p.stride}`}`,
    ...code((c) => emit(c, "RepVGGBlock", "repvgg_block", `${c.p.filters}, stride=${c.p.stride}`, ["squeeze", "repvgg"])),
  },
  {
    type: "FocalBlock",
    stem: "focal",
    label: "Focal Block",
    category: "conv",
    what: "Gathers the surroundings of each pixel in growing circles, then lets each pixel choose how much of each to use.",
    why: "Does the job of attention with small filters and no comparing of pixels. This is FocalNet.",
    analogy: "Reading a word, then the sentence, then the page, and using whichever helps.",
    fields: [num("levels", "Circles", "How many filter sizes are used: 3, 5, 7 and so on. The whole picture comes on top.", 1, 5)],
    defaults: { levels: 2 },
    infer: ([t]) => need("Focal Block", t, [3], MAPS) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, levels] = [t.shape[0], n(p, "levels")];
      const filters = Array.from({ length: levels }, (_, l) => d * (3 + 2 * l) ** 2).reduce((a, b) => a + b, 0);
      return 4 * d + denseParams(d, 2 * d + levels + 1) + filters + 2 * denseParams(d, d) + denseParams(d, 4 * d) + denseParams(4 * d, d);
    },
    summary: (p) => `${p.levels} circle${p.levels === 1 ? "" : "s"}`,
    ...code((c) => emit(c, "FocalBlock", "focal_block", `levels=${c.p.levels}`, ["focal"])),
  },
  {
    type: "NAFBlock",
    stem: "naf",
    label: "NAF Block",
    category: "conv",
    what: "Splits its channels in half and multiplies the halves, where other blocks would use an activation.",
    why: "Repairs blurry and noisy photos with no activation function at all. This is NAFNet.",
    analogy: "Two rough sketches that make a clear picture when you lay one over the other.",
    fields: [],
    defaults: {},
    infer: ([t]) => need("NAF Block", t, [3], MAPS) ?? { out: { shape: t.shape } },
    params: ([t]) => 7 * t.shape[0] ** 2 + 33 * t.shape[0],
    summary: () => "",
    ...code((c) => emit(c, "NAFBlock", "naf_block", "", ["naf"])),
  },
  {
    type: "StarBlock",
    stem: "star",
    label: "Star Block",
    category: "conv",
    what: "Widens the channels twice, separately, and multiplies the two results.",
    why: "Multiplying makes every pair of channels interact, so a small network acts like a much wider one. This is StarNet.",
    analogy: "Asking two people the same question and trusting what both insist on.",
    fields: [num("ratio", "Widen by", "How much wider it gets inside. The paper uses 4.", 1, 8)],
    defaults: { ratio: 4 },
    infer: ([t]) => need("Star Block", t, [3], MAPS) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, wide] = [t.shape[0], t.shape[0] * n(p, "ratio")];
      return 2 * 50 * d + 4 * d + 2 * denseParams(d, wide) + denseParams(wide, d);
    },
    summary: (p) => `${p.ratio}× wide inside`,
    ...code((c) => emit(c, "StarBlock", "star_block", `ratio=${c.p.ratio}`, ["star"])),
  },
  {
    type: "PixelShuffle",
    stem: "pixel_shuffle",
    label: "Pixel Shuffle",
    category: "pool",
    what: "Makes the picture larger by laying channels out next to each other as pixels.",
    why: "All the work before it can happen on the small picture, which is fast. Used to sharpen photos and video.",
    analogy: "Dealing a stack of cards out into a grid.",
    fields: [num("scale", "Times larger", "2 doubles the width and height, and needs four channels for each one that comes out.", 2, 8)],
    defaults: { scale: 2 },
    infer: ([t], p) => {
      const bad = need("Pixel Shuffle", t, [3], MAPS);
      if (bad) return bad;
      const r = n(p, "scale");
      const [c, h, w] = t.shape;
      if (c % (r * r)) {
        const fits = [2, 3, 4, 5, 6, 7, 8].find((s) => c % (s * s) === 0);
        return { error: `To grow ${r} times it needs a number of channels that divides by ${r * r}, but it is receiving ${c}.`, fix: fits ? { kind: "set", key: "scale", value: fits, label: `Grow ${fits} times` } : { kind: "swap", type: "UpConv", label: "Use Up Convolution instead" } };
      }
      if (h * r > 1024 || w * r > 1024) return { error: `That would make ${h * r}×${w * r} maps, which is too large.`, fix: { kind: "remove", label: "Remove this layer" } };
      return { out: { shape: [c / (r * r), h * r, w * r] } };
    },
    params: () => 0,
    summary: (p) => `${p.scale}× larger`,
    torch: (c) => torchModule(c, `nn.PixelShuffle(${c.p.scale})`),
    keras: (c) => ({ lines: [`${c.out} = pixel_shuffle(${c.xs[0]}, ${c.p.scale})`], helpers: ["pixel_shuffle"] }),
  },
  {
    type: "UpConv",
    stem: "up",
    label: "Up Convolution",
    category: "conv",
    what: "Paints a small patch for every pixel, which makes the image larger.",
    why: "The learned opposite of pooling. U-Net uses it to get back to full size.",
    analogy: "Stamping a picture from a small plan.",
    fields: [FILTERS, num("scale", "Times larger", "2 doubles the width and height.", 2, 8)],
    defaults: { filters: 32, scale: 2 },
    infer: ([t], p) => {
      const bad = need("Up Convolution", t, [3], MAPS);
      if (bad) return bad;
      const shape = [n(p, "filters"), ...t.shape.slice(1).map((s) => s * n(p, "scale"))];
      if (shape[1] > 1024 || shape[2] > 1024) return { error: `That would make ${shape[1]}×${shape[2]} maps, which is too large.`, fix: { kind: "remove", label: "Remove this layer" } };
      return { out: { shape } };
    },
    params: ([t], p) => denseParams(t.shape[0] * n(p, "scale") ** 2, n(p, "filters")),
    summary: (p) => `${p.filters} filters, ${p.scale}× larger`,
    torch: (c) => torchModule(c, `nn.ConvTranspose2d(${c.ins[0].shape[0]}, ${c.p.filters}, kernel_size=${c.p.scale}, stride=${c.p.scale})`),
    keras: (c) => kerasLayer(c, `layers.Conv2DTranspose(${c.p.filters}, ${c.p.scale}, strides=${c.p.scale})`),
  },
  {
    type: "LocalNorm",
    stem: "local_norm",
    label: "Local Norm",
    category: "regularize",
    slim: true,
    what: "Quiets a channel when its neighbors are loud at the same spot.",
    why: "Local response normalization, used by AlexNet in 2012. Batch Norm has replaced it since.",
    analogy: "Lowering your voice when the next table is shouting.",
    fields: [],
    defaults: {},
    infer: ([t]) => need("Local Norm", t, [3], MAPS) ?? { out: { shape: t.shape } },
    params: () => 0,
    summary: () => "",
    // PyTorch divides alpha by the size, so 5e-4 here is the 1e-4 in the paper.
    torch: (c) => torchModule(c, "nn.LocalResponseNorm(5, alpha=5e-4, beta=0.75, k=2)"),
    keras: (c) => ({ lines: [`${c.out} = local_response_norm(${c.xs[0]})`], helpers: ["local_norm"] }),
  },
  {
    type: "Noise",
    stem: "noise",
    label: "Noise",
    category: "regularize",
    slim: true,
    what: "Adds random grain to everything that passes through.",
    why: "Put it right after the input and rebuild the original: the network learns to clean pictures. Image generators are trained this way.",
    analogy: "Practicing on a radio with static.",
    fields: [{ kind: "number", key: "amount", label: "Strength", help: "0.1 is light grain. 1 hides nearly everything.", min: 0.01, max: 3, step: 0.05 }],
    defaults: { amount: 0.5 },
    infer: ([t]) => (t.tokens ? { error: "Noise works on numbers, not on words or letters.", fix: { kind: "remove", label: "Remove this layer" } } : { out: { shape: t.shape } }),
    params: () => 0,
    summary: (p) => `${p.amount}`,
    torch: (c) => ({ init: [], forward: [`${c.out} = ${c.xs[0]} + ${c.p.amount} * torch.randn_like(${c.xs[0]})`] }),
    keras: (c) => ({ ...kerasLayer(c, `Noise(${c.p.amount})`), helpers: ["noise"] }),
  },
  {
    type: "MixerBlock",
    stem: "mixer",
    label: "Mixer Block",
    category: "sequence",
    what: "One small dense network mixes the steps, a second one mixes the features.",
    why: "Reads pictures with no convolution and no attention at all, and still does well. This is MLP-Mixer.",
    analogy: "Reading a table down the columns, then across the rows.",
    fields: [num("tokens", "Across steps", "Inner size of the network that mixes steps.", 1, 2048), num("channels", "Across features", "Inner size of the network that mixes features.", 1, 4096)],
    defaults: { tokens: 64, channels: 256 },
    peeks: () => true,
    peekFix: { kind: "swap", type: "CausalAttention", label: "Use GPT-2 Attention instead" },
    infer: ([t]) => need("Mixer Block", t, [2], "a sequence (steps×features)", { kind: "insert", type: "PatchEmbed", label: "Add Patches before it" }) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [s, d] = t.shape;
      return 4 * d + denseParams(s, n(p, "tokens")) + denseParams(n(p, "tokens"), s) + denseParams(d, n(p, "channels")) + denseParams(n(p, "channels"), d);
    },
    summary: (p) => `${p.tokens} and ${p.channels} inside`,
    torch: (c) => ({ ...torchModule(c, `MixerBlock(${c.ins[0].shape.join(", ")}, ${c.p.tokens}, ${c.p.channels})`), helpers: ["mixer"] }),
    keras: (c) => ({ ...kerasLayer(c, `mixer_block(${c.ins[0].shape.join(", ")}, ${c.p.tokens}, ${c.p.channels})`), helpers: ["mixer"] }),
  },
];

/** Rebuilding an image from maps of the same size needs only a 1×1 convolution, not a Flatten. */
export const sameSize = (maps: number[], image: number[]) => maps.length === 3 && image.length === 3 && product(maps.slice(1)) > 1 && maps[1] === image[1] && maps[2] === image[2];
