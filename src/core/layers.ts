/**
 * Single source of truth for every layer: settings, shape rule, parameter
 * count, and the PyTorch / Keras code it turns into. scripts/check_exports.py
 * runs that code for real and compares it with the shapes and counts here.
 */
import {
  FLATTEN_FIX,
  convNorm,
  denseParams,
  fmt,
  half,
  headsError,
  kerasLayer,
  last,
  loopHeads,
  n,
  need,
  num,
  oddKernel,
  product,
  py,
  tokensError,
  torchModule,
  transformerLayerParams,
  type Category,
  type LayerDef,
} from "./kit";
import { LLM_DEFS } from "./llm";
import { MIXING_DEFS } from "./mixing";
import { FRONTIER_DEFS } from "./frontier";
import { RECENT_DEFS } from "./recent";
import { CLASSICS_DEFS } from "./classics";
import { MOBILES_DEFS } from "./mobiles";
import { SEGMENT_DEFS } from "./segment";
import { DETECT_DEFS } from "./detect";
import { GENERATE_DEFS } from "./generate";
import { PYRAMIDS_DEFS } from "./pyramids";
import { HYBRIDS_DEFS } from "./hybrids";
import { DYNAMIC_DEFS } from "./dynamic";
import { FREQUENCY_DEFS } from "./frequency";
import { SPEECH_DEFS } from "./speech";
import { RECURRENT_DEFS } from "./recurrent";
import { ENCODERS_DEFS } from "./encoders";
import { CHATLMS_DEFS } from "./chatlms";
import { NEWLMS_DEFS } from "./newlms";
import { LONGTERM_DEFS } from "./longterm";
import { STATESPACE_DEFS } from "./statespace";
import { TABULAR_DEFS } from "./tabular";
import { FORECAST_DEFS } from "./forecast";
import { VALUES_DEFS } from "./values";
import { POLICIES_DEFS } from "./policies";
import { ROBOTS_DEFS } from "./robots";
import { TOGETHER_DEFS } from "./together";
import { SCIENCE_DEFS } from "./science";
import { SEERS_DEFS } from "./seers";
import { IMAGEGEN_DEFS } from "./imagegen";
import { REALTIME_DEFS } from "./realtime";
import { WORLDS_DEFS } from "./worlds";
import { VLAS_DEFS } from "./vlas";
import { EFFICIENT_DEFS } from "./efficient";
import { BYTELMS_DEFS } from "./bytelms";
import { LOOPING_DEFS } from "./looping";
import { FOUNDATION_DEFS } from "./foundation";
import { BACKBONES_DEFS } from "./backbones";
import { PICTURES_DEFS } from "./pictures";
import { ATTENTION_DEFS } from "./attention";
import { MEMORY_DEFS } from "./memory";
import { VISION_DEFS, sameSize } from "./vision";
import type { LayerType, Params } from "./types";

export * from "./kit";

function activation(
  type: LayerType,
  label: string,
  torch: string,
  keras: string,
  text: { what: string; why: string; analogy: string },
): LayerDef {
  return {
    type,
    stem: type.toLowerCase(),
    label,
    category: "activation",
    slim: true,
    ...text,
    fields: [],
    defaults: {},
    infer: ([t]) => (t.tokens ? tokensError(label) : { out: { shape: t.shape } }),
    params: () => 0,
    summary: () => "",
    torch: (c) => torchModule(c, torch),
    keras: (c) => kerasLayer(c, keras),
  };
}

function pool(type: "MaxPool2d" | "AvgPool2d", label: string, keras: string, text: { what: string; why: string; analogy: string }): LayerDef {
  return {
    type,
    stem: "pool",
    label,
    category: "pool",
    ...text,
    fields: [
      num("size", "Window", "Size of the square each value is taken from.", 2, 8),
      num("stride", "Step", "How far the window moves. Usually the same as the window.", 1, 8),
    ],
    defaults: { size: 2, stride: 2 },
    infer: ([t], p) => {
      const bad = need(label, t, [3], "feature maps (channels×height×width)");
      if (bad) return bad;
      const [c, h, w] = t.shape;
      const dim = (s: number) => Math.floor((s - n(p, "size")) / n(p, "stride")) + 1;
      if (dim(h) < 1 || dim(w) < 1) {
        return {
          error: `The ${h}×${w} maps are already smaller than the ${n(p, "size")}×${n(p, "size")} window.`,
          fix: { kind: "remove", label: "Remove this layer" },
        };
      }
      return { out: { shape: [c, dim(h), dim(w)] } };
    },
    params: () => 0,
    summary: (p) => `${p.size}×${p.size}`,
    torch: (c) => torchModule(c, `nn.${type}(kernel_size=${c.p.size}, stride=${c.p.stride})`),
    keras: (c) => kerasLayer(c, `layers.${keras}(${c.p.size}, strides=${c.p.stride})`),
  };
}

function recurrent(type: "LSTM" | "GRU", gates: number, text: { what: string; why: string; analogy: string }): LayerDef {
  return {
    type,
    stem: type.toLowerCase(),
    label: type,
    category: "sequence",
    ...text,
    peeks: (p) => Boolean(p.bidirectional),
    peekFix: { kind: "set", key: "bidirectional", value: false, label: "Read one way only" },
    fields: [
      num("hidden", "Memory size", "How many numbers it remembers between steps.", 1, 1024),
      num("layers", "Stacked layers", "Depth of the recurrent stack.", 1, 4),
      { kind: "toggle", key: "bidirectional", label: "Read both ways", help: "Also reads the sequence backwards. Doubles the output." },
      {
        kind: "select",
        key: "output",
        label: "Output",
        help: "The last step summarizes the whole sequence. Every step keeps it a sequence.",
        options: [
          { value: "last", label: "Last step" },
          { value: "all", label: "Every step" },
        ],
      },
    ],
    defaults: { hidden: 64, layers: 1, bidirectional: false, output: "last" },
    infer: ([t], p, ctx) => {
      const bad = need(type, t, [2], "a sequence (steps×features)");
      if (bad) return bad;
      if (ctx.task === "write" && p.output !== "all") {
        return { error: `${type} only passes on its last step, but writing needs a guess at every step.`, fix: { kind: "set", key: "output", value: "all", label: "Pass on every step" } };
      }
      const width = n(p, "hidden") * (p.bidirectional ? 2 : 1);
      return { out: { shape: p.output === "all" ? [t.shape[0], width] : [width] } };
    },
    params: ([t], p) => {
      const h = n(p, "hidden");
      const dirs = p.bidirectional ? 2 : 1;
      let total = 0;
      for (let i = 0; i < n(p, "layers"); i++) {
        const inF = i === 0 ? last(t.shape) : h * dirs;
        total += dirs * gates * ((inF + h) * h + 2 * h);
      }
      return total;
    },
    summary: (p) => `${p.hidden} units${p.bidirectional ? ", both ways" : ""}`,
    torch: (c) => {
      const hidden = type === "LSTM" ? "(hidden, _)" : "hidden";
      const forward =
        c.p.output === "all"
          ? [`${c.out}, _ = self.${c.name}(${c.xs[0]})`]
          : [
              `_, ${hidden} = self.${c.name}(${c.xs[0]})`,
              c.p.bidirectional
                ? `${c.out} = torch.cat([hidden[-2], hidden[-1]], dim=1)  # last step, both directions`
                : `${c.out} = hidden[-1]  # last step`,
            ];
      return {
        init: [
          `self.${c.name} = nn.${type}(${last(c.ins[0].shape)}, ${c.p.hidden}, num_layers=${c.p.layers}, bidirectional=${py(Boolean(c.p.bidirectional))}, batch_first=True)`,
        ],
        forward,
      };
    },
    keras: (c) => {
      const count = n(c.p, "layers");
      const lines: string[] = [];
      for (let i = 0; i < count; i++) {
        const seq = i < count - 1 || c.p.output === "all";
        const cell = `layers.${type}(${c.p.hidden}, return_sequences=${py(seq)})`;
        lines.push(`${c.out} = ${c.p.bidirectional ? `layers.Bidirectional(${cell})` : cell}(${i === 0 ? c.xs[0] : c.out})`);
      }
      return { lines };
    },
  };
}

function transformer(type: "TransformerEncoder" | "TransformerDecoder", label: string, causal: boolean, text: { what: string; why: string; analogy: string }): LayerDef {
  return {
    type,
    stem: causal ? "gpt" : "encoder",
    label,
    category: "sequence",
    ...text,
    peeks: () => !causal,
    peekFix: { kind: "swap", type: "TransformerDecoder", label: "Use a Causal Transformer" },
    fields: [
      num("heads", "Heads", "Attention patterns learned side by side.", 1, 16),
      num("ff", "Inner size", "Width of the dense layer inside each block.", 4, 4096),
      num("layers", "Blocks", "How many blocks are stacked.", 1, 12),
    ],
    defaults: { heads: 4, ff: 128, layers: 2 },
    infer: ([t], p) =>
      need(label, t, [2], "a sequence (steps×features)") ??
      headsError(label, last(t.shape), n(p, "heads")) ?? { out: { shape: t.shape } },
    params: ([t], p) => n(p, "layers") * transformerLayerParams(last(t.shape), n(p, "ff")),
    summary: (p) => `${p.layers} blocks, ${p.heads} heads`,
    state: causal ? (d, p) => ({ perStep: 2 * d * n(p, "layers") }) : undefined,
    torch: (c) => ({
      init: [
        `self.${c.name} = nn.TransformerEncoder(`,
        `    nn.TransformerEncoderLayer(${last(c.ins[0].shape)}, nhead=${c.p.heads}, dim_feedforward=${c.p.ff}, batch_first=True),`,
        `    num_layers=${c.p.layers},`,
        `)`,
      ],
      forward: causal
        ? [
            `mask = nn.Transformer.generate_square_subsequent_mask(${c.xs[0]}.size(1), device=${c.xs[0]}.device)`,
            `${c.out} = self.${c.name}(${c.xs[0]}, mask=mask, is_causal=True)  # each step only sees the past`,
          ]
        : [`${c.out} = self.${c.name}(${c.xs[0]})`],
    }),
    keras: (c) => ({
      helpers: ["transformer"],
      lines: [
        ...(c.out === c.xs[0] ? [] : [`${c.out} = ${c.xs[0]}`]),
        `for _ in range(${c.p.layers}):`,
        `    ${c.out} = transformer_block(${last(c.ins[0].shape)}, ${c.p.heads}, ${c.p.ff}, causal=${py(causal)})(${c.out})`,
      ],
    }),
  };
}

const DEFS: LayerDef[] = [
  {
    type: "Input",
    stem: "input",
    label: "Input",
    category: "io",
    what: "Where your data enters. Its shape comes from the dataset you pick.",
    why: "Every later layer is sized from this one, so you never have to work out sizes by hand.",
    analogy: "The loading dock: it decides what size of box the rest of the building handles.",
    fields: [],
    defaults: {},
    infer: (_ins, _p, ctx) => ({ out: ctx.input }),
    params: () => 0,
    summary: () => "",
    torch: () => ({ init: [], forward: [] }),
    keras: () => ({ lines: [] }),
  },
  {
    type: "Conv2d",
    stem: "conv",
    label: "Conv 2D",
    category: "conv",
    what: "Slides small filters across an image. Each filter lights up where it finds its pattern.",
    why: "One filter is reused everywhere, so it learns edges and textures with very few weights.",
    analogy: "Running a magnifying glass over a photo, looking for one thing at a time.",
    fields: [
      num("filters", "Filters", "How many different patterns to look for.", 1, 2048),
      num("kernel", "Filter size", "Width of the square each filter sees.", 1, 11),
      num("stride", "Step", "How far the filter moves. 2 halves the image.", 1, 4),
      num("padding", "Padding", "Blank border. Half the filter size keeps the image the same size.", 0, 8),
      num("groups", "Groups", "Splits the channels into groups that do not see each other. AlexNet used 2 to fit on two graphics cards.", 1, 512),
    ],
    defaults: { filters: 16, kernel: 3, stride: 1, padding: 1, groups: 1 },
    infer: ([t], p) => {
      const bad = need("Conv 2D", t, [3], "an image or feature maps (channels×height×width)");
      if (bad) return bad;
      if (t.shape[0] % n(p, "groups") || n(p, "filters") % n(p, "groups")) {
        return { error: `${t.shape[0]} channels in and ${p.filters} out cannot both be split into ${p.groups} groups.`, fix: { kind: "set", key: "groups", value: 1, label: "Use one group" } };
      }
      const dim = (s: number) => Math.floor((s + 2 * n(p, "padding") - n(p, "kernel")) / n(p, "stride")) + 1;
      const [, h, w] = t.shape;
      if (dim(h) < 1 || dim(w) < 1) {
        return {
          error: `A ${p.kernel}×${p.kernel} filter does not fit in ${h}×${w} maps.`,
          fix: { kind: "set", key: "padding", value: Math.min(8, Math.floor(n(p, "kernel") / 2)), label: "Add padding" },
        };
      }
      return { out: { shape: [n(p, "filters"), dim(h), dim(w)] } };
    },
    params: ([t], p) => denseParams((t.shape[0] / n(p, "groups")) * n(p, "kernel") ** 2, n(p, "filters")),
    summary: (p) => `${p.filters} filters, ${p.kernel}×${p.kernel}`,
    torch: (c) =>
      torchModule(c, `nn.Conv2d(${c.ins[0].shape[0]}, ${c.p.filters}, kernel_size=${c.p.kernel}, stride=${c.p.stride}, padding=${c.p.padding}${c.p.groups === 1 ? "" : `, groups=${c.p.groups}`})`),
    keras: (c) => {
      const same = c.p.stride === 1 && 2 * n(c.p, "padding") === n(c.p, "kernel") - 1;
      const pad = n(c.p, "padding") > 0 && !same;
      return {
        lines: [
          ...(pad ? [`${c.out} = layers.ZeroPadding2D(${c.p.padding})(${c.xs[0]})`] : []),
          `${c.out} = layers.Conv2D(${c.p.filters}, ${c.p.kernel}, strides=${c.p.stride}, padding="${same ? "same" : "valid"}"${c.p.groups === 1 ? "" : `, groups=${c.p.groups}`})(${pad ? c.out : c.xs[0]})`,
        ],
      };
    },
  },
  {
    type: "Conv1d",
    stem: "conv",
    label: "Conv 1D",
    category: "conv",
    what: "Slides filters along a sequence to find short local patterns.",
    why: "A fast way to spot shapes in signals or short phrases in text.",
    analogy: "Listening to a song a few notes at a time.",
    peeks: (p) => n(p, "kernel") > 1,
    fields: [
      num("filters", "Filters", "How many different patterns to look for.", 1, 512),
      num("kernel", "Filter size", "How many steps each filter sees at once.", 1, 31),
      num("stride", "Step", "How far the filter moves.", 1, 8),
      num("padding", "Padding", "Blank steps added at both ends.", 0, 15),
    ],
    defaults: { filters: 32, kernel: 5, stride: 1, padding: 2 },
    infer: ([t], p) => {
      const bad = need("Conv 1D", t, [2], "a sequence (steps×features)");
      if (bad) return bad;
      const len = Math.floor((t.shape[0] + 2 * n(p, "padding") - n(p, "kernel")) / n(p, "stride")) + 1;
      if (len < 1) {
        return {
          error: `A filter of ${p.kernel} steps does not fit in a sequence of ${t.shape[0]}.`,
          fix: { kind: "set", key: "padding", value: Math.floor(n(p, "kernel") / 2), label: "Add padding" },
        };
      }
      return { out: { shape: [len, n(p, "filters")] } };
    },
    params: ([t], p) => denseParams(t.shape[1] * n(p, "kernel"), n(p, "filters")),
    summary: (p) => `${p.filters} filters, ${p.kernel} wide`,
    torch: (c) => ({
      init: [`self.${c.name} = nn.Conv1d(${c.ins[0].shape[1]}, ${c.p.filters}, kernel_size=${c.p.kernel}, stride=${c.p.stride}, padding=${c.p.padding})`],
      forward: [`${c.out} = self.${c.name}(${c.xs[0]}.transpose(1, 2)).transpose(1, 2)  # Conv1d wants features first`],
    }),
    keras: (c) => {
      const same = c.p.stride === 1 && 2 * n(c.p, "padding") === n(c.p, "kernel") - 1;
      const pad = n(c.p, "padding") > 0 && !same;
      return {
        lines: [
          ...(pad ? [`${c.out} = layers.ZeroPadding1D(${c.p.padding})(${c.xs[0]})`] : []),
          `${c.out} = layers.Conv1D(${c.p.filters}, ${c.p.kernel}, strides=${c.p.stride}, padding="${same ? "same" : "valid"}")(${pad ? c.out : c.xs[0]})`,
        ],
      };
    },
  },
  {
    type: "ConvBlock",
    stem: "block",
    label: "Conv Block",
    category: "conv",
    what: "A convolution, a batch norm and a SiLU in one step.",
    why: "This trio is what YOLO models are built from. A step of 2 halves the maps.",
    analogy: "A set menu: the three things you would order together anyway.",
    fields: [
      num("filters", "Filters", "How many different patterns to look for.", 1, 512),
      oddKernel("Width of the square each filter sees."),
      num("stride", "Step", "How far the filter moves. 2 halves the image.", 1, 4),
    ],
    defaults: { filters: 32, kernel: "3", stride: 1 },
    infer: ([t], p) =>
      need("Conv Block", t, [3], "an image or feature maps (channels×height×width)") ?? {
        out: { shape: [n(p, "filters"), ...t.shape.slice(1).map((s) => Math.ceil(s / n(p, "stride")))] },
      },
    params: ([t], p) => convNorm(t.shape[0], n(p, "filters"), n(p, "kernel")),
    summary: (p) => `${p.filters} filters, ${p.kernel}×${p.kernel}${p.stride === 1 ? "" : `, step ${p.stride}`}`,
    torch: (c) => ({ ...torchModule(c, `conv_block(${c.ins[0].shape[0]}, ${c.p.filters}, ${c.p.kernel}, ${c.p.stride})`), helpers: ["conv_block"] }),
    keras: (c) => ({ ...kerasLayer(c, `conv_block(${c.p.filters}, ${c.p.kernel}, ${c.p.stride})`), helpers: ["conv_block"] }),
  },
  {
    type: "DepthwiseConv",
    stem: "depthwise",
    label: "Depthwise Conv",
    category: "conv",
    what: "Filters each channel on its own, then mixes the channels with a 1×1 convolution.",
    why: "Does nearly the work of a normal convolution with a fraction of the weights. MobileNet runs on phones because of it.",
    analogy: "Each musician practices alone, then the band plays together.",
    fields: [
      num("filters", "Filters", "How many channels come out of the mix.", 1, 512),
      oddKernel("Width of the square each channel is filtered with."),
      num("stride", "Step", "How far the filter moves. 2 halves the image.", 1, 4),
    ],
    defaults: { filters: 32, kernel: "3", stride: 1 },
    infer: ([t], p) =>
      need("Depthwise Conv", t, [3], "feature maps (channels×height×width)") ?? {
        out: { shape: [n(p, "filters"), ...t.shape.slice(1).map((s) => Math.ceil(s / n(p, "stride")))] },
      },
    params: ([t], p) => t.shape[0] * (n(p, "kernel") ** 2 + 1) + denseParams(t.shape[0], n(p, "filters")),
    summary: (p) => `${p.filters} filters, ${p.kernel}×${p.kernel}${p.stride === 1 ? "" : `, step ${p.stride}`}`,
    torch: (c) => {
      const i = c.ins[0].shape[0];
      return {
        init: [
          `self.${c.name} = nn.Sequential(`,
          `    nn.Conv2d(${i}, ${i}, kernel_size=${c.p.kernel}, stride=${c.p.stride}, padding=${Math.floor(n(c.p, "kernel") / 2)}, groups=${i}),`,
          `    nn.Conv2d(${i}, ${c.p.filters}, kernel_size=1),`,
          `)`,
        ],
        forward: [`${c.out} = self.${c.name}(${c.xs[0]})`],
      };
    },
    keras: (c) => ({
      lines: [
        `${c.out} = layers.DepthwiseConv2D(${c.p.kernel}, strides=${c.p.stride}, padding="same")(${c.xs[0]})`,
        `${c.out} = layers.Conv2D(${c.p.filters}, 1)(${c.out})`,
      ],
    }),
  },
  {
    type: "CSPBlock",
    stem: "csp",
    label: "CSP Block",
    category: "conv",
    what: "Sends half the channels through small skip-connected convolutions, then joins every stage back together.",
    why: "The main block of recent YOLO models (called C2f there). It learns a lot for its size.",
    analogy: "Half the team works on revisions while the other half keeps the original draft.",
    fields: [
      num("filters", "Filters", "How many channels come out.", 2, 512),
      num("depth", "Inner blocks", "How many skip-connected pairs of convolutions are inside.", 1, 6),
    ],
    defaults: { filters: 32, depth: 1 },
    infer: ([t], p) => need("CSP Block", t, [3], "feature maps (channels×height×width)") ?? { out: { shape: [n(p, "filters"), ...t.shape.slice(1)] } },
    params: ([t], p) => {
      const h = half(n(p, "filters"));
      const depth = n(p, "depth");
      return convNorm(t.shape[0], 2 * h, 1) + depth * 2 * convNorm(h, h, 3) + convNorm((2 + depth) * h, n(p, "filters"), 1);
    },
    summary: (p) => `${p.filters} filters, ${p.depth} deep`,
    torch: (c) => ({ ...torchModule(c, `CSPBlock(${c.ins[0].shape[0]}, ${c.p.filters}, depth=${c.p.depth})`), helpers: ["conv_block", "csp"] }),
    keras: (c) => ({ ...kerasLayer(c, `csp_block(${c.p.filters}, depth=${c.p.depth})`), helpers: ["conv_block", "csp"] }),
  },
  pool("MaxPool2d", "Max Pool", "MaxPooling2D", {
    what: "Keeps the strongest value in each small window, shrinking the maps.",
    why: "Cuts the work for later layers and makes small shifts in the image matter less.",
    analogy: "Describing each city block by its tallest building.",
  }),
  pool("AvgPool2d", "Average Pool", "AveragePooling2D", {
    what: "Averages each small window, shrinking the maps smoothly.",
    why: "Gentler than max pooling when overall level matters more than the peak.",
    analogy: "Describing each city block by its average height.",
  }),
  {
    type: "PyramidPool",
    stem: "pyramid",
    label: "Pyramid Pool",
    category: "pool",
    what: "Looks at each spot through small, medium and large windows at once.",
    why: "Helps a detector handle near and far objects. YOLO calls it SPPF.",
    analogy: "Zooming out on a map three times without losing the first view.",
    fields: [],
    defaults: {},
    infer: ([t]) => need("Pyramid Pool", t, [3], "feature maps (channels×height×width)") ?? { out: { shape: t.shape } },
    params: ([t]) => convNorm(t.shape[0], half(t.shape[0]), 1) + convNorm(4 * half(t.shape[0]), t.shape[0], 1),
    summary: () => "three window sizes",
    torch: (c) => ({ ...torchModule(c, `PyramidPool(${c.ins[0].shape[0]})`), helpers: ["conv_block", "pyramid"] }),
    keras: (c) => ({ ...kerasLayer(c, `pyramid_pool(${c.ins[0].shape[0]})`), helpers: ["conv_block", "pyramid"] }),
  },
  {
    type: "Upsample",
    stem: "upsample",
    label: "Upsample",
    category: "pool",
    what: "Makes the maps larger by repeating each value.",
    why: "Brings deep, small maps back to a size where they can join earlier, sharper ones.",
    analogy: "Enlarging a small photo so it lines up with a big one.",
    fields: [num("scale", "Times larger", "How much wider and taller the maps get.", 2, 8)],
    defaults: { scale: 2 },
    infer: ([t], p) => {
      const bad = need("Upsample", t, [3], "feature maps (channels×height×width)");
      if (bad) return bad;
      const [c, h, w] = [t.shape[0], t.shape[1] * n(p, "scale"), t.shape[2] * n(p, "scale")];
      if (Math.max(h, w) > 1024) return { error: `${h}×${w} maps are too large to train on.`, fix: { kind: "remove", label: "Remove this layer" } };
      return { out: { shape: [c, h, w] } };
    },
    params: () => 0,
    summary: (p) => `${p.scale}× larger`,
    torch: (c) => torchModule(c, `nn.Upsample(scale_factor=${c.p.scale})`),
    keras: (c) => kerasLayer(c, `layers.UpSampling2D(${c.p.scale})`),
  },
  {
    type: "GlobalAvgPool",
    stem: "global_pool",
    label: "Global Average",
    category: "pool",
    what: "Averages each channel or feature down to a single number.",
    why: "Turns maps or sequences into a small vector without the huge weight count Flatten causes.",
    analogy: "One overall score per judge instead of the full scorecard.",
    fields: [],
    defaults: {},
    infer: ([t]) =>
      need("Global Average", t, [2, 3], "feature maps or a sequence", { kind: "remove", label: "Remove this layer" }) ?? {
        out: { shape: [t.shape.length === 3 ? t.shape[0] : t.shape[1]] },
      },
    params: () => 0,
    summary: () => "one per channel",
    torch: (c) => ({
      init: [],
      forward: [
        c.ins[0].shape.length === 3
          ? `${c.out} = ${c.xs[0]}.mean(dim=(2, 3))  # average over height and width`
          : `${c.out} = ${c.xs[0]}.mean(dim=1)  # average over steps`,
      ],
    }),
    keras: (c) => kerasLayer(c, `layers.GlobalAveragePooling${c.ins[0].shape.length === 3 ? "2D" : "1D"}()`),
  },
  {
    type: "LastStep",
    stem: "last_step",
    label: "Last Step",
    category: "sequence",
    what: "Keeps only the final step of a sequence and drops the rest.",
    why: "In a network that only looks back, the last step is the only one that has read everything.",
    analogy: "Asking for the verdict once the whole case has been heard.",
    fields: [],
    defaults: {},
    infer: ([t]) => need("Last Step", t, [2], "a sequence (steps×features)", { kind: "remove", label: "Remove this layer" }) ?? { out: { shape: [t.shape[1]] } },
    params: () => 0,
    summary: () => "",
    torch: (c) => ({ init: [], forward: [`${c.out} = ${c.xs[0]}[:, -1]`] }),
    keras: (c) => ({ lines: [`${c.out} = ${c.xs[0]}[:, -1]`] }),
  },
  {
    type: "GlobalMaxPool",
    stem: "global_max",
    label: "Global Max",
    category: "pool",
    what: "Keeps the single strongest value of each channel or feature.",
    why: "Answers whether a pattern showed up anywhere at all. Text networks use it to catch one telling phrase.",
    analogy: "Judging a high jumper by the best jump, not the average.",
    fields: [],
    defaults: {},
    infer: ([t]) =>
      need("Global Max", t, [2, 3], "feature maps or a sequence", { kind: "remove", label: "Remove this layer" }) ?? {
        out: { shape: [t.shape.length === 3 ? t.shape[0] : t.shape[1]] },
      },
    params: () => 0,
    summary: () => "one per channel",
    torch: (c) => ({ init: [], forward: [`${c.out} = ${c.xs[0]}.amax(dim=${c.ins[0].shape.length === 3 ? "(2, 3)" : "1"})  # the strongest value anywhere`] }),
    keras: (c) => kerasLayer(c, `layers.GlobalMaxPooling${c.ins[0].shape.length === 3 ? "2D" : "1D"}()`),
  },
  {
    type: "Flatten",
    stem: "flatten",
    label: "Flatten",
    category: "pool",
    slim: true,
    what: "Unrolls maps or a sequence into one long list of numbers.",
    why: "The final layers read a plain list, not a grid.",
    analogy: "Unrolling a rug into a single thread.",
    fields: [],
    defaults: {},
    infer: ([t]) => (t.tokens ? tokensError("Flatten") : { out: { shape: [product(t.shape)] } }),
    params: () => 0,
    summary: () => "",
    torch: (c) => torchModule(c, "nn.Flatten()"),
    keras: (c) => kerasLayer(c, "layers.Flatten()"),
  },
  {
    type: "Reshape",
    stem: "reshape",
    label: "Reshape",
    category: "pool",
    what: "Repacks the same numbers into image-like maps.",
    why: "Lets a dense layer feed a convolution, as in decoders.",
    analogy: "The same bricks stacked into a different wall.",
    fields: [
      num("channels", "Channels", "New number of channels.", 1, 512),
      num("height", "Height", "New height.", 1, 512),
      num("width", "Width", "New width.", 1, 512),
    ],
    defaults: { channels: 1, height: 28, width: 28 },
    infer: ([t], p) => {
      if (t.tokens) return tokensError("Reshape");
      const shape = [n(p, "channels"), n(p, "height"), n(p, "width")];
      if (product(shape) !== product(t.shape)) {
        return { error: `${fmt(shape)} holds ${product(shape).toLocaleString("en-US")} numbers, but ${product(t.shape).toLocaleString("en-US")} are arriving.` };
      }
      return { out: { shape } };
    },
    params: () => 0,
    summary: (p) => `${p.channels}×${p.height}×${p.width}`,
    torch: (c) => ({
      init: [],
      forward: [`${c.out} = ${c.xs[0]}.reshape(-1, ${c.p.channels}, ${c.p.height}, ${c.p.width})`],
    }),
    keras: (c) => kerasLayer(c, `layers.Reshape((${c.p.height}, ${c.p.width}, ${c.p.channels}))`),
  },
  {
    type: "Linear",
    stem: "dense",
    label: "Dense",
    category: "dense",
    what: "Every output neuron looks at every input number, each with its own weight.",
    why: "Combines everything found so far into higher-level decisions.",
    analogy: "A committee where every member hears all the evidence.",
    fields: [num("units", "Neurons", "How many numbers it outputs.", 1, 4096)],
    defaults: { units: 64 },
    infer: ([t], p) =>
      need("Dense", t, [1, 2], "a list of numbers", FLATTEN_FIX) ?? {
        out: { shape: [...t.shape.slice(0, -1), n(p, "units")] },
      },
    params: ([t], p) => denseParams(last(t.shape), n(p, "units")),
    summary: (p) => `${p.units} neurons`,
    torch: (c) => torchModule(c, `nn.Linear(${last(c.ins[0].shape)}, ${c.p.units})`),
    keras: (c) => kerasLayer(c, `layers.Dense(${c.p.units})`),
  },
  {
    type: "Embedding",
    stem: "embed",
    label: "Embedding",
    category: "sequence",
    what: "Looks up a learned vector for each word.",
    why: "Networks need numbers, and similar words can learn similar vectors.",
    analogy: "A dictionary whose definitions are coordinates.",
    fields: [num("dim", "Vector size", "How many numbers describe each word.", 1, 1024)],
    defaults: { dim: 32 },
    infer: ([t], p) =>
      t.tokens
        ? { out: { shape: [t.shape[0], n(p, "dim")] } }
        : {
            error: "Embedding only reads word ids, so it has to come straight after a text input.",
            fix: { kind: "remove", label: "Remove this layer" },
          },
    params: ([t], p, ctx) => (t.vocab ?? ctx.vocab) * n(p, "dim"),
    summary: (p) => `${p.dim} per word`,
    torch: (c) => torchModule(c, `nn.Embedding(${c.ins[0].vocab ?? c.ctx.vocab}, ${c.p.dim})`),
    keras: (c) => kerasLayer(c, `layers.Embedding(${c.ins[0].vocab ?? c.ctx.vocab}, ${c.p.dim})`),
  },
  {
    type: "PatchEmbed",
    stem: "patches",
    label: "Patches",
    category: "sequence",
    what: "Cuts an image into squares and turns each one into a vector.",
    why: "Lets a transformer read a picture as if it were a sentence. This is how vision transformers start.",
    analogy: "Cutting a photo into tiles and laying them out in reading order.",
    fields: [
      num("size", "Patch size", "Width of each square in pixels.", 1, 64),
      num("dim", "Vector size", "How many numbers describe each patch.", 1, 1024),
    ],
    defaults: { size: 4, dim: 48 },
    infer: ([t], p) => {
      const bad = need("Patches", t, [3], "an image or feature maps (channels×height×width)");
      if (bad) return bad;
      const [h, w] = t.shape.slice(1).map((s) => Math.floor(s / n(p, "size")));
      if (h < 1 || w < 1) {
        const size = Math.max(1, Math.floor(Math.min(t.shape[1], t.shape[2]) / 4));
        return { error: `A ${p.size}×${p.size} patch does not fit in a ${t.shape[1]}×${t.shape[2]} image.`, fix: { kind: "set", key: "size", value: size, label: `Use ${size}×${size} patches` } };
      }
      return { out: { shape: [h * w, n(p, "dim")] } };
    },
    params: ([t], p) => denseParams(t.shape[0] * n(p, "size") ** 2, n(p, "dim")),
    summary: (p) => `${p.size}×${p.size} squares`,
    torch: (c) => ({
      init: [`self.${c.name} = nn.Conv2d(${c.ins[0].shape[0]}, ${c.p.dim}, kernel_size=${c.p.size}, stride=${c.p.size})`],
      forward: [`${c.out} = self.${c.name}(${c.xs[0]}).flatten(2).transpose(1, 2)  # one row per patch`],
    }),
    keras: (c) => ({
      lines: [`${c.out} = layers.Conv2D(${c.p.dim}, ${c.p.size}, strides=${c.p.size})(${c.xs[0]})`, `${c.out} = layers.Reshape((${c.outShape.join(", ")}))(${c.out})`],
    }),
  },
  {
    type: "PositionalEncoding",
    stem: "position",
    label: "Position",
    category: "sequence",
    slim: true,
    what: "Adds a unique wave pattern to each step so order is visible.",
    why: "Attention sees all steps at once and cannot tell first from last without it.",
    analogy: "Page numbers on loose sheets.",
    fields: [],
    defaults: {},
    infer: ([t]) => need("Position", t, [2], "a sequence (steps×features)") ?? { out: { shape: t.shape } },
    params: () => 0,
    summary: () => "",
    torch: (c) => {
      const [len, d] = c.ins[0].shape;
      return {
        init: [
          `position = torch.arange(${len}).unsqueeze(1)`,
          `rate = torch.exp(torch.arange(0, ${d}, 2) * (-math.log(10000.0) / ${d}))`,
          `waves = torch.zeros(1, ${len}, ${d})`,
          `waves[0, :, 0::2] = torch.sin(position * rate)`,
          `waves[0, :, 1::2] = torch.cos(position * rate)[:, :${Math.floor(d / 2)}]`,
          `self.register_buffer("${c.name}", waves)`,
        ],
        forward: [`${c.out} = ${c.xs[0]} + self.${c.name}`],
      };
    },
    keras: (c) => ({
      helpers: ["positions"],
      lines: [`${c.out} = ${c.xs[0]} + positions(${c.ins[0].shape[0]}, ${c.ins[0].shape[1]})`],
    }),
  },
  recurrent("LSTM", 4, {
    what: "Reads a sequence one step at a time, carrying a memory along.",
    why: "Its gates decide what to keep, so early steps can still matter at the end.",
    analogy: "Reading a story while keeping notes.",
  }),
  recurrent("GRU", 3, {
    what: "A lighter LSTM with fewer gates.",
    why: "Often as good with fewer weights.",
    analogy: "The same notes on a smaller notepad.",
  }),
  {
    type: "MultiheadAttention",
    stem: "attention",
    label: "Attention",
    category: "sequence",
    what: "Every step looks at every other step and gathers what is relevant.",
    why: "Links distant parts of a sequence directly.",
    analogy: "A meeting where anyone can ask anyone a question.",
    peeks: () => true,
    peekFix: { kind: "swap", type: "TransformerDecoder", label: "Use a Causal Transformer" },
    fields: [num("heads", "Heads", "Attention patterns learned side by side.", 1, 16)],
    defaults: { heads: 4 },
    infer: ([t], p) =>
      need("Attention", t, [2], "a sequence (steps×features)") ??
      headsError("Attention", last(t.shape), n(p, "heads")) ?? { out: { shape: t.shape } },
    params: ([t]) => 4 * (last(t.shape) ** 2 + last(t.shape)),
    summary: (p) => `${p.heads} heads`,
    torch: (c) => ({
      init: [`self.${c.name} = nn.MultiheadAttention(${last(c.ins[0].shape)}, ${c.p.heads}, batch_first=True)`],
      forward: [`${c.out}, _ = self.${c.name}(${c.xs[0]}, ${c.xs[0]}, ${c.xs[0]})`],
    }),
    keras: (c) => ({
      lines: [
        `${c.out} = layers.MultiHeadAttention(${c.p.heads}, key_dim=${last(c.ins[0].shape) / n(c.p, "heads")})(${c.xs[0]}, ${c.xs[0]})`,
      ],
    }),
  },
  transformer("TransformerEncoder", "Transformer", false, {
    what: "Attention plus a small dense network, stacked. Every step sees the whole sequence.",
    why: "The building block of BERT-style models that understand text.",
    analogy: "A reading group that discusses the whole page, several times over.",
  }),
  transformer("TransformerDecoder", "Causal Transformer", true, {
    what: "A transformer where each step only sees what came before it.",
    why: "The building block of GPT-style models that generate text.",
    analogy: "Reading with a card covering the rest of the line.",
  }),
  activation("ReLU", "ReLU", "nn.ReLU()", "layers.ReLU()", {
    what: "Turns negatives into zero and keeps positives.",
    why: "Without a bend like this, stacked layers collapse into one.",
    analogy: "A one-way valve.",
  }),
  {
    ...activation("LeakyReLU", "Leaky ReLU", "", "", {
      what: "ReLU that lets a trickle of negatives through.",
      why: "Neurons cannot get stuck at zero.",
      analogy: "A one-way valve with a small leak.",
    }),
    fields: [num("slope", "Leak", "How much of a negative value passes.", 0, 0.5, 0.01)],
    defaults: { slope: 0.01 },
    torch: (c) => torchModule(c, `nn.LeakyReLU(${c.p.slope})`),
    keras: (c) => kerasLayer(c, `layers.LeakyReLU(negative_slope=${c.p.slope})`),
  },
  activation("GELU", "GELU", "nn.GELU()", `layers.Activation("gelu")`, {
    what: "A smooth version of ReLU.",
    why: "The usual choice inside transformers.",
    analogy: "A dimmer instead of a switch.",
  }),
  activation("SiLU", "SiLU", "nn.SiLU()", `layers.Activation("silu")`, {
    what: "A smooth curve that dips slightly below zero before rising.",
    why: "The usual choice in YOLO and other recent image models.",
    analogy: "A ramp with a small dip at the start.",
  }),
  {
    ...activation("SiTU", "SiTU", "", "", {
      what: "SiLU with a soft ceiling, so large values level off.",
      why: "Kimi K3 uses it inside its experts. The ceiling keeps values from running away in a very large model.",
      analogy: "A ramp that flattens into a plateau.",
    }),
    torch: (c) => ({ init: [], forward: [`${c.out} = 4 * torch.tanh(${c.xs[0]} / 4) * torch.sigmoid(${c.xs[0]})`] }),
    keras: (c) => ({ lines: [`${c.out} = 4 * ops.tanh(${c.xs[0]} / 4) * ops.sigmoid(${c.xs[0]})`] }),
  },
  activation("Sigmoid", "Sigmoid", "nn.Sigmoid()", `layers.Activation("sigmoid")`, {
    what: "Squeezes each value between 0 and 1.",
    why: "Useful for gates and independent yes/no answers.",
    analogy: "Turning a score into a percentage.",
  }),
  activation("Tanh", "Tanh", "nn.Tanh()", `layers.Activation("tanh")`, {
    what: "Squeezes each value between −1 and 1.",
    why: "Keeps values centered around zero.",
    analogy: "A soft limiter on both sides.",
  }),
  {
    ...activation("Softmax", "Softmax", "nn.Softmax(dim=-1)", "layers.Softmax()", {
      what: "Turns a list of scores into shares that add up to 1.",
      why: "Good for weighting choices inside a network. Output already does this for you.",
      analogy: "Splitting one pie by score.",
    }),
    infer: ([t]) => need("Softmax", t, [1, 2], "a list of numbers", FLATTEN_FIX) ?? { out: { shape: t.shape } },
  },
  {
    type: "Dropout",
    stem: "dropout",
    label: "Dropout",
    category: "regularize",
    slim: true,
    what: "Randomly switches off some values while training.",
    why: "Stops the network from memorizing by leaning on a few neurons.",
    analogy: "Practicing with random teammates benched.",
    fields: [num("p", "Drop rate", "Share of values switched off.", 0, 0.9, 0.05)],
    defaults: { p: 0.25 },
    infer: ([t]) => (t.tokens ? tokensError("Dropout") : { out: { shape: t.shape } }),
    params: () => 0,
    summary: (p) => `${Math.round(n(p, "p") * 100)}%`,
    torch: (c) => torchModule(c, `nn.Dropout(${c.p.p})`),
    keras: (c) => kerasLayer(c, `layers.Dropout(${c.p.p})`),
  },
  {
    type: "BatchNorm",
    stem: "norm",
    label: "Batch Norm",
    category: "regularize",
    slim: true,
    what: "Re-centers and re-scales each channel across the batch.",
    why: "Keeps values in a healthy range so training is faster and steadier.",
    analogy: "Tuning every instrument before the next song.",
    fields: [],
    defaults: {},
    infer: ([t]) => (t.tokens ? tokensError("Batch Norm") : { out: { shape: t.shape } }),
    params: ([t]) => 2 * (t.shape.length === 3 ? t.shape[0] : last(t.shape)),
    summary: () => "",
    torch: (c) => {
      const s = c.ins[0].shape;
      if (s.length === 3) return torchModule(c, `nn.BatchNorm2d(${s[0]})`);
      if (s.length === 1) return torchModule(c, `nn.BatchNorm1d(${s[0]})`);
      return {
        init: [`self.${c.name} = nn.BatchNorm1d(${s[1]})`],
        forward: [`${c.out} = self.${c.name}(${c.xs[0]}.transpose(1, 2)).transpose(1, 2)`],
      };
    },
    keras: (c) => kerasLayer(c, "layers.BatchNormalization()"),
  },
  {
    type: "LayerNorm",
    stem: "norm",
    label: "Layer Norm",
    category: "regularize",
    slim: true,
    what: "Re-centers and re-scales each example on its own.",
    why: "Works at any batch size, which is why transformers use it.",
    analogy: "Grading each student against their own average.",
    fields: [],
    defaults: {},
    infer: ([t]) => (t.tokens ? tokensError("Layer Norm") : { out: { shape: t.shape } }),
    params: ([t]) => 2 * (t.shape.length === 3 ? product(t.shape) : last(t.shape)),
    summary: () => "",
    torch: (c) => {
      const s = c.ins[0].shape;
      return torchModule(c, `nn.LayerNorm(${s.length === 3 ? `[${s.join(", ")}]` : last(s)})`);
    },
    keras: (c) => kerasLayer(c, `layers.LayerNormalization(${c.ins[0].shape.length === 3 ? "axis=(1, 2, 3), " : ""}epsilon=1e-5)`),
  },
  {
    type: "Add",
    stem: "add",
    label: "Add",
    category: "combine",
    slim: true,
    multi: true,
    what: "Adds two or more branches together, number by number.",
    why: "Skip connections let very deep networks train.",
    analogy: "Two lanes merging into one.",
    fields: [],
    defaults: {},
    infer: (ins) => {
      if (ins.some((t) => t.tokens)) return tokensError("Add");
      if (ins.length < 2) return { error: "Add needs a second branch. Pick a layer to connect from in its details." };
      const odd = ins.find((t) => fmt(t.shape) !== fmt(ins[0].shape));
      if (odd) return { error: `Add needs matching shapes, but it is receiving ${fmt(ins[0].shape)} and ${fmt(odd.shape)}.` };
      return { out: { shape: ins[0].shape } };
    },
    params: () => 0,
    summary: () => "",
    torch: (c) => ({ init: [], forward: [`${c.out} = ${c.xs.join(" + ")}`] }),
    keras: (c) => ({ lines: [`${c.out} = layers.Add()([${c.xs.join(", ")}])`] }),
  },
  {
    type: "Concat",
    stem: "concat",
    label: "Concat",
    category: "combine",
    slim: true,
    multi: true,
    what: "Stacks branches side by side along their channels.",
    why: "Keeps the information from every branch instead of blending it.",
    analogy: "Stapling two reports together.",
    fields: [],
    defaults: {},
    infer: (ins) => {
      if (ins.some((t) => t.tokens)) return tokensError("Concat");
      if (ins.length < 2) return { error: "Concat needs a second branch. Pick a layer to connect from in its details." };
      const image = ins[0].shape.length === 3;
      const rest = (s: number[]) => fmt(image ? s.slice(1) : s.slice(0, -1));
      const odd = ins.find((t) => t.shape.length !== ins[0].shape.length || rest(t.shape) !== rest(ins[0].shape));
      if (odd) return { error: `Concat can only stack ${fmt(ins[0].shape)} and ${fmt(odd.shape)} if everything except the channel count matches.` };
      const total = ins.reduce((a, t) => a + (image ? t.shape[0] : last(t.shape)), 0);
      return { out: { shape: image ? [total, ...ins[0].shape.slice(1)] : [...ins[0].shape.slice(0, -1), total] } };
    },
    params: () => 0,
    summary: () => "",
    torch: (c) => ({
      init: [],
      forward: [`${c.out} = torch.cat([${c.xs.join(", ")}], dim=${c.ins[0].shape.length === 3 ? 1 : -1})`],
    }),
    keras: (c) => ({ lines: [`${c.out} = layers.Concatenate()([${c.xs.join(", ")}])`] }),
  },
  {
    type: "LoopBlock",
    stem: "loop",
    label: "Loop",
    category: "combine",
    what: "Runs one block several times with the same weights. The block fits the data: conv for images, dense for lists, transformer for sequences.",
    why: "More thinking steps without more weights.",
    analogy: "Rereading a paragraph until it clicks.",
    peeks: () => true,
    fields: [num("repeats", "Repeats", "How many times the block runs.", 1, 16)],
    defaults: { repeats: 3 },
    infer: ([t]) => (t.tokens ? tokensError("Loop") : { out: { shape: t.shape } }),
    params: ([t]) => {
      if (t.shape.length === 3) return denseParams(t.shape[0] * 9, t.shape[0]);
      if (t.shape.length === 1) return denseParams(t.shape[0], t.shape[0]);
      return transformerLayerParams(t.shape[1], 2 * t.shape[1]);
    },
    summary: (p) => `${p.repeats}× shared`,
    torch: (c) => {
      const s = c.ins[0].shape;
      const block =
        s.length === 3
          ? `nn.Sequential(nn.Conv2d(${s[0]}, ${s[0]}, kernel_size=3, padding=1), nn.ReLU())`
          : s.length === 1
            ? `nn.Sequential(nn.Linear(${s[0]}, ${s[0]}), nn.ReLU())`
            : `nn.TransformerEncoderLayer(${s[1]}, nhead=${loopHeads(s[1])}, dim_feedforward=${2 * s[1]}, batch_first=True)`;
      return {
        init: [`self.${c.name} = ${block}`],
        forward: [
          ...(c.out === c.xs[0] ? [] : [`${c.out} = ${c.xs[0]}`]),
          `for _ in range(${c.p.repeats}):  # same weights every pass`,
          `    ${c.out} = self.${c.name}(${c.out})`,
        ],
      };
    },
    keras: (c) => {
      const s = c.ins[0].shape;
      const block =
        s.length === 3
          ? `layers.Conv2D(${s[0]}, 3, padding="same", activation="relu")`
          : s.length === 1
            ? `layers.Dense(${s[0]}, activation="relu")`
            : `transformer_block(${s[1]}, ${loopHeads(s[1])}, ${2 * s[1]})`;
      return {
        helpers: s.length === 2 ? ["transformer"] : [],
        lines: [
          `${c.name} = ${block}`,
          ...(c.out === c.xs[0] ? [] : [`${c.out} = ${c.xs[0]}`]),
          `for _ in range(${c.p.repeats}):  # same weights every pass`,
          `    ${c.out} = ${c.name}(${c.out})`,
        ],
      };
    },
  },
  {
    type: "Output",
    stem: "output",
    label: "Output",
    category: "io",
    what: "The answer. What it holds depends on your data: a score per class, boxes around objects, the next letter, or a score per move in a game.",
    why: "It is sized from your dataset, so the numbers always line up.",
    analogy: "The scoreboard.",
    fields: [
      {
        kind: "select",
        key: "goal",
        label: "Goal",
        help: "Rebuild copies the input through a bottleneck (an autoencoder).",
        options: [
          { value: "classify", label: "Answer" },
          { value: "rebuild", label: "Rebuild input" },
        ],
      },
    ],
    defaults: { goal: "classify" },
    infer: ([t], p, ctx) => {
      if (p.goal !== "rebuild" && ctx.task === "detect") {
        const bad = need("Output", t, [3], "feature maps, because every spot on them looks for an object");
        if (bad) return bad;
        const [, h, w] = t.shape;
        if (h > 64 || w > 64) {
          return { error: `Searching ${h}×${w} spots is too many. Shrink the maps to 64×64 or less first.`, fix: { kind: "insert", type: "MaxPool2d", label: "Add a Max Pool before it" } };
        }
        return { out: { shape: [5 + ctx.classes, h, w] } };
      }
      if (p.goal !== "rebuild" && ctx.task === "write") {
        const bad = need("Output", t, [2], "a sequence, because every step guesses its next letter");
        if (bad) return bad;
        if (t.shape[0] !== ctx.input.shape[0]) return { error: `Output needs one step per letter (${ctx.input.shape[0]}), but it is receiving ${t.shape[0]}.` };
        return { out: { shape: [t.shape[0], ctx.vocab] } };
      }
      if (p.goal === "rebuild" && ctx.task === "play") return { error: "A game needs a score for every move, not a copy of the screen.", fix: { kind: "set", key: "goal", value: "classify", label: "Set the goal to Answer" } };
      if (p.goal === "rebuild" && ctx.input.tokens) return { error: "Text cannot be rebuilt here.", fix: { kind: "set", key: "goal", value: "classify", label: "Set the goal to Answer" } };
      if (p.goal === "rebuild" && sameSize(t.shape, ctx.input.shape)) return { out: { shape: ctx.input.shape } };
      return need("Output", t, [1], "a plain list of numbers", FLATTEN_FIX) ?? { out: { shape: p.goal === "rebuild" ? ctx.input.shape : [ctx.classes] } };
    },
    params: ([t], p, ctx) => {
      if (p.goal === "rebuild") return denseParams(t.shape[0], sameSize(t.shape, ctx.input.shape) ? ctx.input.shape[0] : product(ctx.input.shape));
      if (ctx.task === "detect") return denseParams(t.shape[0], 5 + ctx.classes);
      if (t.scores) return 0; // a Match layer already gives one score per class
      return denseParams(last(t.shape), ctx.task === "write" ? ctx.vocab : ctx.classes);
    },
    summary: (p) => (p.goal === "rebuild" ? "rebuild input" : ""),
    torch: (c) => {
      if (c.p.goal !== "rebuild" && c.ins[0].scores) return { init: [], forward: [`${c.out} = ${c.xs[0]}  # already one score per class`] };
      if (c.p.goal === "rebuild" && sameSize(c.ins[0].shape, c.outShape)) return torchModule(c, `nn.Conv2d(${c.ins[0].shape[0]}, ${c.outShape[0]}, kernel_size=1)`);
      if (c.p.goal === "rebuild") {
        const reshape = c.outShape.length > 1 ? `.reshape(-1, ${c.outShape.join(", ")})` : "";
        return {
          init: [`self.${c.name} = nn.Linear(${c.ins[0].shape[0]}, ${product(c.outShape)})`],
          forward: [`${c.out} = self.${c.name}(${c.xs[0]})${reshape}`],
        };
      }
      if (c.ctx.task === "detect") return torchModule(c, `nn.Conv2d(${c.ins[0].shape[0]}, ${c.outShape[0]}, kernel_size=1)`);
      return torchModule(c, `nn.Linear(${last(c.ins[0].shape)}, ${last(c.outShape)})`);
    },
    keras: (c) => {
      const s = c.outShape;
      if (c.p.goal !== "rebuild" && c.ins[0].scores) return { lines: [`${c.out} = ${c.xs[0]}  # already one score per class`] };
      if (c.p.goal === "rebuild" && sameSize(c.ins[0].shape, s)) return kerasLayer(c, `layers.Conv2D(${s[0]}, 1)`);
      if (c.p.goal !== "rebuild") return kerasLayer(c, c.ctx.task === "detect" ? `layers.Conv2D(${s[0]}, 1)` : `layers.Dense(${last(s)})`);
      const lines = [`${c.out} = layers.Dense(${product(s)})(${c.xs[0]})`];
      if (s.length > 1) lines.push(`${c.out} = layers.Reshape((${(s.length === 3 ? [s[1], s[2], s[0]] : s).join(", ")}))(${c.out})`);
      return { lines };
    },
  },
  // The everyday layers come first in the palette.
  ...VISION_DEFS,
  ...MIXING_DEFS,
  ...LLM_DEFS,
  ...RECENT_DEFS,
  ...FRONTIER_DEFS,
  ...BACKBONES_DEFS,
  ...PICTURES_DEFS,
  ...ATTENTION_DEFS,
  ...MEMORY_DEFS,
  ...CLASSICS_DEFS,
  ...MOBILES_DEFS,
  ...SEGMENT_DEFS,
  ...DETECT_DEFS,
  ...GENERATE_DEFS,
  ...PYRAMIDS_DEFS,
  ...HYBRIDS_DEFS,
  ...DYNAMIC_DEFS,
  ...FREQUENCY_DEFS,
  ...SPEECH_DEFS,
  ...RECURRENT_DEFS,
  ...ENCODERS_DEFS,
  ...CHATLMS_DEFS,
  ...NEWLMS_DEFS,
  ...LONGTERM_DEFS,
  ...STATESPACE_DEFS,
  ...TABULAR_DEFS,
  ...FORECAST_DEFS,
  ...VALUES_DEFS,
  ...POLICIES_DEFS,
  ...ROBOTS_DEFS,
  ...TOGETHER_DEFS,
  ...SCIENCE_DEFS,
  ...SEERS_DEFS,
  ...IMAGEGEN_DEFS,
  ...REALTIME_DEFS,
  ...WORLDS_DEFS,
  ...VLAS_DEFS,
  ...EFFICIENT_DEFS,
  ...BYTELMS_DEFS,
  ...LOOPING_DEFS,
  ...FOUNDATION_DEFS,
];

export const LAYERS = Object.fromEntries(DEFS.map((d) => [d.type, d])) as Record<LayerType, LayerDef>;
export const LAYER_TYPES = DEFS.map((d) => d.type);

/** Layers a user can add. Input and Output always exist exactly once. */
export const PALETTE: Array<{ category: Category; types: LayerType[] }> = (
  ["conv", "pool", "dense", "activation", "regularize", "sequence", "llm", "combine"] as Category[]
).map((category) => ({
  category,
  types: DEFS.filter((d) => d.category === category).map((d) => d.type),
}));

export function isLayerType(v: unknown): v is LayerType {
  return typeof v === "string" && Object.hasOwn(LAYERS, v);
}

/** Force settings into their declared range. Anything unknown is dropped. */
export function cleanParams(type: LayerType, raw: unknown): Params {
  const def = LAYERS[type];
  const src = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const out: Params = {};
  for (const f of def.fields) {
    const v = src[f.key];
    const fallback = def.defaults[f.key];
    if (f.kind === "number") {
      if (typeof v !== "number" || !Number.isFinite(v)) {
        out[f.key] = fallback;
        continue;
      }
      const clamped = Math.min(f.max, Math.max(f.min, v));
      out[f.key] = f.step && f.step < 1 ? Number(clamped.toFixed(4)) : Math.round(clamped);
    } else if (f.kind === "toggle") {
      out[f.key] = typeof v === "boolean" ? v : fallback;
    } else {
      out[f.key] = f.options.find((o) => o.value === String(v))?.value ?? fallback;
    }
  }
  return out;
}
