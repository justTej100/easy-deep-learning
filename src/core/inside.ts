import type { LayerType, Params } from "./types";

/**
 * What happens inside a block, top to bottom. Text is a run of steps, "a > b > c".
 * A split sends the same input down several lanes and joins the results; an empty
 * lane passes its input on unchanged.
 */
export type Split = { lanes: Flow[]; join: string };
export type Flow = Array<string | Split>;

type Lane = string | Array<string | Split>;
const flow = (lane: Lane): Flow => (typeof lane === "string" ? [lane] : lane).flatMap((part): Flow => (typeof part === "string" ? part.split(" > ").filter(Boolean) : [part]));
const split = (join: string, ...lanes: Lane[]): Split => ({ join, lanes: lanes.map(flow) });
/** The usual shape of a modern block: work on a copy, then add it back. */
const plus = (...lane: Array<string | Split>) => split("Add", lane, "");

const DENSE_PART = plus("Normalize > Dense, 4× wider > GELU > Dense, back to size");
const memory = (...between: string[]): Lane => [plus("Normalize > Make a question, a key and a value", ...between, "Read the answer from the memory")];
const again = (p: Params) => optional(Number(p.writes) > 1, `Repeat for ${p.writes} facts`);
const optional = (on: unknown, text: string) => (on ? [text] : []);

/** The input can only be added back as it is when the size did not change. */
const shortcut = (same: boolean) => (same ? "" : "1×1 filters, to match the size");

const INSIDE: Partial<Record<LayerType, Lane | ((p: Params, same: boolean) => Lane)>> = {
  ConvBlock: "Convolution > Batch norm > SiLU",
  DepthwiseConv: "One filter per channel > 1×1 filters mix the channels > Batch norm > SiLU",
  CSPBlock: ["1×1 filters", split("Stack", "", ["Half the channels", plus("3×3 filters > 3×3 filters")]), "1×1 filters"],
  PyramidPool: ["1×1 filters", split("Stack", "", "Max pool", "Max pool > Max pool", "Max pool > Max pool > Max pool"), "1×1 filters"],
  AttentionCSP: ["1×1 filters > Split the channels in half", split("Stack", "", [plus("Every spot looks at every spot"), plus("Dense, 2× wider and back")]), "1×1 filters"],
  ResidualBlock: (p, same) => [
    p.style === "regnet"
      ? split("Add", ["1×1 filters > Batch norm, ReLU", `3×3 filters in ${p.groups} group${p.groups === 1 ? "" : "s"} > Batch norm, ReLU`, ...optional(p.squeeze, "Turn channels up or down"), "1×1 filters > Batch norm", ...optional(p.cbam, "Turn channels, then places, up or down")], shortcut(same))
      : p.style === "bottleneck"
      ? split("Add", ["1×1 filters, fewer channels > Batch norm, ReLU", Number(p.groups) > 1 ? `3×3 filters in ${p.groups} groups > Batch norm, ReLU` : "3×3 filters > Batch norm, ReLU", "1×1 filters, more channels > Batch norm", ...optional(p.squeeze, "Turn channels up or down"), ...optional(p.cbam, "Turn channels, then places, up or down")], shortcut(same))
      : p.style === "preact"
        ? split("Add", ["Batch norm, ReLU > 3×3 filters > Batch norm, ReLU > 3×3 filters", ...optional(p.squeeze, "Turn channels up or down"), ...optional(p.cbam, "Turn channels, then places, up or down")], shortcut(same))
        : split("Add", ["3×3 filters > Batch norm, ReLU > 3×3 filters > Batch norm", ...optional(p.squeeze, "Turn channels up or down"), ...optional(p.cbam, "Turn channels, then places, up or down")], shortcut(same)),
    ...optional(p.style !== "preact", "ReLU"),
  ],
  InvertedResidual: (p, same) => {
    if (p.fused) {
      const fused = [Number(p.expand) > 1 ? `${p.kernel}×${p.kernel} filters, ${p.expand}× wider` : `${p.kernel}×${p.kernel} filters`, ...optional(p.squeeze, "Turn channels up or down"), ...optional(Number(p.expand) > 1, "1×1 filters, narrow again")];
      return same ? [plus(...fused)] : fused;
    }
    const steps = [...optional(Number(p.expand) > 1, `1×1 filters, ${p.expand}× wider`), `One ${p.kernel}×${p.kernel} filter per channel`, ...optional(p.squeeze, "Turn channels up or down"), "1×1 filters, narrow again"];
    return same ? [plus(...steps)] : steps;
  },
  SqueezeExcite: [split("Multiply", "Average each channel > Dense, narrow > ReLU > Dense, one per channel > Sigmoid", "")],
  Inception: [split("Stack", "1×1 filters", "1×1 filters > 3×3 filters", "1×1 filters > 5×5 filters", "3×3 max pool > 1×1 filters"), "ReLU"],
  DenseBlock: (p) => [split("Stack", "Batch norm, ReLU > 1×1 filters > Batch norm, ReLU > 3×3 filters, few new channels", ""), `Repeat ${p.layers} times`, ...optional(p.shrink, "1×1 filters, half the channels"), ...optional(p.shrink, "2×2 average pool")],
  ConvNeXtBlock: (p) => [plus(`One ${p.kernel}×${p.kernel} filter per channel > Normalize > Dense, 4× wider > GELU`, ...optional(p.version === "2", "Make channels compete"), "Dense, back to size")],
  CBAM: [split("Multiply", "Average and maximum of each channel > Dense, narrow and back > Sigmoid", ""), split("Multiply", "Average and maximum at each place > One 7×7 filter > Sigmoid", "")],
  GhostUnit: (p, same) => [
    split("Add", ["1×1 filters, half the channels", split("Stack", "One 3×3 filter per channel", ""), ...optional(p.stride !== 1, `One ${p.kernel}×${p.kernel} filter per channel`), ...optional(p.squeeze, "Turn channels up or down"), "1×1 filters, half the channels", split("Stack", "One 3×3 filter per channel", "")], shortcut(same)),
  ],
  RepVGGBlock: (_p, same) => [same ? split("Add", "3×3 filters", "1×1 filters", "Batch norm") : split("Add", "3×3 filters", "1×1 filters"), "ReLU"],
  FocalBlock: (p) => [plus("Normalize", split("Multiply", "Dense", [`Look around in ${p.levels} growing circle${p.levels === 1 ? "" : "s"}, then everywhere`, "Each pixel weighs them > Add up"]), "Dense"), DENSE_PART],
  NAFBlock: [plus("Normalize > 1×1 filters, 2× wider > One 3×3 filter per channel > Multiply the two halves > Turn channels up or down > 1×1 filters"), plus("Normalize > 1×1 filters, 2× wider > Multiply the two halves > 1×1 filters")],
  StarBlock: (p) => [plus("One 7×7 filter per channel", split("Multiply", `Dense, ${p.ratio}× wider > ReLU6`, `Dense, ${p.ratio}× wider`), "Dense, back to size > One 7×7 filter per channel")],
  TemporalBlock: (p, same) => [split("Add", `Read ${p.kernel} steps, ${p.dilation} apart > ReLU > Read ${p.kernel} steps, ${p.dilation} apart > ReLU`, same ? "" : "Dense, to match the size"), "ReLU"],
  StateSpace: (p) => [plus(`Normalize > ${p.waves} fading waves per channel > GELU`, split("Multiply", "Dense", "Dense > Sigmoid"))],
  Hyena: [plus("Normalize > Dense, 3× wider > Glance at the last 3 steps > Split in three > Multiply two of them > Filter as long as the text > Multiply by the third > Dense")],
  ShortConv: (p) => [plus("Normalize", split("Multiply", [split("Multiply", "Dense", "Dense"), `Read the last ${p.kernel} steps`], "Dense"), "Dense")],
  Canon: (p) => [plus(`Blend the last ${p.kernel} steps, channel by channel`)],
  Mamba3: (p) => [plus("Normalize > Dense, wider", split("Multiply", `Compare what is read with what was written, by angle > Fade by distance, ${p.heads} speed${p.heads === 1 ? "" : "s"} > Add up the values, two neighbors at a time`, "SiLU"), "Dense, back to size")],
  Engram: (p) => [split("Add", ["Look up the last 2 steps" + (Number(p.grams) > 2 ? ` to ${p.grams} steps` : "") + ` in ${(Number(p.grams) - 1) * Number(p.tables)} table${Number(p.grams) * Number(p.tables) === 2 ? "" : "s"}`, split("Multiply", "Dense", "Compare with the sequence > Sigmoid: does it fit?"), split("Add", "Normalize > Blend with a few earlier finds > SiLU", "")], "")],
  CompressedAttention: (p) => [
    plus("Normalize", split("Compare each question with all of them", `The last ${p.recent} steps as they are`, `One summary per ${p.block} steps${p.overlap ? ", with the block before it" : ""}`, "Nothing at all"), "Softmax: how much of each > Add up the values"),
  ],
  HyperStreams: (p) => [
    `Copy into ${p.streams} streams`,
    split("Add", "Blend the streams into one > Normalize > Attention or dense part > Write back to each stream", p.mix ? "Mix the streams, never making them larger" : ""),
    `Repeat for ${2 * Number(p.layers)} parts`,
    "Blend the streams into one",
  ],
  LoopedTransformer: (p) => [plus("Normalize > Look back, with rotary positions > Normalize again"), plus(`Normalize > Gated dense, ${p.inner} wide > Normalize again`), ...optional(Number(p.layers) > 1, `Repeat for ${p.layers} layers`), "Normalize", ...optional(Number(p.loops) > 1, `Start over with the same weights, ${p.loops} rounds`)],
  RecursiveReasoner: (p) => [split("Add", "Input", "Answer", "Notes"), `Small network: write new notes > Repeat ${p.think} time${p.think === 1 ? "" : "s"}`, split("Add", "Answer", "Notes"), "Same small network: write a new answer", ...optional(Number(p.rounds) > 1, `Start over, ${p.rounds} rounds`)],
  PictureTransformer: (p) => [
    ...optional(Number(p.registers) > 0, `Add ${p.registers} spare tile${p.registers === 1 ? "" : "s"}`),
    plus("Normalize > Make questions, keys and values > Normalize questions and keys > Turn them by row and column > Every tile looks at every tile", ...optional(p.quiet, "Volume dial per channel")),
    plus(`Normalize > ${p.style === "gelu" ? `Dense, ${p.inner} wide > GELU > Dense, back to size` : `Gated dense, ${p.inner} wide`}`, ...optional(p.quiet, "Volume dial per channel")),
    ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`),
  ],
  Unpatchify: "Dense, one number per pixel and color > Lay the squares out as a picture",
  MambaVisionMixer: [plus("Normalize > Dense > Split the channels in half", split("Stack", "Blend with both neighbors > SiLU > Update the running state", "Blend with both neighbors > SiLU"), "Dense")],
  AreaAttention: (p) => [
    "1×1 filters, half the channels",
    split("Stack", "", [plus(Number(p.areas) > 1 ? `Cut into ${p.areas} strips > Every spot looks at its strip` : "Every spot looks at every spot"), plus("1×1 filters, 2× wider and back"), "Do both again"]),
    ...optional(Number(p.depth) > 1, `Keep adding, ${p.depth} rounds`),
    "1×1 filters",
  ],
  RotaryLatentAttention: (p) => [
    plus(
      "Normalize",
      split("Compare", "Make questions", `Squeeze each step to ${p.latent} numbers and store them > Expand to keys and values`, `Store ${p.turn} more for its place > Turn them by position`),
      Number(p.pick) > 0 ? `A quick scout picks ${p.pick} steps > Read only those` : "Add up the values of all earlier steps",
    ),
  ],
  NativeSparseAttention: (p) => [plus("Normalize > Make questions, keys and values", split("Add", `One summary per ${p.block} steps > Skim them all`, `Pick the ${p.keep} best block${p.keep === 1 ? "" : "s"} > Read them in full`, `Read the last ${p.recent} step${p.recent === 1 ? "" : "s"}`), "Each part has its own gate")],
  DeepNormStack: (p) => [split("Add", "Look back, with rotary positions", `Turn up by ${Math.sqrt(2 * Number(p.layers)).toFixed(1)}`), "Normalize", split("Add", `Gated dense, ${p.inner} wide`, `Turn up by ${Math.sqrt(2 * Number(p.layers)).toFixed(1)}`), "Normalize", ...optional(Number(p.layers) > 1, `Repeat for ${p.layers} layers`)],
  Res2NetBlock: (p, same) => [
    split("Add", [`1×1 filters > Cut into ${p.parts} pieces`, split("Stack", `Filter ${Number(p.parts) - 1} piece${p.parts === 2 ? "" : "s"}, 3×3 each${same ? ", adding the result before it" : ""}`, same ? "Keep the last piece" : "Average the last piece"), "1×1 filters"], shortcut(same)),
    "ReLU",
  ],
  SelectiveKernel: (p, same) => [
    split("Add", ["1×1 filters, half the channels", split("Weigh and add", ...Array.from({ length: Number(p.paths) }, (_, i) => `${3 + 2 * i}×${3 + 2 * i} filters`), "Add up > Average each channel > Dense > Softmax: how much of each size"), "1×1 filters"], shortcut(same)),
    "ReLU",
  ],
  ECABlock: (p, same) => [
    split("Add", [p.style === "bottleneck" ? "1×1 filters, fewer channels > 3×3 filters > 1×1 filters, more channels" : "3×3 filters > 3×3 filters", split("Multiply", "Average each channel > Blend with neighboring channels > Sigmoid", "")], shortcut(same)),
    "ReLU",
  ],
  CoordBlock: (p, same) => {
    const steps = [`1×1 filters, ${p.expand}× wider > One 3×3 filter per channel`, split("Multiply", "Average each row > Dense, narrow and back > Sigmoid", "Average each column > Dense, narrow and back > Sigmoid", ""), "1×1 filters, narrow again"];
    return same ? [plus(...steps)] : steps;
  },
  RepLKBlock: (p) => [
    plus("Batch norm > 1×1 filters > ReLU", ...(p.small ? [split("Add", `One ${p.kernel}×${p.kernel} filter per channel`, "One 5×5 filter per channel")] : [`One ${p.kernel}×${p.kernel} filter per channel`]), "ReLU > 1×1 filters"),
    plus("Batch norm > 1×1 filters, 4× wider > GELU > 1×1 filters"),
  ],
  LargeKernelAttention: (p) => [
    plus("Batch norm > 1×1 filters > GELU", split("Multiply", "One 5×5 filter per channel > One 7×7 filter per channel, every third pixel > 1×1 filters", ""), "1×1 filters > Volume dial per channel"),
    plus(`Batch norm > 1×1 filters, ${p.ratio}× wider > One 3×3 filter per channel > GELU > 1×1 filters > Volume dial per channel`),
  ],
  InceptionNeXtBlock: (p) => [plus(split("Stack", "", "3×3 filter", `1×${p.band} filter`, `${p.band}×1 filter`), `Batch norm > 1×1 filters, ${p.ratio}× wider > GELU > 1×1 filters > Volume dial per channel`)],
  UniversalBottleneck: (p, same) => {
    const steps = [...optional(Number(p.start), `One ${p.start}×${p.start} filter per channel`), `1×1 filters, ${p.expand}× wider`, ...optional(Number(p.middle), `One ${p.middle}×${p.middle} filter per channel`), "1×1 filters, narrow again"];
    return same ? [plus(...steps)] : steps;
  },
  NonLocal: (p) => [plus(split("Compare every spot", "Make questions", [...optional(p.fewer, "Halve the picture"), "Make keys and values"]), "Softmax: how much of each > Add up the values > 1×1 filters > Batch norm")],
  SegFormerStage: (p) => [
    `${p.kernel}×${p.kernel} filters${Number(p.stride) > 1 ? `, ${p.stride} pixels apart` : ""} > Normalize`,
    plus(Number(p.shrink) > 1 ? `Normalize > Make a copy ${p.shrink}× smaller > Every spot looks at the copy` : "Normalize > Every spot looks at every spot"),
    plus("Normalize > Dense, 4× wider > One 3×3 filter per channel > GELU > Dense, back to size"),
    ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`),
    "Normalize",
  ],
  TalkingHeads: (p) => [
    plus("Normalize > Compare every tile with every tile > Heads share their scores > Softmax: how much of each > Heads share again > Add up the values > Volume dial per channel"),
    plus(`Normalize > Dense, ${p.inner} wide > GELU > Dense, back to size > Volume dial per channel`),
  ],
  ClassAttention: (p) => [
    "Start with one learned vector",
    plus("Normalize > Look at itself and all tiles > Add up the values > Volume dial per channel"),
    plus(`Normalize > Dense, ${p.inner} wide > GELU > Dense, back to size > Volume dial per channel`),
    ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times, with the same tiles`),
  ],
  MobileViTBlock: (p) => [
    split("Stack", `3×3 filters > 1×1 filters, to ${p.dim} channels > Cut into ${p.patch}×${p.patch} tiles > Transformer, ${p.layers} layer${p.layers === 1 ? "" : "s"} > Put the tiles back > 1×1 filters`, ""),
    "3×3 filters",
  ],
  AttentionGate: (p) => [split("Multiply", [split("Add", `Detailed maps > ${p.inner} filters, to the small size`, `Guide > ${p.inner} 1×1 filters`), "ReLU > One 1×1 filter > Sigmoid: how much gets through > Grow to full size"], "Detailed maps"), "1×1 filters > Batch norm"],
  Codebook: (p) => [`Compare with all ${p.codes} codes > Pick the closest > Put that code in its place`],
  ResidualGroup: (p) => [plus(plus("3×3 filters > ReLU > 3×3 filters > Turn channels up or down"), ...optional(Number(p.blocks) > 1, `Repeat ${p.blocks} times`), "3×3 filters")],
  RestormerBlock: (p) => [
    plus("Normalize > 1×1 filters > One 3×3 filter per channel > Every channel looks at every channel > 1×1 filters"),
    plus("Normalize", split("Multiply", "1×1 filters > One 3×3 filter per channel > GELU", "1×1 filters > One 3×3 filter per channel"), "1×1 filters"),
    ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`),
  ],
  LatentReader: (p) => [
    `Start with ${p.latents} learned vector${p.latents === 1 ? "" : "s"}`,
    plus("Normalize > Look at every step of the input"),
    plus(`Normalize > Dense, ${p.dim} wide > GELU > Dense`),
    `Transformer among the vectors, ${p.layers} layer${p.layers === 1 ? "" : "s"}`,
    ...optional(Number(p.rounds) > 1, `Read again with the same weights, ${p.rounds} rounds`),
  ],
  AlibiAttention: [plus("Normalize > Make a question, a key and a value > Compare the question with all earlier keys > Take points off for distance > Softmax: how much of each > Add up the values")],
  SparseAttention: (p) => [
    plus(
      "Normalize > Make questions, keys and values",
      ...(p.pattern === "window"
        ? [`Compare with ${p.near} earlier steps${Number(p.gap) > 1 ? `, ${p.gap} apart` : ""}`]
        : [p.pattern === "blocks" ? split("Join the heads", `Look at the own block of ${p.near} steps`, "Look at the end of every earlier block") : split("Join the heads", `Look at the last ${p.near} steps`, `Look at one step in every ${p.near}`)]),
      "Dense",
    ),
  ],
  PerformerAttention: (p) => [plus(`Normalize > Make a question, a key and a value > Measure question and key in ${p.features} random directions > Add key and value to running totals > Read the answer from the totals`)],
  LinformerAttention: (p) => [plus(`Normalize > Make questions, keys and values > Squeeze keys and values into ${p.kept} summaries > Every step looks at the summaries > Add up the values`)],
  PrimerAttention: [plus("Normalize > Make a question, a key and a value > Blend each with the two steps before > Compare the question with all earlier keys > Add up the values")],
  SquaredFeedForward: (p) => [plus(`Normalize > Dense, ${p.inner} wide > ReLU, squared > Dense, back to size`)],
  SphereAttention: ["Scale to length 1", split("Move part of the way", "Make a question, a key and a value > Turn them by their position > Scale to length 1, then sharpen > Compare with all earlier steps > Add up the values > Scale to length 1", ""), "Scale to length 1"],
  SphereFeedForward: (p) => ["Scale to length 1", split("Move part of the way", [split("Multiply", `Dense, ${p.inner} wide`, `Dense, ${p.inner} wide > SiLU`), "Dense, back to size > Scale to length 1"], ""), "Scale to length 1"],
  SharedEncoder: (p) => [plus("Every step looks at every step"), "Normalize", plus(`Dense, ${p.inner} wide > GELU > Dense, back to size`), "Normalize", ...optional(Number(p.rounds) > 1, `Start over with the same weights, ${p.rounds} rounds`)],
  AttentionFree: (p) => [plus("Normalize", split("Multiply", "Dense > Sigmoid", `Make a volume and a value > ${Number(p.window) ? `Add a learned score for the last ${p.window} places > ` : ""}Average over all earlier steps`), "Dense")],
  MinimalRNN: (p) => [plus("Normalize", split("Update the running state", p.kind === "lstm" ? "Write and forget gates > Scale them to add up to one" : "Dense > Sigmoid: how much to replace", "Dense: what to write"))],
  LinearRecurrent: (p) => [plus(`Normalize > Write into ${p.state} complex number${Number(p.state) === 1 ? "" : "s"} > Fade and turn each one > Read the state`, split("Multiply", "Dense", "Dense > Sigmoid"))],
  QuasiRNN: (p) => [`Filters over the last ${p.kernel} step${Number(p.kernel) === 1 ? "" : "s"}`, split("Multiply", [split("Update the running state", "Tanh: what to write", "Sigmoid: how much to keep")], "Sigmoid: how much to show")],
  RWKV4Block: (p) => [
    plus("Normalize > Blend with the previous step", split("Multiply", "Weigh every value by its key > Fade old ones > Take the average", "Dense > Sigmoid"), "Dense"),
    plus("Normalize > Blend with the previous step", split("Multiply", `Dense, ${p.inner} wide > ReLU, squared > Dense, back to size`, "Dense > Sigmoid")),
  ],
  HungryHippo: (p) => [plus("Normalize", split("Multiply", [split("Multiply", `Dense > Recall the last ${p.shift} step${Number(p.shift) === 1 ? "" : "s"}`, "Dense"), `${p.waves} fading wave${Number(p.waves) === 1 ? "" : "s"} per channel`], "Dense"), "Dense")],
  AttentionPooling: [split("Multiply", "Dense > Tanh > One score per step > Softmax", ""), "Add up the steps"],
  ProductMemory: (p) => [plus(`Normalize > Make ${2 * Number(p.heads)} half questions > Compare with ${p.side} half keys each > Join the best halves > Read the best ${p.read} of ${Number(p.side) ** 2} rows > Blend by score`)],
  Maxout: (p) => `Dense, ${p.pieces} answer${Number(p.pieces) === 1 ? "" : "s"} per neuron > Keep the largest`,
  SineDense: (p) => `Dense > Multiply by ${p.speed} > Sine`,
  CapsuleRouting: (p) => `Cut into parts of ${p.size} numbers > Every part votes for ${p.wholes} capsule${Number(p.wholes) === 1 ? "" : "s"} > Add up the votes by trust > Squash the length below 1${Number(p.rounds) > 1 ? ` > Trust votes that agree, ${p.rounds} rounds in all` : ""}`,
  NormFreeStage: (p) => [
    split("Add", "GELU > 1×1 filters, half the channels > GELU > 3×3 filters in groups > GELU > 3×3 filters in groups > GELU > 1×1 filters > Turn channels up or down > Turn the block down", p.stride === 1 ? "" : "GELU > Average pool > 1×1 filters"),
    ...optional(Number(p.layers) > 1, `Repeat for ${p.layers} blocks`),
  ],
  HighResolution: (p) => {
    const sizes = Array.from({ length: Number(p.branches) }, (_, i) => `${i ? `1/${2 ** i} size` : "Full size"}: ${p.blocks} residual block${p.blocks === 1 ? "" : "s"}`);
    return [split("Each size gets the sum of all, resized to fit", ...sizes), ...optional(Number(p.rounds) > 1, `Repeat for ${p.rounds} rounds`), p.every ? "Enlarge every size and stack them" : "Keep the full size"];
  },
  UniRepLKBlock: (p) => [
    plus(
      ...(p.kernel === "3" ? ["One 3×3 filter per channel"] : [split("Add", `One ${p.kernel}×${p.kernel} filter per channel`, "Smaller filters per channel, most with gaps")]),
      "Batch norm > Turn channels up or down > Dense, 4× wider > GELU > Make channels compete > Dense, back to size > Batch norm > Volume dial per channel",
    ),
  ],
  SeparableUnit: () => ["One 3×3 filter per channel > Batch norm > ReLU > 1×1 filters > Batch norm > ReLU"],
  MobileOneBlock: (p, same) => [
    split("Add", `${p.copies} × one 3×3 filter per channel`, "One 1×1 filter per channel", ...(p.stride === 1 ? ["Batch norm"] : [])),
    "ReLU",
    same ? split("Add", `${p.copies} × 1×1 filters`, "Batch norm") : `${p.copies} × 1×1 filters, added up`,
    "ReLU",
  ],
  PartialConvBlock: (p) => [plus(split("Stack", `3×3 filters on 1/${p.share} of the channels`, ""), `1×1 filters, ${p.ratio}× wider > Batch norm > GELU > 1×1 filters`)],
  RepViTBlock: (p, same) => [
    ...(same ? [split("Add", "One 3×3 filter per channel", "One 1×1 filter per channel", ""), "Batch norm"] : ["One 3×3 filter per channel"]),
    ...optional(p.squeeze, "Turn channels up or down"),
    ...optional(!same, "1×1 filters"),
    plus("1×1 filters, 2× wider > GELU > 1×1 filters"),
  ],
  AtrousPyramid: (p) => [
    split("Stack", "1×1 filters", ...[1, 2, 3].map((i) => `${p.light ? "One 3×3 filter per channel" : "3×3 filters"}, pixels ${Number(p.gap) * i} apart${p.light ? " > 1×1 filters" : ""}`), "Average of the whole picture > 1×1 filters > Copy to every spot"),
    "1×1 filters > Batch norm, ReLU",
  ],
  NestedUBlock: (p) => [
    "3×3 filters > Batch norm, ReLU",
    plus(`3×3 filters on the way down, ${p.levels} levels`, p.gaps ? "Gaps in the filters double at every level" : "Halve the maps between levels", "3×3 filters on the way up > Stack with the maps from the way down at every level"),
  ],
  StripAttention: (p) => [
    plus("Batch norm", split("Add", [split("Multiply", ["1×1 filters > GELU > One 5×5 filter per channel", split("Add", "", "Strips of 7", "Strips of 11", "Strips of 21"), "1×1 filters"], "1×1 filters > GELU"), "1×1 filters"], ""), "Volume dial per channel"),
    plus(`Batch norm > 1×1 filters, ${p.ratio}× wider > One 3×3 filter per channel > GELU > 1×1 filters, back to size > Volume dial per channel`),
  ],
  CrossStageBlock: (p) => {
    const pair = "1×1 filters > 3×3 filters";
    return [split("Stack", ["1×1 filters, half the channels", p.add ? plus(pair) : pair, ...optional(Number(p.depth) > 1, `Repeat ${p.depth} times`)], "1×1 filters, half the channels"), "1×1 filters"];
  },
  DecoupledHead: (p) => {
    const convs = `3×3 filters${Number(p.depth) > 1 ? `, ${p.depth} times` : ""}`;
    return ["1×1 filters", split("Stack", `What is it? > ${convs}`, `Where is it? > ${convs}`)];
  },
  ELANBlock: (p) => {
    const steps = p.style === "neck" ? 2 * Number(p.rounds) : Number(p.rounds);
    const step = p.style === "neck" ? "3×3 filters" : "3×3 filters, twice";
    return [split("Stack", "1×1 filters", "1×1 filters", ...Array.from({ length: Math.min(steps, 3) }, (_, i) => ["1×1 filters", ...Array(i + 1).fill(step)].join(" > "))), ...optional(steps > 3, `Stack all ${steps} results along the chain`), "1×1 filters"];
  },
  TwoWayDown: (p) =>
    p.style === "full"
      ? [split("Stack", "1×1 filters > 3×3 filters, step 2", "Max pool, half the size > 1×1 filters")]
      : ["Average each pixel with its neighbors > Split the channels in half", split("Stack", "3×3 filters, step 2", "Max pool, half the size > 1×1 filters")],
  GELANBlock: ["1×1 filters", split("Stack", "", "Half the channels > Two-path block > 3×3 filters", "Half the channels > Two-path block > 3×3 filters > Two-path block > 3×3 filters"), "1×1 filters"],
  InvertedCSP: (p) => [
    "1×1 filters",
    split("Stack", "", ["Half the channels", plus("One 3×3 filter per channel > 1×1 filters, 2× wider", ...(p.wide ? [split("Add", "One 7×7 filter per channel", "One 3×3 filter per channel")] : ["One 3×3 filter per channel"]), "1×1 filters, narrow again > One 3×3 filter per channel")]),
    ...optional(Number(p.depth) > 1, `Keep adding, ${p.depth} rounds`),
    "1×1 filters",
  ],
  SeparateDown: (p) => `1×1 filters > Batch norm, SiLU > One 3×3 filter per channel${p.stride === 1 ? "" : `, step ${p.stride}`} > Batch norm`,
  GaussianSample: [split("Pick a random point", "Dense: the middle", "Dense: the spread"), "In training, pull it toward the center"],
  FiniteScalar: "Squash into a fixed range > Round to a few values > Scale to between -1 and 1",
  MaskedEncoder: (p) => [
    `Hide ${Math.round(Number(p.hide) * 100)}% of the tiles while training`,
    plus("Normalize > Every visible tile looks at every visible tile"),
    plus(`Normalize > Dense, ${p.inner} wide > GELU > Dense, back to size`),
    ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`),
    `Normalize > Dense, to ${p.size} numbers > Put a learned vector in every gap`,
  ],
  LongSkipTransformer: (p) => {
    const layers = Number(p.layers);
    const half = p.far ? Math.floor(layers / 2) : 0;
    const count = (k: number) => `${k} transformer layer${k === 1 ? "" : "s"}`;
    return half ? [split("Join, last with first", `${count(half)} > One more in the middle`, "Keep what each early layer saw"), `${count(half)}, each with one of the kept results`] : [plus("Normalize > Every tile looks at every tile"), plus(`Normalize > Dense, ${p.inner} wide > GELU > Dense, back to size`), ...optional(layers > 1, `Repeat ${layers} times`)];
  },
  DiffusionBlock: (p, same) => [
    split("Add", "Group norm > SiLU > 3×3 filters > Group norm > SiLU > 3×3 filters, zero at first", shortcut(same)),
    ...(p.look ? [plus("Group norm > Every spot looks at every spot > 1×1 filters, zero at first")] : []),
  ],
  PVTStage: (p) => [
    `Cut into ${p.patch}×${p.patch} tiles > Dense > Normalize > Add a learned place to each tile`,
    plus(Number(p.shrink) > 1 ? `Normalize > Make a copy ${p.shrink}× smaller > Every tile looks at the copy` : "Normalize > Every tile looks at every tile"),
    plus(`Normalize > Dense, ${p.ratio}× wider > GELU > Dense, back to size`),
    ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`),
  ],
  CvTStage: (p) => [
    `${p.kernel}×${p.kernel} filters${Number(p.stride) > 1 ? `, ${p.stride} pixels apart` : ""} > Normalize`,
    plus("Normalize", split("Compare each question with all keys", "One 3×3 filter per channel > Batch norm > Make questions", `One 3×3 filter per channel${Number(p.skip) > 1 ? `, ${p.skip} pixels apart` : ""} > Batch norm > Make keys and values`), "Add up the values > Dense"),
    DENSE_PART,
    ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`),
  ],
  CSWinStage: (p) => [
    `${p.kernel}×${p.kernel} filters${Number(p.stride) > 1 ? `, ${p.stride} pixels apart` : ""} > Normalize`,
    plus("Normalize > Split the channels in half", split("Stack", `Look up and down, ${p.stripe} wide > Add one 3×3 filter per channel`, `Look left and right, ${p.stripe} high > Add one 3×3 filter per channel`), "Dense"),
    DENSE_PART,
    ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`),
  ],
  DaViTStage: (p) => [
    `${p.kernel}×${p.kernel} filters${Number(p.stride) > 1 ? `, ${p.stride} pixels apart` : ""} > Normalize`,
    plus("One 3×3 filter per channel"),
    plus(`Normalize > Cut into ${p.window}×${p.window} windows > Spots look at spots`),
    plus("One 3×3 filter per channel"),
    DENSE_PART,
    "Do it all again, but now channels look at channels",
    ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`),
  ],
  BoTBlock: (p, same) => [split("Add", `1×1 filters, to a quarter of the channels > Every spot looks at every spot${p.stride === 1 ? "" : " > Average pool, half the size"} > 1×1 filters, to ${p.filters} channels`, shortcut(same)), "ReLU"],
  ConvTokenizer: (p) => [`${p.kernel}×${p.kernel} filters > ReLU > Max pool, half the size`, ...optional(Number(p.layers) > 1, `Repeat, ${p.layers} times in all`), "Line up the spots as a sequence"],
  SequencePool: [split("Multiply", "One score per step > Softmax: how much of each", ""), "Add up the steps"],
  MultiScaleLinearBlock: (p) => [
    plus("Make questions, keys and values", split("Stack", "", `Gather over ${p.near}×${p.near} spots`), "ReLU on questions and keys > Sum up keys and values in one small table > Every spot reads the table > 1×1 filters > Batch norm"),
    plus(`1×1 filters, ${p.ratio}× wider > One 3×3 filter per channel > 1×1 filters, back to size > Batch norm`),
  ],
  UniFormerBlock: (p) => [
    plus("One 3×3 filter per channel, to mark the place"),
    plus(p.look === "far" ? "Normalize > Every spot looks at every spot" : "Batch norm > 1×1 filters > One 5×5 filter per channel > 1×1 filters"),
    plus(`Normalize > Dense, ${p.ratio}× wider > GELU > Dense, back to size`),
  ],
  InvolutionLayer: (p) => [split("Multiply and add up", `1×1 filters, a quarter as wide > Batch norm, ReLU > 1×1 filters: one ${p.kernel}×${p.kernel} filter per pixel`, `The ${p.kernel}×${p.kernel} pixels around each pixel`)],
  RedNetBlock: (p, same) => [
    split("Add", ["1×1 filters, fewer channels > Batch norm, ReLU", split("Multiply and add up", `Make one ${p.kernel}×${p.kernel} filter per pixel`, `The ${p.kernel}×${p.kernel} pixels around it`), "Batch norm, ReLU > 1×1 filters, more channels > Batch norm"], shortcut(same)),
    "ReLU",
  ],
  SplitAttentionBlock: (p, same) => [
    split("Add", ["1×1 filters, fewer channels > Batch norm, ReLU", `${p.paths} path${p.paths === 1 ? "" : "s"} of 3×3 filters > Batch norm, ReLU`, split("Multiply", "Add the paths > Average each channel > Dense, ReLU, dense > Softmax: how much of each path", ""), "Add the paths", ...optional(Number(p.stride) > 1, "3×3 average pool"), "1×1 filters, more channels > Batch norm"], shortcut(same)),
    "ReLU",
  ],
  OmniBlock: (p, same) => [
    split("Add", ["Average each channel > Dense, ReLU", ...optional(Number(p.banks) > 1, `Blend ${p.banks} sets of filters`), "Adjust the filters by place, input channel and filter > 3×3 filters > Batch norm, ReLU > The same once more, without ReLU"], shortcut(same)),
    "ReLU",
  ],
  DeformableBlock: (p) => [plus("Normalize", split("Read and add up", "One 3×3 filter per channel > Normalize, GELU > Where to look, and how much each place counts", "Dense"), "Dense"), plus(`Normalize > Dense, ${p.ratio}× wider > GELU > Dense, back to size`)],
  ResMLPBlock: (p) => [plus("Scale and shift > One dense layer across the steps > Volume dial per feature"), plus(`Scale and shift > Dense, ${p.ratio}× wider > GELU > Dense, back to size > Volume dial per feature`)],
  GlobalFilterBlock: (p) => [plus(`Normalize > Fourier transform over height and width > Multiply each wave by a learned number > Transform back > Normalize > Dense, ${p.ratio}× wider > GELU > Dense, back to size`)],
  SpatialShiftBlock: (p) => [
    plus("Normalize > Dense > GELU", split("Stack", "Move right", "Move left", "Move down", "Move up"), "Dense"),
    plus(`Normalize > Dense, ${p.ratio}× wider > GELU > Dense, back to size`),
  ],
  RecursiveGateBlock: (p) => [
    plus("Normalize > Dense, 2× wider", split("Multiply", "A few channels", `One ${p.kernel}×${p.kernel} filter per channel`), ...optional(Number(p.order) > 1, "Dense, 2× wider > Multiply by the next filtered channels"), ...optional(Number(p.order) > 2, `Repeat, ${p.order} rounds in all`), "Dense > Volume dial per channel"),
    plus("Normalize > Dense, 4× wider > GELU > Dense, back to size > Volume dial per channel"),
  ],
  ConformerBlock: (p) => [
    plus(`Normalize > Dense, ${p.inner} wide > SiLU > Dense, back to size > Halve`),
    plus("Normalize > Every step looks at every step, knowing the distance"),
    plus(`Normalize > Dense, with a gate > One filter per feature, ${p.kernel} steps > Batch norm, SiLU > Dense`),
    plus(`Normalize > Dense, ${p.inner} wide > SiLU > Dense, back to size > Halve`),
    "Normalize",
  ],
  EBranchformerBlock: (p) => [
    plus(`Normalize > Dense, ${p.inner} wide > SiLU > Dense, back to size > Halve`),
    plus(
      split("Stack", "Normalize > Every step looks at every step, knowing the distance", [`Normalize > Dense, ${p.gate} wide > GELU > Split in half`, split("Multiply", `Normalize > One filter per feature, ${p.kernel} steps`, ""), "Dense, back to size"]),
      split("Add", `One filter per feature, ${p.kernel} steps`, ""),
      "Dense, back to size",
    ),
    plus(`Normalize > Dense, ${p.inner} wide > SiLU > Dense, back to size > Halve`),
    "Normalize",
  ],
  WhisperEncoder: (p) => [plus("Normalize > Every step looks at every step"), DENSE_PART, ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`)],
  SpeakerBlock: (p) => [
    plus(`Dense > ReLU, batch norm > Split into ${p.groups} groups > Filter each one together with the result before it > Put them back together > Dense > ReLU, batch norm`, split("Multiply", `Average over all steps > Dense, ${p.squeeze} wide > ReLU > Dense > Sigmoid`, "")),
  ],
  StatisticsPooling: ["Show every step the overall average and spread > Score every step, once per feature > Softmax", split("Stack", "Weighted average", "Weighted spread")],
  HeadwiseLSTM: (p) => [plus("Normalize", split("Multiply", `Make a question, a key and a value > One write and one forget gate per head > Update ${p.heads} table${Number(p.heads) === 1 ? "" : "s"} > Read the answer > Normalize`, "Dense > Sigmoid"), "Dense")],
  AttentiveSRU: (p) => [
    `Dense, down to ${p.inner}`,
    ...(p.attend ? [plus("Look at all earlier steps > Volume dial that starts at zero")] : []),
    "Normalize > Dense, three parts > Update the running state",
    "Blend the state with the input",
  ],
  OscillatorBank: (p) => [plus(`Normalize over the batch > Push ${p.state} spring${Number(p.state) === 1 ? "" : "s"} > Let them swing > Read where they are > GELU`, split("Multiply", "Dense", "Dense > Sigmoid"))],
  ClosedFormRNN: (p) => [`Join the input and the last state > Dense, ${p.inner} wide > SiLU`, split("Blend by the gate", "Dense > Tanh: first proposal", "Dense > Tanh: second proposal", "Two dense layers and the time passed > Sigmoid: the gate"), "Keep it as the new state"],
  DisentangledEncoder: (p) => [plus(split("Add up the scores", "Compare words with words", "Compare words with distances", "Compare distances with words"), "Add up the values by score"), "Normalize", plus(`Dense, ${p.inner} wide > GELU > Dense, back to size`), "Normalize", ...optional(Number(p.layers) > 1, `Repeat for ${p.layers} layers`)],
  FunnelBlock: (p) => [
    split("Add", [...optional(Number(p.shrink) > 1, `Average every ${p.shrink} steps to make the questions`), "Compare with all steps, by content and distance > Add up the values"], Number(p.shrink) > 1 ? `Average every ${p.shrink} steps` : ""),
    "Normalize",
    plus(`Dense, ${p.inner} wide > GELU > Dense, back to size`),
    "Normalize",
    ...optional(Number(p.layers) > 1, `Repeat for ${p.layers} layers${Number(p.shrink) > 1 ? ", without shortening again" : ""}`),
  ],
  NystromAttention: (p) => [plus("Normalize > Make questions, keys and values", split("Add", `Average them into ${p.landmarks} landmarks > Compare every step with the landmarks > Undo the overlap between landmarks > Add up the values`, `One filter per head, ${p.kernel} steps long`), "Dense")],
  ModernBertLayer: (p) => [plus(`Normalize > Make questions, keys and values > Turn them by their position > ${Number(p.reach) ? `Look at ${p.reach} steps to each side` : "Look at the whole text"} > Dense`), plus("Normalize", split("Multiply", `Dense, ${p.inner} wide > GELU`, `Dense, ${p.inner} wide`), "Dense, back to size")],
  PalmBlock: (p) => [plus("Normalize", split("Add", `Make ${p.heads} question${p.heads === 1 ? "" : "s"}, one shared key and value > Turn them by their position > Compare with all earlier steps > Add up the values`, [split("Multiply", `Dense, ${p.inner} wide > SiLU`, `Dense, ${p.inner} wide`), "Dense, back to size"]))],
  CappedAttention: (p) => [
    plus(
      `Normalize > ${p.groups === p.heads ? "Make questions, keys and values" : `Make ${p.heads} questions, ${p.groups} shared key${p.groups === 1 ? "" : "s"} and value${p.groups === 1 ? "" : "s"}`} > Turn them by their position`,
      p.window ? `Compare with the last ${p.window} step${p.window === 1 ? "" : "s"}` : "Compare with all earlier steps",
      `Level the scores off at ${p.cap} > Add up the values > Normalize again`,
    ),
  ],
  SwitchExperts: (p) => [plus(`Normalize > Router picks 1 of ${p.experts} > Dense, ${p.inner} wide > ReLU > Dense, back to size > Scale by how sure the router was`)],
  DepthRouter: (p) => [plus(`Score every step > Keep the best ${p.keep}% so far > Look back at the kept steps > Gated dense, ${p.inner} wide > Multiply by the score`)],
  ChunkedAttention: (p) => [plus("Normalize > Make questions, keys and values > Turn by position", ...optional(p.level, "Bring to the same size"), `Look back within the same ${p.chunk} step${p.chunk === 1 ? "" : "s"} > Dense`)],
  SharedKeyAttention: (p) => [plus("Normalize", split("Look back", `Squeeze to ${p.query} > Normalize > ${p.heads} question${p.heads === 1 ? "" : "s"} per step`, "One key and one value for all heads"), "Dense")],
  SigmoidExperts: (p) => [plus("Normalize", split("Add", ["Score each expert from 0 to 1", `Keep the best ${p.active} of ${p.experts}`, ...optional(p.even, "Make the scores add up to one"), "Blend their answers"], "Shared expert"), ...optional(p.after, "Normalize again"))],
  PerLayerInput: (p) => [split("Add", [split("Multiply", `Look up each letter, ${p.size} number${p.size === 1 ? "" : "s"}`, "Dense, from the sequence > GELU"), "Dense, back to size > Normalize"], "")],
  TransformerXLBlock: (p) => [plus(`Make a question, a key and a value > Compare with this segment of ${p.segment} and the one before > Add how well the distance fits > Blend the values by score > Dense`), "Normalize", plus(`Dense, ${p.inner} wide > ReLU > Dense, back to size`), "Normalize"],
  InfiniAttention: (p) => [plus("Normalize > Make a question, a key and a value", split("Blend with one learned gate per head", `Look back within the segment of ${p.segment}`, "Read the memory of all segments before"), p.delta ? "Write what is new into the memory" : "Write the segment into the memory", "Dense")],
  TestTimeLinear: (p) => [plus(`Normalize > Make a question, a key and a value > Let the tiny model guess the value from the key > Correct it by its error, written down every ${p.batch} step${Number(p.batch) === 1 ? "" : "s"} > Ask it the question > Normalize > Dense`)],
  MemoryHops: (p) => [`Store the last ${p.slots} step${Number(p.slots) === 1 ? "" : "s"} as keys and facts > Start with a fixed question`, split("Add", "Compare with the keys > Blend the facts by score", "Dense"), "ReLU on half the numbers", ...optional(Number(p.hops) > 1, `Repeat with the same weights, ${p.hops} hops in all`)],
  S5Block: (p) => [plus(`Normalize > All channels write into ${p.state} shared number${Number(p.state) === 1 ? "" : "s"} > Fade and turn each one > Read the state > GELU`, split("Multiply", "", "Dense > Sigmoid"))],
  MegaBlock: (p) => [
    "Normalize",
    split("Compare with all earlier steps", `${p.waves} fading average${Number(p.waves) === 1 ? "" : "s"} per channel > Make questions, keys and gates`, `Dense, ${p.inner} wide: the values`),
    "Gate > Dense, back to size > Add the averages",
    "A gate mixes the result with the input",
  ],
  FlooredMemory: (p) => [plus("Normalize", split("Read the answer from the memory", ["Dense > Sigmoid: how much to keep", ...optional(Number(p.floor), "Lift it above the learned floor"), "Fade the table and add the new values"], "Dense > SiLU: the question"), "Normalize > Dense")],
  FinchBlock: (p) => [
    plus("Normalize > Blend with the previous step, as the text asks", split("Multiply", "Choose how fast to fade > Fade the table and add a fact > Read the answer > Normalize", "Dense > SiLU"), "Dense"),
    plus("Normalize > Blend with the previous step", split("Multiply", `Dense, ${p.inner} wide > ReLU, squared > Dense, back to size`, "Dense > Sigmoid")),
  ],
  FeatureCross: (p) => [
    plus(split("Multiply", Number(p.rank) ? `Dense, squeezed to ${p.rank} > Dense, back to size` : "Dense, same size", "The original input")),
    ...optional(Number(p.layers) > 1, `Repeat, ${p.layers} layers in all`),
  ],
  FeatureTokens: (p) => `Multiply every number by its own ${p.size} weights > Add a vector for its column > Put a learned answer vector at the end`,
  FeatureTransformer: (p) => [
    plus("Normalize, but not in the first block > Every column looks at every column"),
    plus("Normalize", split("Multiply", `Dense, ${p.inner} wide`, `Dense, ${p.inner} wide > ReLU`), "Dense, back to size"),
    ...optional(Number(p.layers) > 1, `Repeat, ${p.layers} blocks in all`),
  ],
  SharedEnsemble: (p) => [
    `Hand the row to ${p.copies} cop${Number(p.copies) === 1 ? "y" : "ies"} > Each scales it its own way > One dense layer shared by all > Each scales the result and adds its own bias > ReLU`,
    ...optional(Number(p.layers) > 1, `Repeat, ${p.layers} layers in all`),
  ],
  WaveFeatures: (p) => [split("Stack", `${p.waves} wave${Number(p.waves) === 1 ? "" : "s"} per column > Mix them into ${Number(p.size) - 1} number${Number(p.size) === 2 ? "" : "s"}`, "")],
  ScaledDense: (p) => [...optional(p.dial, "One dial per input"), "Dense, divided by the root of the input size", split("Blend, with a learned share per neuron", p.bend === "mish" ? "Mish" : "SELU", "")],
  PatchSeries: (p) => [`Even out each signal > Cut into pieces of ${p.size} steps > Dense > Add a learned place`, plus("Every piece looks at every piece"), "Batch norm", plus("Dense, wider > GELU > Dense, back to size"), "Batch norm", ...optional(Number(p.layers) > 1, `Repeat the attention and dense parts ${p.layers} times`)],
  SignalAttention: (p) => ["Even out each signal > Turn the table on its side > Dense, one vector per signal", plus("Every signal looks at every signal"), "Normalize", plus("Dense, wider > GELU > Dense, back to size"), "Normalize", ...optional(Number(p.layers) > 1, `Repeat the attention and dense parts ${p.layers} times`), "Normalize"],
  SeriesMixer: [plus("Batch norm > Dense across time > ReLU"), plus("Batch norm > Dense across features > ReLU > Dense, back to size")],
  ResidualForecast: (p) => ["Four dense layers with ReLU", split("Hand on both", "Dense, the part it explains > Subtract it from the input", "Dense, its share of the forecast > Add it to the total"), ...optional(Number(p.blocks) > 1, `Repeat for ${p.blocks} blocks`), "Keep the total forecast"],
  SplitLinear: (p) => [split("Add", `Average over ${p.window} steps > Dense across time`, "Subtract that average > Dense across time")],
  DuelingHead: (p) => [split("Add", `Dense, ${p.units} wide > ReLU > Dense: how good it is overall`, `Dense, ${p.units} wide > ReLU > Dense, one per answer > Subtract the average`)],
  ImpalaStage: (p) => ["3×3 filters > Max pool, halves the picture", ...Array.from({ length: Math.min(2, Number(p.blocks)) }, () => plus("ReLU > 3×3 filters > ReLU > 3×3 filters")), ...optional(Number(p.blocks) > 2, `${p.blocks} such blocks in all`)],
  SoftSlotExperts: (p) => [`Blend all places into ${Number(p.experts) * Number(p.slots)} slots > Each of ${p.experts} experts takes ${p.slots} > Dense, ${p.inner} wide > ReLU > Dense, back to size > Blend the answers for every place`],
  SimbaBlock: (p) => [plus(`Normalize > Dense, ${p.expand}× wider > ReLU > Dense, back to size`)],
  UnitSphereStart: (p) => `Add the constant ${p.shift} > Scale to length 1 > Dense, ${p.units} wide > Volume dial per neuron > Scale to length 1`,
  SimbaV2Block: (p) => [split("Move part of the way", `Dense, ${p.expand}× wider > Volume dial per neuron > ReLU > Dense, back to size > Scale to length 1`, ""), "Scale to length 1"],
  GatedTransformerXL: (p) => {
    const parts = ["Normalize > Make questions, keys and values > Compare with all earlier steps, by content and distance > Add up the values > ReLU", `Normalize > Dense, ${p.inner} wide > ReLU > Dense, back to size > ReLU`];
    return parts.map((part) => split(p.gate ? "Gate: how much to replace" : "Add", part, ""));
  },
  TrajectoryTransformer: (p) => [
    split("Line up as three words per step", "Goal > Dense", "Situation > Dense", "Move > Dense"),
    "Add the step number > Normalize",
    plus("Normalize > Look at all earlier words"),
    plus("Normalize > Dense, 4× wider > GELU > Dense, back to size"),
    ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`),
    "Normalize > Keep the word of each situation",
  ],
  LatentDense: (p) => `Dense > Normalize > ${p.ending === "simnorm" ? `Softmax in groups of ${p.group}` : "Mish"}`,
  ImaginedSteps: (p) => [
    split("Join", "", "Two dense layers > Dense > Tanh: the move"),
    `Two dense layers > Dense > Normalize > Softmax in groups of ${p.group}: what the world looks like next`,
    ...optional(Number(p.steps) > 1, `Start over from the prediction, ${p.steps} steps in all`),
  ],
  TokenLearner: (p) => [split("Multiply", `Normalize > Dense, ${p.inner} wide > GELU > Dense, ${p.tokens} scores per place > Softmax over all places`, "All places"), "Add up the places"],
  FilmConv1d: (p, same) => [split("Add", [split("Scale, then shift", `${p.filters} filters, ${p.kernel} wide > Normalize in 8 groups > Mish`, "Guide > Mish > Dense: a scale and a shift per channel"), `${p.filters} filters, ${p.kernel} wide > Normalize in 8 groups > Mish`], shortcut(same))],
  ActionQueries: (p) => [
    `${p.steps} learned questions`,
    plus("Moves look at each other"),
    "Normalize",
    plus("Moves look at the input"),
    "Normalize",
    plus(`Dense, ${p.inner} wide > ReLU > Dense, back to size`),
    "Normalize",
    ...optional(Number(p.layers) > 1, `Repeat, ${p.layers} layers`),
    "Normalize",
  ],
  ProbePool: ["One learned question looks at every step", plus("Normalize > Dense, 4× wider > GELU > Dense, back to size")],
  QueryPool: (p) => [`${p.queries} learned quer${Number(p.queries) === 1 ? "y" : "ies"} > Normalize queries and input > Each query looks at every step > Dense`],
  QueryFormer: (p) => [
    `Start with ${p.queries} learned queries > Normalize`,
    plus("Queries look at each other"),
    "Normalize",
    plus("Queries look at the input, in every other layer"),
    "Normalize",
    plus("Dense, 4× wider > GELU > Dense, back to size"),
    "Normalize",
    ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`),
  ],
  ClosestMatch: (p) => [
    split("Compare every piece with every letter", "Data > Scale each piece to length 1", "Captions > Scale each letter to length 1"),
    p.keep === "best" ? "Keep only the best pair" : "Keep the best letter for each piece > Average over the pieces",
    "Multiply by a learned sharpness",
  ],
  FourierOperator: (p) => [split("Add", `Take apart into waves > Keep the ${p.modes} slowest each way > Mix the channels of each wave > Put the maps back together`, "1×1 filters"), "GELU"],
  SliceAttention: (p) => [
    plus(`Normalize > 3×3 filters > Sort every spot into ${p.slices} group${p.slices === 1 ? "" : "s"} > Average each group > Every group looks at every group > Hand back to the spots > Dense`),
    plus(`Normalize > Dense, ${p.ratio}× wider > GELU > Dense, back to size`),
  ],
  VisionGraphBlock: (p) => [
    plus("1×1 filters > Batch norm", split("Stack", "", `Find the ${p.neighbors} most similar spot${p.neighbors === 1 ? "" : "s"}${Number(p.gap) > 1 ? `, taking one in ${p.gap}` : ""} > Keep the largest difference per channel`), "1×1 filters, in 4 groups > Batch norm > GELU > 1×1 filters > Batch norm"),
    plus(`1×1 filters, ${p.ratio}× wider > Batch norm > GELU > 1×1 filters > Batch norm`),
  ],
  PicturePoints: (p) => [`Find the ${p.points} brightest pixel${p.points === 1 ? "" : "s"}`, split("Stack", "Place: across and down", "Color")],
  InducedSetAttention: (p) => [split("Every point reads the notes", `${p.inducing} learned vector${p.inducing === 1 ? "" : "s"} read${p.inducing === 1 ? "s" : ""} all points > Add and normalize > Dense, ReLU > Add and normalize`, ""), "Add and normalize > Dense, ReLU > Add and normalize"],
  AttentionSetPool: (p) => [split("Questions read the points", `${p.seeds} learned question${p.seeds === 1 ? "" : "s"}`, ""), "Add and normalize > Dense, ReLU > Add and normalize"],
  SelfTaughtTransformer: (p) => [
    ...optional(Number(p.spare) > 0, `Add ${p.spare} spare tile${p.spare === 1 ? "" : "s"}`),
    plus(`Normalize > Make questions, keys and values${p.rotary ? " > Turn questions and keys by row and column" : ""} > Every tile looks at every tile > Volume dial per channel`),
    plus(`Normalize > ${p.style === "gelu" ? `Dense, ${p.inner} wide > GELU > Dense, back to size` : `Gated dense, ${p.inner} wide`} > Volume dial per channel`),
    ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`),
  ],
  EvaTransformer: (p) => [
    plus("Normalize > Make questions, keys and values > Turn questions and keys by row and column > Every tile looks at every tile"),
    plus("Normalize", split("Multiply", `Dense, ${p.inner} wide > SiLU`, `Dense, ${p.inner} wide`), ...optional(p.level, "Normalize again"), "Dense, back to size"),
    ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`),
  ],
  HieraBlock: (p) => {
    const where = Number(p.window) > 0 ? `Cut into ${p.window}×${p.window} windows` : "Take the whole picture";
    return [split("Add", ["Normalize", where, split("Compare, then add up the values", p.shrink ? "Questions > Keep the strongest of every 2×2" : "Questions", "Keys and values")], p.shrink ? "Dense, if the filters change > Keep the strongest of every 2×2" : ""), DENSE_PART];
  },
  TiledPosition: (p) => [split("Add", "", `Coarse ${p.coarse}×${p.coarse} map > Stretch it over the picture`, `Small ${p.window}×${p.window} map > Repeat it in every window`)],
  ParallelStream: (p) => [
    plus("Normalize > One dense table for everything", split("Stack", "Normalize questions and keys > Turn them by row and column > Every tile looks at every tile", `GELU, ${p.inner} wide`), "One dense table back to size"),
    ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`),
  ],
  SanaBlock: (p) => [
    plus("Normalize > Make questions, keys and values > ReLU on questions and keys > Sum up the whole picture in one small table > Every tile reads that table > Dense"),
    plus(`Normalize > Dense, ${2 * Number(p.inner)} wide > SiLU > One 3×3 filter per channel`, split("Multiply", "First half", "Second half > SiLU"), "Dense, back to size"),
    ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`),
  ],
  SpaceToChannelDown: (p) => [split("Add", `3×3 filters, few channels > Move ${p.factor}×${p.factor} pixels into channels`, `Move ${p.factor}×${p.factor} pixels into channels > Average groups of channels`)],
  ChannelToSpaceUp: (p) => [split("Add", "3×3 filters, many channels", "Copy the channels"), `Lay the channels out as ${p.factor}×${p.factor} pixels`],
  TiTokEncoder: (p) => [
    `Add ${p.tokens} learned vector${p.tokens === 1 ? "" : "s"} > Normalize`,
    plus("Normalize > Everything looks at everything"),
    plus(`Normalize > Dense, ${p.inner} wide > GELU > Dense, back to size`),
    ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`),
    `Drop the tiles > Normalize > Dense, to ${p.size} number${p.size === 1 ? "" : "s"} > Swap for the closest of ${p.codes} codes`,
  ],
  TiTokDecoder: (p) => [
    split("Join", `${p.tiles} empty tile${p.tiles === 1 ? "" : "s"} that know${p.tiles === 1 ? "s" : ""} only the place`, "Codes > Dense, wider > Add the place in the list"),
    "Normalize",
    plus("Normalize > Everything looks at everything"),
    plus(`Normalize > Dense, ${p.inner} wide > GELU > Dense, back to size`),
    ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`),
    "Drop the codes > Normalize",
  ],
  MapEncoder: [split("Add", "Add row and column to questions and keys > Every spot looks at every spot", ""), "Normalize", split("Add", "Dense, wider > GELU > Dense, back to size", ""), "Normalize"],
  RepCSPBlock: (p) => [
    split("Add", ["1×1 filters", split("Add", "3×3 filters", "1×1 filters"), "SiLU", ...optional(Number(p.depth) > 1, `Repeat ${p.depth} times`)], "1×1 filters"),
    ...optional(p.narrow, "1×1 filters, back to full width"),
  ],
  CSPNeXtBlock: (p) => {
    const round = "3×3 filters > One 5×5 filter per channel > 1×1 filters";
    return [split("Stack", ["1×1 filters, half the channels", ...(p.skip ? [plus(round)] : [round]), ...optional(Number(p.depth) > 1, `Repeat ${p.depth} times`)], "1×1 filters, half the channels"), "Turn channels up or down > 1×1 filters"];
  },
  HypergraphBlock: (p) => {
    const groups = `Sort spots into ${p.edges} group${Number(p.edges) === 1 ? "" : "s"} > Sum up each group > Tell every spot`;
    return ["1×1 filters > Split the channels in three", split("Stack", "", [plus(groups)], [plus(groups)], ["Small filters, one per channel", ...optional(Number(p.depth) > 1, `Keep adding, ${p.depth} rounds`)]), "1×1 filters"];
  },
  GatedTunnel: [split("Add", "", "Second branch > Volume dial")],
  SpaceTimeTransformer: (p) => [
    `Split the steps into ${p.frames} frame${Number(p.frames) === 1 ? "" : "s"}`,
    plus("Normalize > Make questions, keys and values", ...optional(p.level, "Even out questions and keys"), "Look at every tile of the same frame"),
    plus("Normalize > Make questions, keys and values", ...optional(p.level, "Even out questions and keys"), "Look at the same spot in this and earlier frames"),
    plus(`Normalize > Dense, ${p.inner} wide > GELU > Dense, back to size`),
    ...optional(Number(p.layers) > 1, `Repeat for ${p.layers} layers`),
  ],
  FramePredictor: (p) => [
    plus(`Normalize > Make questions, keys and values > Hide all later frames > Look at the rest, ${p.size} numbers per head`),
    plus(`Normalize > Dense, ${p.inner} wide > GELU > Dense, back to size`),
    ...optional(Number(p.layers) > 1, `Repeat for ${p.layers} layers`),
  ],
  VideoRotary: (p) => [
    plus("Normalize > Make questions, keys and values > Turn questions and keys by frame, row and column > Look at every tile of every frame"),
    plus(`Normalize > Dense, ${p.inner} wide > GELU > Dense, back to size`),
    ...optional(Number(p.layers) > 1, `Repeat for ${p.layers} layers`),
  ],
  TwoExperts: (p) => [
    split("Side by side", ["Big network: start with the tiles", plus("Normalize > Tiles look at tiles"), plus(`Normalize > Gated dense, ${p.inner} wide`)], [`Small network: start with ${p.moves} learned vector${p.moves === 1 ? "" : "s"}`, plus("Normalize > Moves look at tiles and moves"), plus(`Normalize > Gated dense, ${p.smallInner} wide`)]),
    ...optional(Number(p.layers) > 1, `Repeat for ${p.layers} layers`),
    "Keep the moves > Normalize",
  ],
  LookThenPlan: (p) => [
    `Start with ${p.moves} learned vector${p.moves === 1 ? "" : "s"}`,
    plus("Normalize > Look at the picture"),
    plus(`Normalize > Dense, ${p.inner} wide > GELU > Dense, back to size`),
    ...(Number(p.layers) > 1 ? [plus("Normalize > Look at the other moves"), plus(`Normalize > Dense, ${p.inner} wide > GELU > Dense, back to size`)] : []),
    ...optional(Number(p.layers) > 2, `Keep taking turns, ${p.layers} layers in all`),
    "Normalize",
  ],
  MixtureOfBlocks: (p) => [plus("Normalize", split("Compare", "Make questions, turned by position", `Make keys, turned by position > Average them over every ${p.block} steps`), `Keep the best ${p.pick} block${p.pick === 1 ? "" : "s"}, always with its own > Read only the steps in there`)],
  TensorProductAttention: (p) => [plus("Normalize", split("Look back", [split("Multiply and add up", `${p.ask} short list${p.ask === 1 ? "" : "s"} across the heads`, `${p.ask} along each head, turned by position`), "Questions"], [split("Multiply and add up", `${p.keep} stored list${p.keep === 1 ? "" : "s"} across the heads`, `${p.keep} stored along each head, keys turned by position`), "Keys and values"]), "Mix the heads")],
  ForgettingAttention: (p) => [
    plus(
      "Normalize",
      split("Add", ["Make questions, keys and values", ...optional(p.pro, "Blend keys and values with the step before"), "Compare"], "Forget gate for each head > Multiply the gates since each older step > Take the logarithm"),
      "Softmax > Read the values",
      ...optional(p.pro, "Normalize > Output gate"),
    ),
  ],
  PowerRetention: [plus("Normalize", split("Multiply", "Make questions and keys, turned by position > Compare > Square", "Gate for each step > Fade older steps"), "Divide by the total > Read the values")],
  LetterPatches: (p) => [`Join every ${p.size} letters > Move all patches one place later > Put a learned patch in front`],
  PatchesToLetters: (p) => [`Cut each patch into ${p.size} pieces > Dense, one piece at a time`],
  PatchLocalAttention: (p) => [plus(`Normalize > Cut into patches of ${p.size} letters > Compare with earlier letters of the same patch > Add up the values`)],
  LetterGrams: (p) => [split("Average", "Look up the letter", `Look up the last 3 letters${Number(p.longest) > 3 ? `, up to the last ${p.longest}` : ""}`)],
  WordPatches: (p) => [`Cut after every space > Largest values of each word > Dense, ${p.pieces} question${p.pieces === 1 ? "" : "s"} per word`, plus("Normalize > Compare with the letters of the word > Add up the values")],
  WordsToLetters: (p) => [split("Add", `Find the last finished word > Dense, ${p.pieces} piece${p.pieces === 1 ? "" : "s"} per word > Each letter compares the pieces > Add up the values`, "")],
  DynamicChunks: (p) => [split("Add", ["Compare each letter with the one before > Cut where they differ > Keep the first letter of each chunk", plus("Look back at earlier chunks"), plus(`Dense, ${p.inner} wide, gated`), ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`), "Blend unsure chunks with the one before > Copy back to every letter"], "Dense")],
  TanhTransformer: (p) => [plus("Dynamic Tanh > Look back, with rotary positions"), plus(`Dynamic Tanh > Gated dense, ${p.inner} wide`)],
  MixtureOfRecursions: (p) => [
    `Pick 1 to ${p.rounds} rounds for each step`,
    split("Add", ["Normalize > Look back at steps that are still active"], ""),
    plus(`Normalize > Gated dense, ${p.inner} wide`),
    ...optional(Number(p.layers) > 1, `Repeat for ${p.layers} layers`),
    "Scale by the score of this round",
    "Steps that are done add their input and leave",
    ...optional(Number(p.rounds) > 1, "The others start over with the same weights"),
  ],
  ThoughtMachine: (p) => [
    "See which neurons fire together > Make a question > Look at the input",
    split("Stack", "", "State of the neurons"),
    "Dense, gated > Normalize",
    `Each neuron reads its last ${p.memory} signal${p.memory === 1 ? "" : "s"} with its own small network`,
    `Repeat for ${p.ticks} tick${p.ticks === 1 ? "" : "s"}`,
    `Answer with ${p.pairs} pair${p.pairs === 1 ? "" : "s"} of neurons`,
  ],
  SeriesPatches: (p) => [
    p.scale === "past" ? "Even out with the past so far" : "Even out with the whole series",
    ...optional(p.scale === "arcsinh", "Squeeze the spikes"),
    `Cut into pieces of ${p.size}`,
    Number(p.inner) ? split("Add", `Dense, ${p.inner} wide > ${p.act === "relu" ? "ReLU" : "SiLU"} > Dense`, "Dense") : "Dense",
  ],
  TimesBlock: [plus("Normalize > Make a question, a key and a value > Turn by position > Normalize, scale the questions > Look at the past only > Dense > Normalize"), plus("Normalize > Dense, wider > SiLU > Dense, back to size > Normalize")],
  GroupSeriesBlock: (p) => [plus("Normalize > Look along each series"), plus(`Normalize > Look across ${p.series} series at the same moment`), plus("Normalize > Dense, wider > ReLU > Dense, back to size")],
  AdaptivePatchMixer: (p) => [
    ...optional(Number(p.pieces) > 1, `Cut every step into ${p.pieces}`),
    plus("Normalize > Flip steps and features > Dense, 2× wider > GELU > Dense, back to size", split("Multiply", "", "Dense > Softmax"), "Flip back"),
    plus("Normalize > Dense, 2× wider > GELU > Dense, back to size", split("Multiply", "", "Dense > Softmax")),
    ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`),
    ...optional(Number(p.pieces) > 1, "Glue the steps back together"),
  ],
  Match: [split("Compare", "Data > Scale to length 1", "Captions > Scale to length 1"), "Multiply by a learned sharpness"],
  PatchMerge: "Normalize > Join every 2×2 pixels",
  SwinBlock: (p) => [plus(p.grid ? `Normalize > Group ${p.window}×${p.window} pixels spread over the picture > Attention inside each group` : `Normalize > ${p.shift ? "Slide the picture half a window > " : ""}Cut into ${p.window}×${p.window} windows > Attention inside each window${p.shift ? " > Slide back" : ""}`), DENSE_PART],
  FireModule: ["1×1 filters, very few > ReLU", split("Stack", "1×1 filters", "3×3 filters"), "ReLU"],
  XceptionBlock: (p, same) => [split("Add", ["ReLU > One 3×3 filter per channel > 1×1 filters > Batch norm", `Repeat ${p.layers} times`, ...optional(p.stride !== 1, "Max pool")], shortcut(same))],
  ShuffleUnit: (_p, same) => [...optional(same, "Split the channels in half"), split("Stack", "1×1 filters > One 3×3 filter per channel > 1×1 filters", same ? "" : "One 3×3 filter per channel > 1×1 filters"), "Shuffle the channels"],
  ConvMixerBlock: (p) => [plus(`One ${p.kernel}×${p.kernel} filter per channel > GELU, batch norm`), "1×1 filters > GELU, batch norm"],
  PoolFormerBlock: [plus("Normalize > Average with the neighbors"), DENSE_PART],
  Highway: [split("Blend", "Dense > ReLU", "Dense > Sigmoid: how much to change", "")],
  KAN: [split("Add", "SiLU > Dense", "Place each input on its curve > Weigh the pieces of the curve")],
  FourierMix: [plus("Fourier transform over steps and features > Keep the real part"), "Normalize"],
  GatedMLP: [plus("Normalize > Dense, wider > GELU > Split in half", split("Multiply", "", "Normalize > Mix across the steps"), "Dense, back to size")],
  WaveNetBlock: (p) => [plus(`Read ${p.kernel} steps, ${p.dilation} apart`, split("Multiply", "Tanh", "Sigmoid"), "Dense")],
  MixerBlock: [plus("Normalize > Dense network across the steps"), plus("Normalize > Dense network across the features")],
  TransformerEncoder: (p) => [split("Add", "Every step looks at every step", ""), "Normalize", split("Add", `Dense, ${p.ff} wide > ReLU > Dense, back to size`, ""), "Normalize", ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`)],
  TransformerDecoder: (p) => [split("Add", "Every step looks back", ""), "Normalize", split("Add", `Dense, ${p.ff} wide > ReLU > Dense, back to size`, ""), "Normalize", ...optional(Number(p.layers) > 1, `Repeat ${p.layers} times`)],
  CausalAttention: [plus("Normalize > Make a question, a key and a value > Compare the question with all earlier keys > Softmax: how much of each > Add up the values")],
  GroupedAttention: (p) => [
    plus(
      `${p.before ? "Normalize > " : ""}${p.groups === p.heads ? "Make questions, keys and values" : `Make ${p.heads} questions, ${p.groups} shared key${p.groups === 1 ? "" : "s"} and value${p.groups === 1 ? "" : "s"}`}`,
      ...optional(p.gate || p.level, "Normalize questions and keys"),
      ...optional(p.rotary, p.partial ? "Turn half of each by its position" : "Turn them by their position"),
      p.window ? `Compare with the last ${p.window} steps` : "Compare with all earlier steps",
      "Add up the values",
      ...optional(p.exclusive, "Take out what the step said itself"),
      ...optional(p.gate, "Gate: how much to pass on"),
      ...optional(p.after, p.before ? "Normalize again" : "Normalize"),
    ),
  ],
  LatentAttention: (p) => [plus(`Normalize > Squeeze each step to ${p.latent} numbers > Store those > Expand to keys and values > Compare with all earlier steps`, ...optional(p.gate, "Gate: how much to pass on"))],
  DiffAttention: [plus("Normalize", split("Subtract", "First look back > Softmax", "Second look back > Softmax > Scale"), "Add up the values > Normalize")],
  Retention: [plus("Normalize", split("Multiply", "Compare with earlier steps > Fade by distance > Add up the values", "Dense > SiLU"), "Dense")],
  LinearAttention: memory("Add key and value to the memory"),
  DeltaNet: (p) => memory("Look up what the memory says", "Write only the difference", ...again(p)),
  GatedDeltaNet: (p) => memory("Fade the whole memory a little", "Write only the difference", ...again(p)),
  KimiDelta: memory("Fade every channel at its own speed", "Write only the difference"),
  Mamba: (p) => {
    const read = "Glance at the last 4 steps > Choose what to write and forget > Update the running state";
    return [plus("Normalize > Dense, wider", split("Multiply", p.both ? [split("Average", `Start to end > ${read}`, `End to start > ${read}`)] : read, "SiLU"), "Dense, back to size")];
  },
  Mamba2: (p) => [plus("Normalize > Dense, wider", split("Multiply", `Glance at the last 4 steps > Compare what is read with what was written > Fade by distance, ${p.heads} speed${p.heads === 1 ? "" : "s"} > Add up the values`, "SiLU"), "Normalize > Dense, back to size")],
  RWKVTime: [plus("Normalize > Blend with the previous step", split("Multiply", "Fade the table, channel by channel > Correct one entry > Read the answer > Normalize", "Dense, narrow > Sigmoid > Dense"), "Dense")],
  RWKVChannel: (p) => [plus(`Normalize > Blend with the previous step > Dense, ${p.inner} wide > ReLU, squared > Dense, back to size`)],
  GriffinBlock: [plus("Normalize", split("Multiply", "Dense > Glance at the last 4 steps > Update a running average per channel", "Dense > GELU"), "Dense")],
  MatrixLSTM: [plus("Normalize > Dense, 2× wider", split("Multiply", "Glance at the last 4 steps > Write and forget gates > Update a table", "SiLU"), "Dense, back to size")],
  FeedForward: (p) => [plus(...optional(p.before, "Normalize"), ...(p.style === "gelu" ? [`Dense, ${p.inner} wide > GELU > Dense, back to size`] : []), ...(p.style === "gelu" ? [] : [split("Multiply", `Dense, ${p.inner} wide > ${{ swiglu: "SiLU", geglu: "GELU", situ: "SiTU" }[String(p.style)]}`, `Dense, ${p.inner} wide`), "Dense, back to size"]), ...optional(p.after, p.before ? "Normalize again" : "Normalize"))],
  MixtureOfExperts: (p) => {
    const chosen = `Router picks ${p.active} of ${p.experts} > Those experts work${Number(p.latent) ? ` in ${p.latent} numbers` : ""} > Blend by score`;
    return [plus("Normalize", ...(p.shared ? [split("Add", chosen, "Shared expert")] : [chosen]))];
  },
  AttentionResidual: "Normalize every earlier result > Score each one > Blend them by score",
};

/** null for layers that are a single step already. `same`: the shape does not change on the way through. */
export function insideOf(type: LayerType, params: Params, same = true): Flow | null {
  const lane = INSIDE[type];
  return lane ? flow(typeof lane === "function" ? lane(params, same) : lane) : null;
}
