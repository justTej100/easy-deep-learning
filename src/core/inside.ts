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
      ...optional(p.rotary, "Turn them by their position"),
      p.window ? `Compare with the last ${p.window} steps` : "Compare with all earlier steps",
      "Add up the values",
      ...optional(p.gate, "Gate: how much to pass on"),
      ...optional(p.after, p.before ? "Normalize again" : "Normalize"),
    ),
  ],
  LatentAttention: (p) => [plus(`Normalize > Squeeze each step to ${p.latent} numbers > Store those > Expand to keys and values > Compare with all earlier steps`, ...optional(p.gate, "Gate: how much to pass on"))],
  DiffAttention: [plus("Normalize", split("Subtract", "First look back > Softmax", "Second look back > Softmax > Scale"), "Add up the values > Normalize")],
  Retention: [plus("Normalize", split("Multiply", "Compare with earlier steps > Fade by distance > Add up the values", "Dense > SiLU"), "Dense")],
  LinearAttention: memory("Add key and value to the memory"),
  DeltaNet: memory("Look up what the memory says", "Write only the difference"),
  GatedDeltaNet: memory("Fade the whole memory a little", "Write only the difference"),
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
