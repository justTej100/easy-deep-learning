import { autoFix, layout, makeEdge, makeNode } from "./graph";
import { buildChain, parseRecipe } from "./recipe";
import type { DataConfig, LayerType, Params, Project } from "./types";

export type Template = { id: string; name: string; blurb: string; build: () => Project };

const fromRecipe = (id: string, name: string, blurb: string, data: DataConfig["id"], text: string, training?: Partial<Project["training"]>): Template => ({
  id,
  name,
  blurb,
  build: () => {
    const r = parseRecipe(text);
    return buildChain(r.layers, { name, data: { id: data }, goal: r.goal, training });
  },
});

/** Nodes as [id, type, params], edges as "a>b>c" paths. */
function wired(id: string, name: string, blurb: string, data: DataConfig["id"], nodes: Array<[string, LayerType, Params?]>, paths: string[], training?: Partial<Project["training"]>): Template {
  return {
    id,
    name,
    blurb,
    build: () =>
      autoFix(
        layout({
          version: 2,
          name,
          data: { id: data },
          training: { optimizer: "adam", lr: 0.002, batchSize: 32, epochs: 8, ...training },
          nodes: [makeNode("Input", undefined, "input"), ...nodes.map(([nid, type, params]) => makeNode(type, params, nid)), makeNode("Output", undefined, "output")],
          edges: paths.flatMap((path) => {
            const ids = path.split(">");
            return ids.slice(1).map((t, i) => makeEdge(ids[i], t));
          }),
          autoLayout: true,
        }),
      ),
  };
}

export const TEMPLATES: Template[] = [
  fromRecipe("digit-cnn", "Digit reader", "A small conv net. The best place to start.", "digits", "conv 8 3x3 > relu > pool > conv 16 3x3 > relu > pool > flatten > dense 32 > relu"),
  wired(
    "yolo",
    "Object finder (YOLO)",
    "A small YOLO-style detector that draws boxes around shapes.",
    "shapes",
    [
      ["stem", "ConvBlock", { filters: 16, stride: 2 }],
      ["down1", "ConvBlock", { filters: 32, stride: 2 }],
      ["csp1", "CSPBlock", { filters: 32, depth: 1 }],
      ["down2", "ConvBlock", { filters: 64, stride: 2 }],
      ["csp2", "CSPBlock", { filters: 64, depth: 1 }],
      ["sppf", "PyramidPool"],
      ["up", "Upsample", { scale: 2 }],
      ["join", "Concat"],
      ["csp3", "CSPBlock", { filters: 48, depth: 1 }],
    ],
    ["input>stem>down1>csp1>down2>csp2>sppf>up>join>csp3>output", "csp1>join"],
    { epochs: 15 },
  ),
  fromRecipe("gpt", "Tiny GPT", "Learns to write Shakespeare one letter at a time.", "text", "embed 128 > position > gpt 3 4 512 > layernorm", { lr: 0.001, batchSize: 64, epochs: 10 }),
  fromRecipe("vit", "Vision transformer", "Cuts a digit into tiles and reads them like words.", "digits", "patches 4 48 > position > transformer 2 4 96 > layernorm > globalavg", { lr: 0.001, batchSize: 64, epochs: 10 }),
  fromRecipe("clothing-cnn", "Clothing sorter", "The same idea, with dropout to stop memorizing.", "fashion", "conv 12 3x3 > relu > pool > conv 24 3x3 > relu > pool > flatten > dense 48 > relu > dropout 0.25"),
  fromRecipe("spiral-mlp", "Spiral untangler", "Dense layers only. The fastest one to train.", "spiral", "dense 24 > tanh > dense 24 > tanh", { lr: 0.01, epochs: 30 }),
  wired(
    "resnet",
    "Skip connections",
    "A ResNet-style block with a shortcut.",
    "digits",
    [
      ["stem", "Conv2d", { filters: 12 }],
      ["stem_relu", "ReLU"],
      ["pool", "MaxPool2d"],
      ["conv_a", "Conv2d", { filters: 12 }],
      ["bn", "BatchNorm"],
      ["relu_a", "ReLU"],
      ["conv_b", "Conv2d", { filters: 12 }],
      ["add", "Add"],
      ["relu_b", "ReLU"],
      ["gap", "GlobalAvgPool"],
    ],
    ["input>stem>stem_relu>pool>conv_a>bn>relu_a>conv_b>add>relu_b>gap>output", "pool>add"],
    { lr: 0.005 },
  ),
  wired(
    "inception",
    "Side by side filters",
    "Small and large filters look at once, then merge.",
    "fashion",
    [
      ["small", "Conv2d", { filters: 8, kernel: 3, padding: 1 }],
      ["large", "Conv2d", { filters: 8, kernel: 7, padding: 3 }],
      ["join", "Concat"],
      ["relu", "ReLU"],
      ["pool", "MaxPool2d", { size: 4, stride: 4 }],
      ["flat", "Flatten"],
    ],
    ["input>small>join>relu>pool>flat>output", "input>large>join"],
  ),
  fromRecipe("autoencoder", "Autoencoder", "Squeezes a digit into 16 numbers, then redraws it.", "digits", "flatten > dense 96 > relu > dense 16 > relu > dense 96 > relu > rebuild", { epochs: 12 }),
  fromRecipe("wave-gru", "Signal listener", "A GRU that names waveforms step by step.", "waves", "conv1d 12 5x5 s2 > relu > gru 24", { lr: 0.005, epochs: 12 }),
  fromRecipe("review-transformer", "Review reader", "A tiny transformer that reads sentiment.", "reviews", "embed 24 > position > transformer 1 2 48 > globalavg", { lr: 0.003, epochs: 20 }),
  fromRecipe("lenet", "LeNet-5", "The 1998 classic that read bank checks.", "digits", "conv 6 5x5 pad2 > tanh > avgpool > conv 16 5x5 pad0 > tanh > avgpool > flatten > dense 120 > tanh > dense 84 > tanh"),
  fromRecipe("photo-cnn", "Photo classifier", "A deeper net for color photos.", "cifar10", "conv 32 > batchnorm > relu > pool > conv 64 > batchnorm > relu > pool > conv 128 > batchnorm > relu > globalavg > dropout 0.3", { batchSize: 64, epochs: 15, lr: 0.001 }),
  fromRecipe("mobilenet", "MobileNet-style", "Depthwise convolutions: far fewer weights for color photos.", "cifar10", "conv 32 > batchnorm > relu > depthwise 64 > batchnorm > relu > depthwise 128 3 2 > batchnorm > relu > depthwise 128 > batchnorm > relu > depthwise 256 3 2 > batchnorm > relu > globalavg", { batchSize: 64, epochs: 15, lr: 0.002 }),
];

export const starterProject = () => TEMPLATES[0].build();
