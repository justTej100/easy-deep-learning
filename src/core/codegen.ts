import { NEGATIVE, POSITIVE, REVIEW_STEPS, VOCAB, WAVE_STEPS, netContext, resolveData, type Dataset } from "./datasets";
import { analyze, sourcesOf, type Analysis } from "./graph";
import { LAYERS, fmt } from "./layers";
import { LLM_KERAS, LLM_TORCH } from "./llmCode";
import { MIXING_KERAS, MIXING_TORCH } from "./mixingCode";
import { FRONTIER_KERAS, FRONTIER_TORCH } from "./frontierCode";
import { RECENT_KERAS, RECENT_TORCH } from "./recentCode";
import { CLASSICS_KERAS, CLASSICS_TORCH } from "./classicsCode";
import { MOBILES_KERAS, MOBILES_TORCH } from "./mobilesCode";
import { SEGMENT_KERAS, SEGMENT_TORCH } from "./segmentCode";
import { DETECT_KERAS, DETECT_TORCH } from "./detectCode";
import { GENERATE_KERAS, GENERATE_TORCH } from "./generateCode";
import { PYRAMIDS_KERAS, PYRAMIDS_TORCH } from "./pyramidsCode";
import { HYBRIDS_KERAS, HYBRIDS_TORCH } from "./hybridsCode";
import { DYNAMIC_KERAS, DYNAMIC_TORCH } from "./dynamicCode";
import { FREQUENCY_KERAS, FREQUENCY_TORCH } from "./frequencyCode";
import { SPEECH_KERAS, SPEECH_TORCH } from "./speechCode";
import { RECURRENT_KERAS, RECURRENT_TORCH } from "./recurrentCode";
import { ENCODERS_KERAS, ENCODERS_TORCH } from "./encodersCode";
import { CHATLMS_KERAS, CHATLMS_TORCH } from "./chatlmsCode";
import { NEWLMS_KERAS, NEWLMS_TORCH } from "./newlmsCode";
import { LONGTERM_KERAS, LONGTERM_TORCH } from "./longtermCode";
import { STATESPACE_KERAS, STATESPACE_TORCH } from "./statespaceCode";
import { TABULAR_KERAS, TABULAR_TORCH } from "./tabularCode";
import { FORECAST_KERAS, FORECAST_TORCH } from "./forecastCode";
import { VALUES_KERAS, VALUES_TORCH } from "./valuesCode";
import { POLICIES_KERAS, POLICIES_TORCH } from "./policiesCode";
import { ROBOTS_KERAS, ROBOTS_TORCH } from "./robotsCode";
import { TOGETHER_KERAS, TOGETHER_TORCH } from "./togetherCode";
import { SCIENCE_KERAS, SCIENCE_TORCH } from "./scienceCode";
import { SEERS_KERAS, SEERS_TORCH } from "./seersCode";
import { IMAGEGEN_KERAS, IMAGEGEN_TORCH } from "./imagegenCode";
import { REALTIME_KERAS, REALTIME_TORCH } from "./realtimeCode";
import { WORLDS_KERAS, WORLDS_TORCH } from "./worldsCode";
import { VLAS_KERAS, VLAS_TORCH } from "./vlasCode";
import { EFFICIENT_KERAS, EFFICIENT_TORCH } from "./efficientCode";
import { BYTELMS_KERAS, BYTELMS_TORCH } from "./bytelmsCode";
import { LOOPING_KERAS, LOOPING_TORCH } from "./loopingCode";
import { FOUNDATION_KERAS, FOUNDATION_TORCH } from "./foundationCode";
import { BACKBONES_KERAS, BACKBONES_TORCH } from "./backbonesCode";
import { PICTURES_KERAS, PICTURES_TORCH } from "./picturesCode";
import { ATTENTION_KERAS, ATTENTION_TORCH } from "./attentionCode";
import { MEMORY_KERAS, MEMORY_TORCH } from "./memoryCode";
import { VISION_KERAS, VISION_TORCH } from "./visionCode";
import { GAME_SETTINGS, gameCode, playTraining } from "./play";
import { detectData, detectTools, textData, writeTool } from "./tasks";
import type { Project } from "./types";

export type Framework = "pytorch" | "keras";

/** One line of Python; `node` links it back to the layer it came from. */
export type CodeLine = { text: string; node?: string };
export type CodeSection = { title: string; note: string; lines: CodeLine[]; notebook?: CodeLine[] };

export type Generated =
  | { ok: true; sections: CodeSection[]; lines: CodeLine[]; code: string }
  | { ok: false; error: string };

const py = (s: string) => JSON.stringify(s);
const pyList = (items: string[]) => `[${items.map(py).join(", ")}]`;
const block = (code: string): CodeLine[] => code.replace(/^\n|\n\s*$/g, "").split("\n").map((text) => ({ text }));
const indent = (lines: CodeLine[], by = 4): CodeLine[] => lines.map((l) => ({ ...l, text: l.text ? " ".repeat(by) + l.text : "" }));

type Emitted = { id: string; name: string; out: string; xs: string[]; first: string[]; second: string[]; helpers: string[]; shape: number[] };

/** Walk the network once and collect every layer's code. */
function emitLayers(p: Project, a: Analysis, framework: Framework): { layers: Emitted[]; result: string } {
  const ctx = netContext(resolveData(p.data));
  const byId = new Map(p.nodes.map((n) => [n.id, n]));
  const used = a.order.filter((id) => a.info.get(id)!.used);
  const g = { nodes: p.nodes, edges: p.edges.filter((e) => a.info.get(e.source)!.used && a.info.get(e.target)!.used) };
  const straight = used.every((id) => g.edges.filter((e) => e.source === id).length <= 1 && !LAYERS[byId.get(id)!.type].source);

  const totals = new Map<string, number>();
  for (const id of used) {
    const { stem } = LAYERS[byId.get(id)!.type];
    totals.set(stem, (totals.get(stem) ?? 0) + 1);
  }
  const seen = new Map<string, number>();
  const vars = new Map<string, string>();
  const layers: Emitted[] = [];
  let result = "x";
  for (const id of used) {
    const node = byId.get(id)!;
    const def = LAYERS[node.type];
    if (node.type === "Input") {
      vars.set(id, "x");
      continue;
    }
    const index = (seen.get(def.stem) ?? 0) + 1;
    seen.set(def.stem, index);
    const name = totals.get(def.stem)! > 1 ? `${def.stem}${index}` : def.stem;
    // A straight network reads best as x = ...; branches need their own names.
    const out = straight ? "x" : `${name}_out`;
    // A layer that starts its own stream still gets x, only so that Keras knows it belongs to the network.
    const xs = def.source ? ["x"] : sourcesOf(g, id).map((s) => vars.get(s)!);
    const info = a.info.get(id)!;
    const c = { name, xs, out, ins: info.ins, outShape: info.out!.shape, p: node.params, ctx };
    if (framework === "pytorch") {
      const code = def.torch(c);
      layers.push({ id, name, out, xs, first: code.init, second: code.forward, helpers: code.helpers ?? [], shape: info.out!.shape });
    } else {
      const code = def.keras(c);
      layers.push({ id, name, out, xs, first: [], second: code.lines, helpers: code.helpers ?? [], shape: info.out!.shape });
    }
    vars.set(id, out);
    result = out;
  }
  return { layers, result };
}

const sentence = (s: string) => s.split(/(?<=\.)\s/)[0];

/* ------------------------------------------------------------------ */
/* Data                                                                */

/** Practice datasets made with NumPy, shared by both frameworks. */
function numpyData(p: Project, d: Dataset, framework: Framework): string | null {
  const wrap = (body: string, train = 3000, test = 600) => `${body}

def load_arrays():
    x, y = make_data(${train + test})
    return x[:${train}], y[:${train}], x[${train}:], y[${train}:]`;
  switch (d.id) {
    case "spiral":
      return wrap(`
def make_data(count, seed=0):
    """Three spiral arms of 2D points."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, count)
    t = rng.random(count)
    angle = t * 4 + y * 2 * np.pi / 3 + rng.normal(0, 0.12, count)
    x = np.stack([t * np.cos(angle), t * np.sin(angle)], axis=1)
    return x.astype("float32"), y.astype("int64")`);
    case "circles":
      return wrap(`
def make_data(count, seed=0):
    """A cluster of 2D points inside a ring."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, count)
    radius = np.where(y == 0, 0.42 * np.sqrt(rng.random(count)), rng.uniform(0.65, 0.95, count))
    angle = rng.uniform(0, 2 * np.pi, count)
    x = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
    x += rng.normal(0, 0.04, x.shape)
    return x.astype("float32"), y.astype("int64")`);
    case "waves":
      return wrap(`
def make_data(count, seed=0):
    """Noisy sine, square, saw and noise signals of ${WAVE_STEPS} steps."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, count)
    steps = np.arange(${WAVE_STEPS}) / ${WAVE_STEPS}
    u = rng.uniform(1.5, 4, (count, 1)) * steps + rng.random((count, 1))
    phase = u % 1
    kinds = [np.sin(2 * np.pi * u), np.where(phase < 0.5, 1.0, -1.0), 2 * phase - 1, rng.normal(0, 0.6, u.shape)]
    x = np.choose(y[:, None], kinds) * rng.uniform(0.6, 1, (count, 1)) + rng.normal(0, 0.08, u.shape)
    return x[..., None].astype("float32"), y.astype("int64")`);
    case "reviews":
      return wrap(`
POSITIVE = ${pyList(POSITIVE)}
NEGATIVE = ${pyList(NEGATIVE)}
VOCAB = ${pyList(VOCAB)}


def score(words):
    """Count good words minus bad words; "not" flips the next one."""
    total, flip = 0, 1
    for word in words:
        if word == "not":
            flip = -1
            continue
        total += flip * ((word in POSITIVE) - (word in NEGATIVE))
        flip = 1
    return total


def make_data(count, seed=0):
    """Made-up reviews as word ids, padded with 0."""
    rng = np.random.default_rng(seed)
    filler = VOCAB[2 + len(POSITIVE) + len(NEGATIVE):]
    x, y = [], []
    while len(x) < count:
        words, length = [], rng.integers(5, ${REVIEW_STEPS + 1})
        while len(words) < length:
            roll = rng.random()
            opinion = str(rng.choice(POSITIVE if rng.random() < 0.5 else NEGATIVE))
            if roll < 0.12 and len(words) < length - 1:
                words += ["not", opinion]
            else:
                words.append(opinion if roll < 0.34 else str(rng.choice(filler)))
        if score(words) == 0:
            continue
        x.append([VOCAB.index(w) for w in words] + [0] * (${REVIEW_STEPS} - len(words)))
        y.append(int(score(words) > 0))
    return np.array(x, dtype="int64"), np.array(y, dtype="int64")`, 6000);
    case "shapes":
    case "boxes":
      return detectData(d, framework);
    case "text":
      return textData(p, d);
    case "catch":
      return gameCode(framework);
    case "csv":
      return `
CSV_FILE = "data.csv"  # put your spreadsheet next to this file
FEATURES = ${pyList(p.data.columns ?? [])}
LABEL = ${py(p.data.labelColumn ?? "label")}


def load_arrays():
    table = pd.read_csv(CSV_FILE, sep=None, engine="python", dtype={LABEL: str}).dropna(subset=FEATURES + [LABEL])
    table = table[table[LABEL].str.strip().isin(CLASSES)].sample(frac=1, random_state=0)
    x = table[FEATURES].to_numpy("float32")
    x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)
    y = table[LABEL].str.strip().map(CLASSES.index).to_numpy("int64", copy=True)
    cut = int(len(x) * 0.8)
    return x[:cut], y[:cut], x[cut:], y[cut:]`;
    default:
      return null;
  }
}

function torchData(p: Project, d: Dataset): string {
  const arrays = numpyData(p, d, "pytorch");
  if (arrays && d.task === "play") return arrays;
  if (arrays) {
    return `${arrays.replace(/^\n/, "")}


def load_data():
    x_train, y_train, x_test, y_test = map(torch.from_numpy, load_arrays())
    return TensorDataset(x_train, y_train), TensorDataset(x_test, y_test)`;
  }
  if (d.id === "images") {
    const [c, h, w] = d.input.shape;
    return `
def load_data():
    """Expects data/train/<class name>/*.jpg and data/test/<class name>/*.jpg"""
    prepare = transforms.Compose([
        ${c === 1 ? "transforms.Grayscale()" : `transforms.Lambda(lambda image: image.convert("RGB"))`},
        transforms.Resize((${h}, ${w})),
        transforms.ToTensor(),
    ])
    return datasets.ImageFolder("data/train", prepare), datasets.ImageFolder("data/test", prepare)`;
  }
  const cls = { digits: "MNIST", fashion: "FashionMNIST", cifar10: "CIFAR10" }[d.id as "digits" | "fashion" | "cifar10"];
  return `
def load_data():
    prepare = transforms.ToTensor()
    train = datasets.${cls}("data", train=True, download=True, transform=prepare)
    test = datasets.${cls}("data", train=False, download=True, transform=prepare)
    return train, test`;
}

function kerasData(p: Project, d: Dataset, rebuild: boolean): string {
  const arrays = numpyData(p, d, "keras");
  if (arrays && d.task === "play") return arrays;
  if (arrays) return `${arrays.replace(/^\n/, "")}\n\n\nload_data = load_arrays`;
  if (d.id === "images") {
    const [c, h, w] = d.input.shape;
    return `
def load_folder(path):
    """Expects one folder per class inside path"""
    images = keras.utils.image_dataset_from_directory(
        path, class_names=CLASSES, image_size=(${h}, ${w}), color_mode=${c === 1 ? '"grayscale"' : '"rgb"'}, batch_size=BATCH_SIZE
    )
    return images.map(lambda x, y: (x / 255.0, ${rebuild ? "x / 255.0" : "y"}))`;
  }
  const mod = { digits: "mnist", fashion: "fashion_mnist", cifar10: "cifar10" }[d.id as "digits" | "fashion" | "cifar10"];
  const gray = d.input.shape[0] === 1;
  return `
def load_data():
    (x_train, y_train), (x_test, y_test) = keras.datasets.${mod}.load_data()
    x_train = x_train${gray ? "[..., None]" : ""}.astype("float32") / 255
    x_test = x_test${gray ? "[..., None]" : ""}.astype("float32") / 255
    return x_train, y_train.reshape(-1), x_test, y_test.reshape(-1)`;
}

/* ------------------------------------------------------------------ */

type Job = Dataset["task"] | "rebuild";

function jobOf(p: Project, d: Dataset): Job {
  return p.nodes.find((n) => n.type === "Output")!.params.goal === "rebuild" ? "rebuild" : d.task;
}

function settings(p: Project, d: Dataset, grid: number[] | null): CodeLine[] {
  return block(`
EPOCHS = ${p.training.epochs}
BATCH_SIZE = ${p.training.batchSize}
LEARNING_RATE = ${p.training.lr}${d.classNames.length ? `\n${d.task === "play" ? "MOVES" : "CLASSES"} = ${pyList(d.classNames)}` : ""}${grid ? `\nGRID = (${grid.join(", ")})  # the picture is split into this many rows and columns of cells` : ""}${d.task === "play" ? GAME_SETTINGS : ""}`);
}

const standardImports = (d: Dataset) => [
  ...(d.id === "boxes" || d.id === "text" ? ["from pathlib import Path"] : []),
  ...(d.id === "text" ? ["from urllib.request import urlretrieve"] : []),
  ...(d.task === "play" ? ["from collections import deque"] : []),
  ...(d.id === "boxes" || d.id === "text" || d.task === "play" ? [""] : []),
];

/** Rows and columns of the detection grid. A rebuilding network still needs one to load the boxes. */
function gridOf(p: Project, a: Analysis, job: Job): number[] {
  return job === "detect" ? a.info.get(p.nodes.find((n) => n.type === "Output")!.id)!.out!.shape.slice(1) : [8, 8];
}

const JOB_NOTES: Record<Job, string> = {
  classify: "Each epoch goes through the training data once, then checks accuracy on unseen data.",
  rebuild: "The network is scored on how closely it copies its input.",
  detect: "Every cell of the grid says whether an object is centered there, where its edges are, and what it is. The result is drawn at the end.",
  write: "The network guesses the next letter at every step. When it is done, it writes something.",
  play: "Deep Q-learning. The network plays many games at once, remembers what happened, and learns from random memories. It starts with random moves and trusts itself more and more. At the end it plays one game for you.",
};

const FINISH: Record<Job, string> = {
  classify: "",
  rebuild: "",
  detect: "\n    show_results(model, x_test)",
  write: "\n    print(write(model))",
  play: "",
};

const torchEvaluate = (rebuild: boolean) => `def evaluate(model, loader, device):
    """${rebuild ? "Average error on unseen data." : "Share of unseen examples the network gets right."}"""
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            ${rebuild ? "total += nn.functional.mse_loss(model(x), x).item() * len(x)" : "total += (model(x).argmax(dim=1) == y).sum().item()"}
            count += len(x)
    return total / count


`;

const TORCH_HELPERS: Record<string, string> = {
  ...VISION_TORCH,
  ...MIXING_TORCH,
  ...RECENT_TORCH,
  ...FRONTIER_TORCH,
  ...BACKBONES_TORCH,
  ...PICTURES_TORCH,
  ...ATTENTION_TORCH,
  ...MEMORY_TORCH,
  ...CLASSICS_TORCH,
  ...MOBILES_TORCH,
  ...SEGMENT_TORCH,
  ...DETECT_TORCH,
  ...GENERATE_TORCH,
  ...PYRAMIDS_TORCH,
  ...HYBRIDS_TORCH,
  ...DYNAMIC_TORCH,
  ...FREQUENCY_TORCH,
  ...SPEECH_TORCH,
  ...RECURRENT_TORCH,
  ...ENCODERS_TORCH,
  ...CHATLMS_TORCH,
  ...NEWLMS_TORCH,
  ...LONGTERM_TORCH,
  ...STATESPACE_TORCH,
  ...TABULAR_TORCH,
  ...FORECAST_TORCH,
  ...VALUES_TORCH,
  ...POLICIES_TORCH,
  ...ROBOTS_TORCH,
  ...TOGETHER_TORCH,
  ...SCIENCE_TORCH,
  ...SEERS_TORCH,
  ...IMAGEGEN_TORCH,
  ...REALTIME_TORCH,
  ...WORLDS_TORCH,
  ...VLAS_TORCH,
  ...EFFICIENT_TORCH,
  ...BYTELMS_TORCH,
  ...LOOPING_TORCH,
  ...FOUNDATION_TORCH,
  ...LLM_TORCH,
  conv_block: `
def conv_block(inputs, outputs, kernel=1, stride=1):
    """Convolution, batch norm and SiLU."""
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(outputs),
        nn.SiLU(),
    )`,
  csp: `
class CSPBlock(nn.Module):
    """Half the channels go through skip-connected convolutions; every stage is kept."""

    def __init__(self, inputs, outputs, depth):
        super().__init__()
        half = max(1, outputs // 2)
        self.split = conv_block(inputs, 2 * half)
        self.steps = nn.ModuleList(nn.Sequential(conv_block(half, half, 3), conv_block(half, half, 3)) for _ in range(depth))
        self.join = conv_block((2 + depth) * half, outputs)

    def forward(self, x):
        parts = list(self.split(x).chunk(2, dim=1))
        for step in self.steps:
            parts.append(parts[-1] + step(parts[-1]))
        return self.join(torch.cat(parts, dim=1))`,
  pyramid: `
class PyramidPool(nn.Module):
    """Three max pools in a row see ever larger areas; all of them are kept."""

    def __init__(self, channels):
        super().__init__()
        half = max(1, channels // 2)
        self.squeeze = conv_block(channels, half)
        self.pool = nn.MaxPool2d(5, stride=1, padding=2)
        self.join = conv_block(4 * half, channels)

    def forward(self, x):
        parts = [self.squeeze(x)]
        for _ in range(3):
            parts.append(self.pool(parts[-1]))
        return self.join(torch.cat(parts, dim=1))`,
};

function torchSections(p: Project, a: Analysis, d: Dataset): CodeSection[] {
  const { layers, result } = emitLayers(p, a, "pytorch");
  const job = jobOf(p, d);
  const rebuild = job === "rebuild";
  const numpy = numpyData(p, d, "pytorch") !== null;
  const vision = d.kind === "image" && !numpy;
  const helpers = [...new Set(layers.flatMap((l) => l.helpers))];
  const grid = d.task === "detect" ? gridOf(p, a, job) : null;
  const all = layers.flatMap((l) => [...l.first, ...l.second]).join("\n");

  const init = layers.flatMap((l): CodeLine[] => {
    if (!l.first.length) return [];
    const def = LAYERS[p.nodes.find((n) => n.id === l.id)!.type];
    return [{ text: `# ${def.label}: ${sentence(def.what)}`, node: l.id }, ...l.first.map((text) => ({ text, node: l.id }))];
  });
  const forward = layers.flatMap((l): CodeLine[] =>
    l.second.map((text, i) => ({
      text: i === l.second.length - 1 && !text.includes("#") ? `${text}  # ${fmt(l.shape)}` : text,
      node: l.id,
    })),
  );
  const optimizer = {
    adam: "torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)",
    sgd: "torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9)",
    rmsprop: "torch.optim.RMSprop(model.parameters(), lr=LEARNING_RATE)",
  }[p.training.optimizer];

  const imports = [
    ...(all.includes("math.") ? ["import math", ""] : []),
    ...standardImports(d),
    ...(job === "detect" ? ["import matplotlib.pyplot as plt"] : []),
    ...(numpy ? ["import numpy as np"] : []),
    ...(d.id === "csv" ? ["import pandas as pd"] : []),
    "import torch",
    ...(d.id === "boxes" ? ["from PIL import Image"] : []),
    "from torch import nn",
    ...(job === "play" ? [] : [`from torch.utils.data import DataLoader${numpy ? ", TensorDataset" : ""}`]),
    ...(vision ? ["from torchvision import datasets, transforms"] : []),
  ];

  return [
    {
      title: "Setup",
      note: "Libraries and the settings you chose.",
      lines: [...imports.map((text) => ({ text })), { text: "" }, ...settings(p, d, grid)],
    },
    { title: "Data", note: d.blurb, lines: block(torchData(p, d)) },
    {
      title: "Network",
      note: "One attribute per layer, then the path data takes through them. Trailing comments show the shape after each step.",
      lines: [
        ...helpers.flatMap((h) => [...block(TORCH_HELPERS[h]), { text: "" }, { text: "" }]),
        { text: "class Network(nn.Module):" },
        { text: "    def __init__(self):" },
        { text: "        super().__init__()" },
        ...indent(init, 8),
        { text: "" },
        { text: "    def forward(self, x):" },
        ...indent(forward, 8),
        { text: `        return ${result}` },
      ],
    },
    {
      title: "Training",
      note: JOB_NOTES[job],
      lines: block(job === "play" ? playTraining("pytorch", optimizer) : `${job === "detect" ? `${detectTools("pytorch").trim()}\n\n\n` : job === "write" ? `${writeTool("pytorch").trim()}\n\n\n` : torchEvaluate(rebuild)}${job === "write" ? `def next_letter_loss(pred, y):
    return nn.functional.cross_entropy(pred.flatten(0, 1), y.flatten())


def evaluate(model, loader, device):
    """Share of letters in unseen text it guesses right."""
    model.eval()
    with torch.no_grad():
        right = [(model(x.to(device)).argmax(dim=-1).cpu() == y).float().mean(dim=1) for x, y in loader]
    return torch.cat(right).mean().item()


` : ""}def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_data, test_data = load_data()
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    ${job === "detect" ? "x_test, grid_test = test_data.tensors" : "test_loader = DataLoader(test_data, batch_size=256)"}

    model = Network().to(device)
    optimizer = ${optimizer}
    loss_fn = ${{ classify: "nn.CrossEntropyLoss()", rebuild: "nn.MSELoss()", detect: "detection_loss", write: "next_letter_loss" }[job as Exclude<Job, "play">]}

    for epoch in range(EPOCHS):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), ${rebuild ? "x" : "y"})
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        ${
          job === "detect"
            ? `found, right = score_boxes(model, x_test, grid_test.numpy())
        print(f"epoch {epoch + 1}/{EPOCHS}  loss {loss.item():.4f}  objects found {found:.1%}  guesses right {right:.1%}")`
            : `score = evaluate(model, test_loader, device)
        print(f"epoch {epoch + 1}/{EPOCHS}  loss {loss.item():.4f}  ${{ classify: "test accuracy {score:.1%}", rebuild: "test error {score:.4f}", write: "letters right {score:.1%}" }[job as Exclude<Job, "play" | "detect">]}")`
        }

    torch.save(model.state_dict(), "model.pt")${FINISH[job]}
    return model`),
    },
    { title: "Run", note: "Train it and save the result to model.pt.", lines: block(`if __name__ == "__main__":\n    main()`), notebook: block("model = main()") },
  ];
}

const KERAS_HELPERS: Record<string, string> = {
  ...VISION_KERAS,
  ...MIXING_KERAS,
  ...RECENT_KERAS,
  ...FRONTIER_KERAS,
  ...BACKBONES_KERAS,
  ...PICTURES_KERAS,
  ...ATTENTION_KERAS,
  ...MEMORY_KERAS,
  ...CLASSICS_KERAS,
  ...MOBILES_KERAS,
  ...SEGMENT_KERAS,
  ...DETECT_KERAS,
  ...GENERATE_KERAS,
  ...PYRAMIDS_KERAS,
  ...HYBRIDS_KERAS,
  ...DYNAMIC_KERAS,
  ...FREQUENCY_KERAS,
  ...SPEECH_KERAS,
  ...RECURRENT_KERAS,
  ...ENCODERS_KERAS,
  ...CHATLMS_KERAS,
  ...NEWLMS_KERAS,
  ...LONGTERM_KERAS,
  ...STATESPACE_KERAS,
  ...TABULAR_KERAS,
  ...FORECAST_KERAS,
  ...VALUES_KERAS,
  ...POLICIES_KERAS,
  ...ROBOTS_KERAS,
  ...TOGETHER_KERAS,
  ...SCIENCE_KERAS,
  ...SEERS_KERAS,
  ...IMAGEGEN_KERAS,
  ...REALTIME_KERAS,
  ...WORLDS_KERAS,
  ...VLAS_KERAS,
  ...EFFICIENT_KERAS,
  ...BYTELMS_KERAS,
  ...LOOPING_KERAS,
  ...FOUNDATION_KERAS,
  ...LLM_KERAS,
  positions: `
def positions(length, width):
    """Sine and cosine waves that mark each step's place."""
    step = np.arange(length)[:, None]
    rate = np.exp(np.arange(0, width, 2) * (-np.log(10000.0) / width))
    waves = np.zeros((1, length, width), dtype="float32")
    waves[0, :, 0::2] = np.sin(step * rate)
    waves[0, :, 1::2] = np.cos(step * rate)[:, : width // 2]
    return waves`,
  transformer: `
def transformer_block(width, heads, inner, causal=False):
    """Attention, then a small dense network, each with a shortcut."""
    attention = layers.MultiHeadAttention(heads, key_dim=width // heads, dropout=0.1)
    dense1, dense2 = layers.Dense(inner, activation="relu"), layers.Dense(width)
    norm1, norm2 = layers.LayerNormalization(epsilon=1e-5), layers.LayerNormalization(epsilon=1e-5)
    drop1, drop2 = layers.Dropout(0.1), layers.Dropout(0.1)

    def apply(x):
        x = norm1(x + drop1(attention(x, x, use_causal_mask=causal)))
        return norm2(x + drop2(dense2(dense1(x))))

    return apply`,
  conv_block: `
def conv_block(outputs, kernel=1, stride=1):
    """Convolution, batch norm and SiLU."""

    def apply(x):
        x = layers.Conv2D(outputs, kernel, strides=stride, padding="same", use_bias=False)(x)
        return layers.Activation("silu")(layers.BatchNormalization()(x))

    return apply`,
  csp: `
def csp_block(outputs, depth):
    """Half the channels go through skip-connected convolutions; every stage is kept."""
    half = max(1, outputs // 2)

    def apply(x):
        x = conv_block(2 * half)(x)
        parts = [x[..., :half], x[..., half:]]
        for _ in range(depth):
            parts.append(layers.Add()([parts[-1], conv_block(half, 3)(conv_block(half, 3)(parts[-1]))]))
        return conv_block(outputs)(layers.Concatenate()(parts))

    return apply`,
  pyramid: `
def pyramid_pool(channels):
    """Three max pools in a row see ever larger areas; all of them are kept."""

    def apply(x):
        parts = [conv_block(max(1, channels // 2))(x)]
        for _ in range(3):
            parts.append(layers.MaxPooling2D(5, strides=1, padding="same")(parts[-1]))
        return conv_block(channels)(layers.Concatenate()(parts))

    return apply`,
};

function kerasSections(p: Project, a: Analysis, d: Dataset): CodeSection[] {
  const { layers, result } = emitLayers(p, a, "keras");
  const job = jobOf(p, d);
  const rebuild = job === "rebuild";
  const grid = d.task === "detect" ? gridOf(p, a, job) : null;
  const helpers = [...new Set(layers.flatMap((l) => l.helpers))];
  const folder = d.id === "images";
  const s = d.input.shape;
  const inputShape = s.length === 3 ? [s[1], s[2], s[0]] : s;
  const body = layers.flatMap((l): CodeLine[] => {
    const def = LAYERS[p.nodes.find((n) => n.id === l.id)!.type];
    return [{ text: `# ${def.label}: ${sentence(def.what)}`, node: l.id }, ...l.second.map((text) => ({ text, node: l.id }))];
  });
  const optimizer = {
    adam: "keras.optimizers.Adam(LEARNING_RATE)",
    sgd: "keras.optimizers.SGD(LEARNING_RATE, momentum=0.9)",
    rmsprop: "keras.optimizers.RMSprop(LEARNING_RATE)",
  }[p.training.optimizer];
  const compile = rebuild
    ? `model.compile(optimizer=${optimizer}, loss="mse")`
    : job === "detect"
      ? `model.compile(optimizer=${optimizer}, loss=detection_loss)`
    : `model.compile(
        optimizer=${optimizer},
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )`;
  const uses = (pattern: RegExp) => [...body.map((l) => l.text), ...helpers.map((h) => KERAS_HELPERS[h])].some((code) => pattern.test(code));
  const needsOps = uses(/\bops\./);
  const needsNumpy = uses(/\bnp\./) || numpyData(p, d, "keras") !== null;

  return [
    {
      title: "Setup",
      note: "Libraries and the settings you chose. Needs Keras 3.",
      lines: [
        ...standardImports(d).map((text) => ({ text })),
        ...(job === "detect" ? [{ text: "import matplotlib.pyplot as plt" }] : []),
        ...(needsNumpy ? [{ text: "import numpy as np" }] : []),
        ...(d.id === "csv" ? [{ text: "import pandas as pd" }] : []),
        { text: "import keras" },
        { text: `from keras import layers${job === "detect" || job === "play" || needsOps ? ", ops" : ""}` },
        ...(d.id === "boxes" ? [{ text: "from PIL import Image" }] : []),
        { text: "" },
        ...settings(p, d, grid),
      ],
    },
    { title: "Data", note: d.blurb, lines: block(kerasData(p, d, rebuild)) },
    {
      title: "Network",
      note: "Each line sends x through one more layer. Keras puts image channels last.",
      lines: [
        ...helpers.flatMap((h) => [...block(KERAS_HELPERS[h]), { text: "" }, { text: "" }]),
        { text: "def build_network():" },
        { text: `    inputs = x = keras.Input(shape=(${inputShape.join(", ")}${inputShape.length === 1 ? "," : ""})${d.input.tokens ? ', dtype="int32"' : ""})` },
        ...indent(body),
        { text: `    return keras.Model(inputs, ${result})` },
      ],
    },
    {
      title: "Training",
      note: JOB_NOTES[job],
      lines: block(
        job === "play" ? playTraining("keras", optimizer) : (job === "detect" ? `${detectTools("keras").trim()}\n\n` : job === "write" ? `${writeTool("keras").trim()}\n\n` : "") + (folder
          ? `
def main():
    model = build_network()
    model.summary()
    ${compile}
    model.fit(load_folder("data/train"), epochs=EPOCHS, validation_data=load_folder("data/test"))
    model.save("model.keras")
    return model`
          : `
def main():
    x_train, y_train, x_test, y_test = load_data()
    model = build_network()
    model.summary()
    ${compile}
    model.fit(x_train, ${rebuild ? "x_train" : "y_train"}, batch_size=BATCH_SIZE, epochs=EPOCHS, validation_data=(x_test, ${rebuild ? "x_test" : "y_test"}))
    model.save("model.keras")${job === "detect" ? `
    found, right = score_boxes(model, x_test, y_test)
    print(f"objects found {found:.1%}  guesses right {right:.1%}")` : ""}${FINISH[job]}
    return model`),
      ),
    },
    { title: "Run", note: "Train it and save the result to model.keras.", lines: block(`if __name__ == "__main__":\n    main()`), notebook: block("model = main()") },
  ];
}

export function generate(p: Project, framework: Framework, a = analyze(p)): Generated {
  if (!a.ok) return { ok: false, error: a.problem?.message ?? "Connect your layers to the output first." };
  const d = resolveData(p.data);
  const sections = framework === "pytorch" ? torchSections(p, a, d) : kerasSections(p, a, d);
  const needs = framework === "pytorch" ? `torch${d.kind === "image" && d.task !== "detect" && d.task !== "play" ? " torchvision" : ""}` : 'keras tensorflow "numpy<2.6"';
  const extra = d.id === "csv" ? " pandas" : d.task === "detect" ? " numpy matplotlib pillow" : d.task === "play" && framework === "pytorch" ? " numpy" : "";
  const intro = block(`"""
${p.name.replace(/["\\]/g, "'")}

Made with easy deep learning. ${a.totalParams.toLocaleString("en-US")} trainable weights.
Needs: pip install ${needs}${extra}
"""`);
  const lines = [...intro];
  sections.forEach((s, i) => lines.push(...(i ? [{ text: "" }, { text: "" }] : []), ...s.lines));
  return { ok: true, sections, lines, code: lines.map((l) => l.text).join("\n") + "\n" };
}

/** The same sections as notebook cells, so "Run all" always works. */
export function toNotebook(p: Project, sections: CodeSection[]): object {
  const source = (text: string) => text.split("\n").map((line, i, all) => (i < all.length - 1 ? `${line}\n` : line));
  const markdown = (id: string, text: string) => ({ cell_type: "markdown", id, metadata: {}, source: source(text) });
  return {
    nbformat: 4,
    nbformat_minor: 5,
    metadata: {
      kernelspec: { display_name: "Python 3", language: "python", name: "python3" },
      language_info: { name: "python" },
      accelerator: "GPU",
      colab: { provenance: [] },
    },
    cells: [
      markdown("intro", `# ${p.name}\n\nMade with easy deep learning. Choose **Runtime → Run all** to train it.${p.data.id === "csv" ? "\n\nUpload your spreadsheet to the Files panel as `data.csv` first." : ""}${p.data.id === "images" ? "\n\nUpload your images to `data/train` and `data/test` first, with one folder per class." : ""}${p.data.id === "boxes" ? "\n\nUpload your pictures to `data/images/train` and `data/images/val`, and their YOLO labels to `data/labels/train` and `data/labels/val` first." : ""}${p.data.id === "text" ? "\n\nTo learn from your own writing, upload it to the Files panel as `data.txt` first." : ""}`),
      ...sections.flatMap((s, i) => [
        markdown(`note-${i}`, `## ${s.title}\n\n${s.note}`),
        { cell_type: "code", id: `code-${i}`, metadata: {}, execution_count: null, outputs: [], source: source((s.notebook ?? s.lines).map((l) => l.text).join("\n")) },
      ]),
    ],
  };
}
