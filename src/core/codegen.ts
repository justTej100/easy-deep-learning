import { NEGATIVE, POSITIVE, REVIEW_STEPS, VOCAB, WAVE_STEPS, netContext, resolveData, type Dataset } from "./datasets";
import { analyze, sourcesOf, type Analysis } from "./graph";
import { LAYERS, fmt } from "./layers";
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
  const straight = used.every((id) => g.edges.filter((e) => e.source === id).length <= 1);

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
    const xs = sourcesOf(g, id).map((s) => vars.get(s)!);
    const info = a.info.get(id)!;
    const c = { name, xs, out, ins: info.ins, outShape: info.out!.shape, p: node.params, ctx };
    if (framework === "pytorch") {
      const code = def.torch(c);
      layers.push({ id, name, out, xs, first: code.init, second: code.forward, helpers: [], shape: info.out!.shape });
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
function numpyData(p: Project, d: Dataset): string | null {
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
  const arrays = numpyData(p, d);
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
  const arrays = numpyData(p, d);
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

function settings(p: Project, d: Dataset): CodeLine[] {
  return block(`
EPOCHS = ${p.training.epochs}
BATCH_SIZE = ${p.training.batchSize}
LEARNING_RATE = ${p.training.lr}
CLASSES = ${pyList(d.classNames)}`);
}

function torchSections(p: Project, a: Analysis, d: Dataset): CodeSection[] {
  const { layers, result } = emitLayers(p, a, "pytorch");
  const rebuild = p.nodes.find((n) => n.type === "Output")!.params.goal === "rebuild";
  const vision = d.kind === "image";
  const all = layers.flatMap((l) => [...l.first, ...l.second]).join("\n");
  const numpy = numpyData(p, d) !== null;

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
    ...(numpy ? ["import numpy as np"] : []),
    ...(d.id === "csv" ? ["import pandas as pd"] : []),
    "import torch",
    "from torch import nn",
    `from torch.utils.data import DataLoader${numpy ? ", TensorDataset" : ""}`,
    ...(vision ? ["from torchvision import datasets, transforms"] : []),
  ];

  return [
    {
      title: "Setup",
      note: "Libraries and the settings you chose.",
      lines: [...imports.map((text) => ({ text })), { text: "" }, ...settings(p, d)],
    },
    { title: "Data", note: d.blurb, lines: block(torchData(p, d)) },
    {
      title: "Network",
      note: "One attribute per layer, then the path data takes through them. Trailing comments show the shape after each step.",
      lines: [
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
      note: rebuild ? "The network is scored on how closely it copies its input." : "Each epoch goes through the training data once, then checks accuracy on unseen data.",
      lines: block(`
def evaluate(model, loader, device):
    """${rebuild ? "Average error on unseen data." : "Share of unseen examples the network gets right."}"""
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            ${rebuild ? "total += nn.functional.mse_loss(model(x), x).item() * len(x)" : "total += (model(x).argmax(dim=1) == y).sum().item()"}
            count += len(x)
    return total / count


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_data, test_data = load_data()
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=256)

    model = Network().to(device)
    optimizer = ${optimizer}
    loss_fn = ${rebuild ? "nn.MSELoss()" : "nn.CrossEntropyLoss()"}

    for epoch in range(EPOCHS):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), ${rebuild ? "x" : "y"})
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        score = evaluate(model, test_loader, device)
        print(f"epoch {epoch + 1}/{EPOCHS}  loss {loss.item():.4f}  ${rebuild ? "test error {score:.4f}" : "test accuracy {score:.1%}"}")

    torch.save(model.state_dict(), "model.pt")
    return model`),
    },
    { title: "Run", note: "Train it and save the result to model.pt.", lines: block(`if __name__ == "__main__":\n    main()`), notebook: block("model = main()") },
  ];
}

const KERAS_HELPERS: Record<string, string> = {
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
};

function kerasSections(p: Project, a: Analysis, d: Dataset): CodeSection[] {
  const { layers, result } = emitLayers(p, a, "keras");
  const rebuild = p.nodes.find((n) => n.type === "Output")!.params.goal === "rebuild";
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
    : `model.compile(
        optimizer=${optimizer},
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )`;
  const needsNumpy = helpers.includes("positions") || numpyData(p, d) !== null;

  return [
    {
      title: "Setup",
      note: "Libraries and the settings you chose. Needs Keras 3.",
      lines: [
        ...(needsNumpy ? [{ text: "import numpy as np" }] : []),
        ...(d.id === "csv" ? [{ text: "import pandas as pd" }] : []),
        { text: "import keras" },
        { text: "from keras import layers" },
        { text: "" },
        ...settings(p, d),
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
      note: rebuild ? "The network is scored on how closely it copies its input." : "Each epoch goes through the training data once, then checks accuracy on unseen data.",
      lines: block(
        folder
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
    model.save("model.keras")
    return model`,
      ),
    },
    { title: "Run", note: "Train it and save the result to model.keras.", lines: block(`if __name__ == "__main__":\n    main()`), notebook: block("model = main()") },
  ];
}

export function generate(p: Project, framework: Framework, a = analyze(p)): Generated {
  if (!a.ok) return { ok: false, error: a.problem?.message ?? "Connect your layers to the output first." };
  const d = resolveData(p.data);
  const sections = framework === "pytorch" ? torchSections(p, a, d) : kerasSections(p, a, d);
  const needs = framework === "pytorch" ? `torch${d.kind === "image" ? " torchvision" : ""}` : "keras tensorflow";
  const extra = d.id === "csv" ? " pandas" : "";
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
      markdown("intro", `# ${p.name}\n\nMade with easy deep learning. Choose **Runtime → Run all** to train it.${p.data.id === "csv" ? "\n\nUpload your spreadsheet to the Files panel as `data.csv` first." : ""}${p.data.id === "images" ? "\n\nUpload your images to `data/train` and `data/test` first, with one folder per class." : ""}`),
      ...sections.flatMap((s, i) => [
        markdown(`note-${i}`, `## ${s.title}\n\n${s.note}`),
        { cell_type: "code", id: `code-${i}`, metadata: {}, execution_count: null, outputs: [], source: source((s.notebook ?? s.lines).map((l) => l.text).join("\n")) },
      ]),
    ],
  };
}
