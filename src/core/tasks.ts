import type { Dataset } from "./datasets";
import type { Project } from "./types";

/**
 * Python for the two jobs that are more than "pick a label": finding objects
 * and writing text. NumPy parts are shared; the loss is written per framework.
 */

type Framework = "pytorch" | "keras";

const SHAKESPEARE = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt";

const TO_GRID = `
def to_grid(boxes):
    """Hand each box to the grid cell its center falls in: found, x, y, width, height, class."""
    rows, cols = GRID
    grid = np.zeros((len(boxes), rows, cols, 6), dtype="float32")
    image, slot = np.nonzero(boxes[..., 0] >= 0)
    kind, x, y, w, h = boxes[image, slot].T
    row = np.clip((y * rows).astype(int), 0, rows - 1)
    col = np.clip((x * cols).astype(int), 0, cols - 1)
    grid[image, row, col] = np.stack([np.ones_like(x), x, y, w, h, kind], axis=1)
    return grid`;

export function detectData(d: Dataset, framework: Framework): string {
  const [, h, w] = d.input.shape;
  const first = framework === "pytorch" ? ".transpose(0, 3, 1, 2)" : "";
  if (d.id === "shapes") {
    return `
def make_data(count, seed=0):
    """Pictures of 1 to 4 colored shapes, with a box around each one."""
    rng = np.random.default_rng(seed)
    row, col = np.mgrid[0:${h}, 0:${w}] + 0.5
    images = rng.uniform(0, 0.3, (count, ${h}, ${w}, 3)).astype("float32")
    boxes = np.full((count, 4, 5), -1, dtype="float32")  # class, x, y, width, height
    for i in range(count):
        placed = []
        for j in range(rng.integers(1, 5)):
            r = rng.uniform(5, 13)
            x, y = rng.uniform(r, ${w} - r, 2)
            if any(max(abs(x - a), abs(y - b)) < r + s for a, b, s in placed):
                continue  # keep shapes apart
            placed.append((x, y, r))
            kind = rng.integers(0, 3)
            dx, dy = np.abs(col - x), row - y
            inside = [np.hypot(dx, dy) <= r, np.maximum(dx, np.abs(dy)) <= r, (np.abs(dy) <= r) & (2 * dx <= dy + r)][kind]
            images[i][inside] = rng.uniform(0.45, 1, 3)
            boxes[i, j] = kind, x / ${w}, y / ${h}, 2 * r / ${w}, 2 * r / ${h}
    return images${first}, boxes

${TO_GRID}


def load_arrays():
    x, boxes = make_data(2300)
    return x[:2000], to_grid(boxes[:2000]), x[2000:], to_grid(boxes[2000:])`;
  }
  const gray = d.input.shape[0] === 1;
  return `
def read_split(*names):
    """Read pictures and their YOLO labels: one "class x y width height" line per object, from 0 to 1."""
    folders = [Path("data") / part for name in names for part in (f"images/{name}", f"{name}/images")]
    files = sorted(f for folder in folders for f in folder.glob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not files:
        raise FileNotFoundError(f"No pictures found. Put them in {folders[0]} and their labels in data/labels/{names[0]}")
    images, labels = [], []
    for file in files:
        images.append(np.asarray(Image.open(file).convert("${gray ? "L" : "RGB"}").resize((${w}, ${h})), dtype="float32") / 255)
        label = Path(*["labels" if part == "images" else part for part in file.parts]).with_suffix(".txt")
        lines = label.read_text().splitlines() if label.exists() else []
        labels.append([[float(v) for v in line.split()] for line in lines if len(line.split()) == 5])
    boxes = np.full((len(files), max(1, *map(len, labels)), 5), -1, dtype="float32")
    for i, rows in enumerate(labels):
        for j, row in enumerate(rows):
            if row[0] >= len(CLASSES):
                raise ValueError(f"{files[i]} uses class {int(row[0])}, but only {len(CLASSES)} classes are listed.")
            boxes[i, j] = row
    return np.stack(images)${gray ? "[..., None]" : ""}${first}, boxes

${TO_GRID}


def load_arrays():
    x_train, train_boxes = read_split("train")
    x_test, test_boxes = read_split("val", "valid")
    return x_train, to_grid(train_boxes), x_test, to_grid(test_boxes)`;
}

/** Turning raw output into boxes, scoring them and drawing them. */
const DETECT_SHARED = `
def overlap(a, b):
    """Shared area of two boxes divided by their total area."""
    w = min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2)
    h = min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2)
    shared = max(w, 0) * max(h, 0)
    return shared / (a[2] * a[3] + b[2] * b[3] - shared + 1e-9)


def find_objects(guess, threshold=0.5):
    """Keep confident boxes and drop near-copies of a better one."""
    boxes, scores, kinds = guess
    kept = []
    for i in np.argsort(-scores)[:100]:
        if scores[i] < threshold:
            break
        if all(kinds[i] != kinds[j] or overlap(boxes[i], boxes[j]) < 0.45 for j in kept):
            kept.append(i)
    return [(CLASSES[kinds[i]], scores[i], boxes[i]) for i in kept]


def score_boxes(model, x, grids):
    """Share of real objects found, and share of guesses that were right."""
    hits = guesses = objects = 0
    for guess, grid in zip(predict(model, x), grids):
        real = [(CLASSES[int(cell[5])], cell[1:5]) for cell in grid[grid[..., 0] > 0]]
        objects += len(real)
        for kind, _, box in find_objects(guess):
            guesses += 1
            match = next((i for i, (k, r) in enumerate(real) if k == kind and overlap(box, r) >= 0.5), None)
            if match is not None:
                real.pop(match)
                hits += 1
    return hits / max(objects, 1), hits / max(guesses, 1)


def show_results(model, x):
    """Draw what the network finds and save it to predictions.png."""
    figure, plots = plt.subplots(2, 4, figsize=(12, 6.5))
    for plot in plots.flat:
        plot.axis("off")
    for plot, image, guess in zip(plots.flat, x[:8], predict(model, x[:8])):
        IMAGE_LINE
        plot.imshow(image.squeeze(), cmap="gray", vmin=0, vmax=1)
        for kind, score, (cx, cy, w, h) in find_objects(guess):
            left, top = (cx - w / 2) * cols, (cy - h / 2) * rows
            plot.add_patch(plt.Rectangle((left, top), w * cols, h * rows, fill=False, color="yellow", linewidth=2))
            plot.text(left, top, f"{kind} {score:.0%}", fontsize=9, backgroundcolor="yellow", verticalalignment="bottom")
    figure.savefig("predictions.png")
    plt.show()`;

const DETECT_TORCH = `
def decode(pred):
    """Raw scores to boxes: center x, center y, width and height, from 0 to 1."""
    rows, cols = GRID
    row = torch.arange(rows, device=pred.device).view(1, rows, 1)
    col = torch.arange(cols, device=pred.device).view(1, 1, cols)
    x, y, w, h = pred[:, 1:5].sigmoid().unbind(1)
    return torch.stack([(col + x) / cols, (row + y) / rows, w, h], dim=-1)


def detection_loss(pred, grid):
    """YOLO's three questions: is something here, where exactly, and what is it?"""
    found, real, kind = grid[..., 0], grid[..., 1:5], grid[..., 5].long()
    boxes = decode(pred)
    low = torch.maximum(boxes[..., :2] - boxes[..., 2:] / 2, real[..., :2] - real[..., 2:] / 2)
    high = torch.minimum(boxes[..., :2] + boxes[..., 2:] / 2, real[..., :2] + real[..., 2:] / 2)
    shared = (high - low).clamp(min=0).prod(dim=-1)
    iou = shared / (boxes[..., 2:].prod(dim=-1) + real[..., 2:].prod(dim=-1) - shared + 1e-9)
    here = nn.functional.binary_cross_entropy_with_logits(pred[:, 0], found, reduction="sum")
    where = (found * (1 - iou)).sum()
    what = (found * nn.functional.cross_entropy(pred[:, 5:], kind, reduction="none")).sum()
    return (here + 5 * where + what) / found.sum().clamp(min=1)


def predict(model, x):
    """Boxes, scores and classes for every picture, as NumPy arrays."""
    model.eval()
    device = next(model.parameters()).device
    guesses = []
    with torch.no_grad():
        for part in torch.as_tensor(x).split(64):
            pred = model(part.to(device))
            boxes, scores, kinds = decode(pred), pred[:, 0].sigmoid(), pred[:, 5:].argmax(dim=1)
            guesses += [(b.reshape(-1, 4), s.reshape(-1), k.reshape(-1)) for b, s, k in zip(boxes.cpu().numpy(), scores.cpu().numpy(), kinds.cpu().numpy())]
    return guesses
`;

const DETECT_KERAS = `
def decode(pred):
    """Raw scores to boxes: center x, center y, width and height, from 0 to 1."""
    rows, cols = GRID
    row = ops.reshape(ops.arange(rows, dtype="float32"), (1, rows, 1))
    col = ops.reshape(ops.arange(cols, dtype="float32"), (1, 1, cols))
    p = ops.sigmoid(pred[..., 1:5])
    return ops.stack([(p[..., 0] + col) / cols, (p[..., 1] + row) / rows, p[..., 2], p[..., 3]], axis=-1)


def detection_loss(grid, pred):
    """YOLO's three questions: is something here, where exactly, and what is it?"""
    found, real, kind = grid[..., 0], grid[..., 1:5], ops.one_hot(ops.cast(grid[..., 5], "int32"), len(CLASSES))
    boxes = decode(pred)
    low = ops.maximum(boxes[..., :2] - boxes[..., 2:] / 2, real[..., :2] - real[..., 2:] / 2)
    high = ops.minimum(boxes[..., :2] + boxes[..., 2:] / 2, real[..., :2] + real[..., 2:] / 2)
    shared = ops.prod(ops.maximum(high - low, 0), axis=-1)
    iou = shared / (ops.prod(boxes[..., 2:], axis=-1) + ops.prod(real[..., 2:], axis=-1) - shared + 1e-9)
    here = ops.sum(ops.softplus(pred[..., 0]) - found * pred[..., 0])
    where = ops.sum(found * (1 - iou))
    what = -ops.sum(found * ops.sum(kind * ops.log_softmax(pred[..., 5:], axis=-1), axis=-1))
    return (here + 5 * where + what) / ops.maximum(ops.sum(found), 1)


def predict(model, x):
    """Boxes, scores and classes for every picture, as NumPy arrays."""
    pred = model.predict(x, verbose=0)
    boxes = ops.convert_to_numpy(decode(ops.convert_to_tensor(pred)))
    scores = ops.convert_to_numpy(ops.sigmoid(ops.convert_to_tensor(pred[..., 0])))
    return [(b.reshape(-1, 4), s.reshape(-1), k.reshape(-1)) for b, s, k in zip(boxes, scores, pred[..., 5:].argmax(axis=-1))]
`;

export function detectTools(framework: Framework): string {
  const image = framework === "pytorch" ? "image = np.asarray(image).transpose(1, 2, 0)\n        rows, cols = image.shape[:2]" : "rows, cols = image.shape[:2]";
  return `${framework === "pytorch" ? DETECT_TORCH : DETECT_KERAS}\n${DETECT_SHARED.replace("IMAGE_LINE", image)}`;
}

export function textData(p: Project, d: Dataset): string {
  const steps = d.input.shape[0];
  return `
TEXT_FILE = Path("data.txt")  # put your own writing here, or it learns from Shakespeare
CHARACTERS = "\\n" + "".join(map(chr, range(32, 127)))
STEPS = ${steps}  # how many letters it sees at once


def to_ids(text):
    return [CHARACTERS.index(c) for c in text if c in CHARACTERS]


def to_text(ids):
    return "".join(CHARACTERS[i] for i in ids)


def load_arrays():
    """Each example is ${steps} letters; the answer is the same text moved along by one."""
    if not TEXT_FILE.exists():
        urlretrieve("${SHAKESPEARE}", TEXT_FILE)
    ids = np.array(to_ids(TEXT_FILE.read_text(encoding="utf8", errors="ignore")), dtype="int64")
    count = (len(ids) - 1) // STEPS
    if count < 10:
        raise ValueError(f"data.txt is too short. It needs at least {10 * STEPS} letters.")
    x, y = ids[: count * STEPS].reshape(count, STEPS), ids[1 : count * STEPS + 1].reshape(count, STEPS)
    cut = int(count * 0.9)
    return x[:cut], y[:cut], x[cut:], y[cut:]`;
}

export function writeTool(framework: Framework): string {
  const scores =
    framework === "pytorch"
      ? `with torch.no_grad():
            scores = model(torch.tensor([padded], device=next(model.parameters()).device))[0, len(window) - 1]
        scores = scores.cpu().double().numpy() / temperature`
      : `scores = ops.convert_to_numpy(model(np.array([padded]), training=False))[0, len(window) - 1]
        scores = scores.astype("float64") / temperature`;
  return `
def write(model, start="The ", length=400, temperature=0.8):
    """Let the network continue a text, one letter at a time. Higher temperature takes more risks."""
    ${framework === "pytorch" ? "model.eval()\n    " : ""}rng = np.random.default_rng()
    ids = to_ids(start)
    for _ in range(length):
        window = ids[-STEPS:]
        padded = window + [0] * (STEPS - len(window))
        ${scores}
        chance = np.exp(scores - scores.max())
        ids.append(int(rng.choice(len(CHARACTERS), p=chance / chance.sum())))
    return to_text(ids)`;
}
