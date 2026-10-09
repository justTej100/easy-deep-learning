"""Train every template for a few seconds and check that it still learns, and how fast.

    EXPORT_DIR=exports npx vitest run tests/exports.test.ts
    python scripts/check_learning.py exports          # compare with learning_budgets.json
    python scripts/check_learning.py exports 1/3      # first of 3 shards
    python scripts/check_learning.py exports --update # write new budgets after a real change
    python scripts/check_learning.py exports --only=vgg,lenet --update

Two things are measured in PyTorch on made-up data, so nothing is downloaded:

  score  how well it does on examples it has not seen (0 to 1), or for a game,
         how far it gets from random play (0) to never missing (1)
  cost   time per training step, divided by the time a plain reference network
         takes on the same machine right next to it

A network fails when its score drops well below the saved one or its cost rises
well above it. The slack is wide because small runs are noisy.
"""
import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import time

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import torch
from torch import nn

torch.set_num_threads(2)
SLACK_SCORE, SLACK_COST = 0.6, 3.0  # keep 60% of the score; at most three times the time
# These sit still for a while before they learn, so they get more steps.
SLOW_STARTERS = {
    "blip2": 3, "cfc": 2, "coca": 3, "inception": 2, "inceptionnext": 4, "lstm": 5, "mae": 3, "memn2n": 3,
    "nin": 2, "perceiver": 4, "pvt": 3, "siglip": 3, "squeezenet": 4, "vgg": 3,
}
SKIP = {"alexnet_full"}  # its original size is for show, and far too slow here

folder = pathlib.Path(sys.argv[1]).resolve()
budget_file = pathlib.Path(__file__).with_name("learning_budgets.json")
update = "--update" in sys.argv
shard, shards = next((map(int, a.split("/")) for a in sys.argv[2:] if "/" in a and a[0] != "-"), (1, 1))
assert 1 <= shard <= shards, "shards count from 1, for example 1/3 2/3 3/3"


# Which of the seven strokes of a calculator digit are on: top, two upper sides, middle, two lower sides, bottom.
STROKES = ["1110111", "0010010", "1011101", "1011011", "0111010", "1101011", "1101111", "1010010", "1111111", "1111011"]


def digits(count, shape, rng):
    """Calculator digits, each a little off center, with random color and grain."""
    channels, height, width = shape
    y = rng.integers(0, 10, count)
    x = np.empty((count, *shape), dtype="float32")
    for i, digit in enumerate(y):
        h, w, thick = int(height * 0.65), int(width * 0.4), max(2, height // 10)
        top, left = (height - h) // 2 + rng.integers(-2, 3), (width - w) // 2 + rng.integers(-2, 3)
        ink = np.zeros((height, width), dtype="float32")
        half = h // 2
        places = [(0, 0, thick, w), (0, 0, half, thick), (0, w - thick, half, thick), (half - thick // 2, 0, thick, w)]
        places += [(half, 0, h - half, thick), (half, w - thick, h - half, thick), (h - thick, 0, thick, w)]
        for on, (r, c, dh, dw) in zip(STROKES[digit], places):
            if on == "1":
                ink[top + r : top + r + dh, left + c : left + c + dw] = 1
        x[i] = ink * rng.uniform(0.6, 1, (channels, 1, 1)) + rng.normal(0, 0.05, shape)
    return torch.from_numpy(x), torch.from_numpy(y)


def sentences(count, rng):
    """Simple sentences where the end depends on the start, so reading back pays off."""
    who = ["the king", "a small bird", "my old friend", "the captain", "our teacher"]
    does = ["sings", "waits", "writes", "walks", "sleeps"]
    where = ["by the river", "in the tower", "under the stars", "at the harbor"]
    lines = []
    for _ in range(count):
        a, b, c = rng.choice(who), rng.choice(does), rng.choice(where)
        lines.append(f"{a} {b} {c}. yes, {a} {b}!")
    return "\n".join(lines)


def text_batches(steps, rng):
    text = np.array([0 if c == "\n" else ord(c) - 31 for c in sentences(3000, rng)])

    def pick(count):
        starts = rng.integers(0, len(text) - steps - 1, count)
        block = torch.from_numpy(np.stack([text[s : s + steps + 1] for s in starts])).long()
        return block[:, :-1], block[:, 1:]

    return pick


def train(model, pick, loss_fn, lr, steps):
    """Returns the time of a typical step."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    took = []
    for _ in range(steps):
        x, y = pick(32)
        start = time.perf_counter()
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        took.append(time.perf_counter() - start)
    return float(np.median(took[2:]))


class PlainText(nn.Module):
    """The fixed point that text networks are timed against."""

    def __init__(self):
        super().__init__()
        self.embed, self.out = nn.Embedding(96, 128), nn.Linear(128, 96)
        self.body = nn.Sequential(*[nn.TransformerEncoderLayer(128, 4, 512, batch_first=True) for _ in range(2)])

    def forward(self, x):
        return self.out(self.body(self.embed(x)))


def plain_picture(channels):
    conv = [layer for i, o in ((channels, 32), (32, 32), (32, 32)) for layer in (nn.Conv2d(i, o, 3, padding=1), nn.ReLU())]
    return nn.Sequential(*conv, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 10))


def next_letter(pred, y):
    return nn.functional.cross_entropy(pred.flatten(0, 1), y.flatten())


def play(scope):
    """Run the export's own training for a few epochs, timing every lesson."""
    took, lesson = [], scope["learn"]

    def timed(*args):
        start = time.perf_counter()
        loss = lesson(*args)
        took.append(time.perf_counter() - start)
        return loss

    scope.update(learn=timed, EPOCHS=6)
    with contextlib.redirect_stdout(io.StringIO()):
        model = scope["main"]()
    rng = np.random.default_rng(1)
    luck = scope["average_reward"](lambda screens: rng.integers(len(scope["MOVES"]), size=len(screens)))
    reward = scope["average_reward"](lambda screens: scope["best_moves"](model, screens))
    return max(0.0, (reward - luck) / (1 - luck)), float(np.median(took[2:]))


def measure(name):
    meta = json.loads((folder / f"{name}.json").read_text())
    scope = {"__name__": "export"}
    exec(compile((folder / f"{name}.pytorch.py").read_text(encoding="utf8"), name, "exec"), scope)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    if meta["data"] == "catch":
        score, cost = play(scope)
        reference = train(plain_picture(3), lambda n: digits(n, (3, 32, 32), rng), nn.CrossEntropyLoss(), 1e-3, steps=14)
        return round(score, 3), round(cost / reference, 2)
    model = scope["Network"]()
    shape, rate = meta["input"], scope["LEARNING_RATE"]
    longer = SLOW_STARTERS.get(name.removeprefix("template_"), 1)
    if meta["data"] == "text":
        pick = text_batches(shape[0], rng)
        cost = train(model, pick, next_letter, rate, steps=60 * longer)
        reference = train(PlainText(), pick, next_letter, 1e-3, steps=14)
        x, y = pick(128)
        judge = lambda out: (out.argmax(-1) == y).float().mean().item()  # noqa: E731
    elif meta["out"] == shape:  # rebuild: how much of the picture, or of the signal, is explained
        picture = len(shape) == 3
        examples = None if picture else scope["load_data"]()[0].tensors[0]
        pick = lambda n: (lambda x: (x, x))(digits(n, shape, rng)[0] if picture else examples[rng.integers(0, len(examples), n)])  # noqa: E731
        cost = train(model, pick, nn.MSELoss(), rate, steps=100 * longer)
        size = shape if picture else (3, 32, 32)
        reference = train(plain_picture(size[0]), lambda n: digits(n, size, rng), nn.CrossEntropyLoss(), 1e-3, steps=14)
        x, y = pick(128)
        judge = lambda out: max(0.0, 1 - ((out - y).square().mean() / y.var()).item())  # noqa: E731
    elif len(shape) == 3 and len(meta["out"]) == 1:
        pick = lambda n: digits(n, shape, rng)  # noqa: E731
        cost = train(model, pick, nn.CrossEntropyLoss(), rate, steps=100 * longer)
        reference = train(plain_picture(shape[0]), pick, nn.CrossEntropyLoss(), 1e-3, steps=14)
        x, y = pick(256)
        judge = lambda out: (out.argmax(-1) == y).float().mean().item()  # noqa: E731
    else:  # generated data: use the export's own loader and loss
        train_data, test_data = scope["load_data"]()
        a, b = train_data.tensors

        def pick(n):
            chosen = torch.from_numpy(rng.integers(0, len(a), n))
            return a[chosen], b[chosen]

        detect = "detection_loss" in scope
        loss = scope["detection_loss"] if detect else nn.CrossEntropyLoss()
        x, y = (t[:256] for t in test_data.tensors)
        before = loss(model.eval()(x), y).item()
        cost = train(model, pick, loss, rate, steps=100 if detect else 400 * longer)
        reference = train(plain_picture(3), lambda n: digits(n, (3, 32, 32), rng), nn.CrossEntropyLoss(), 1e-3, steps=14)
        judge = lambda out: max(0.0, 1 - loss(out, y).item() / before)  # noqa: E731
    model.eval()
    with torch.no_grad():
        return round(judge(model(x)), 3), round(cost / reference, 2)


only = next((a.removeprefix("--only=").split(",") for a in sys.argv if a.startswith("--only=")), None)
names = [p.stem for p in folder.glob("template_*.json")]
names = sorted(n for n in names if n.removeprefix("template_") not in SKIP and (not only or n.removeprefix("template_") in only))[shard - 1 :: shards]
assert names, "No exports found."
budgets = json.loads(budget_file.read_text()) if budget_file.exists() else {}
os.chdir(tempfile.mkdtemp())
failed = 0
print(f"{'network':24}{'score':>8}{'saved':>8}{'cost':>8}{'saved':>8}")
for name in names:
    key = name.removeprefix("template_")
    score, cost = measure(name)
    saved = budgets.get(key)
    problems = []
    if update:
        budgets[key] = {"score": score, "cost": cost}
    elif saved is None:
        problems.append("no budget saved, run with --update")
    else:
        if score < saved["score"] * SLACK_SCORE:
            problems.append("learns worse than it did")
        if cost > saved["cost"] * SLACK_COST + 0.5:  # the extra half absorbs jitter on tiny networks
            problems.append("slower than it was")
    failed += bool(problems)
    was = saved or {"score": "-", "cost": "-"}
    print(f"{key:24}{score:>8}{was['score']:>8}{cost:>8}{was['cost']:>8}  {'FAIL: ' + ', '.join(problems) if problems else 'ok'}", flush=True)
if update:  # other shards may have written theirs meanwhile
    saved = json.loads(budget_file.read_text()) if budget_file.exists() else {}
    budgets = {**saved, **{key: budgets[key] for key in (n.removeprefix("template_") for n in names)}}
    budget_file.write_text(json.dumps(dict(sorted(budgets.items())), indent=2) + "\n")
print(f"{len(names) - failed} passed, {failed} failed")
sys.exit(bool(failed))
