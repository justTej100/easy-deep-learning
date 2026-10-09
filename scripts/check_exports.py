"""Run every exported network for real.

    EXPORT_DIR=exports npx vitest run tests/exports.test.ts
    python scripts/check_exports.py exports pytorch        # or keras
    python scripts/check_exports.py exports pytorch 1/3    # first of 3 shards

For each export: build it, push a batch through, and compare the output shape
and weight count with what the app shows. Networks that write must not see later
letters. Notebooks are run cell by cell, and
those on generated data or small made-up files are trained for one epoch (games are
played for one).
Nothing is downloaded.
"""
import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import traceback

folder, framework = pathlib.Path(sys.argv[1]).resolve(), sys.argv[2]
shard, shards = map(int, sys.argv[3].split("/")) if len(sys.argv) > 3 else (1, 1)
assert 1 <= shard <= shards, "shards count from 1, for example 1/3 2/3 3/3"
os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(2)
GENERATED = {"spiral", "circles", "waves", "reviews", "csv", "shapes", "boxes", "text", "catch"}


def write_csv():
    import pandas as pd

    rng = np.random.default_rng(0)
    pd.DataFrame(
        {
            "age": rng.normal(size=60),
            'he said "hi"': rng.normal(size=60),
            "c": rng.normal(size=60),
            "kind": rng.choice(["a", "b"], 60),
        }
    ).to_csv("data.csv", index=False)


def write_text():
    pathlib.Path("data.txt").write_text("The quick brown fox jumps over the lazy dog.\n" * 60)


def write_boxes():
    """One bright square per picture, in both folder layouts the export accepts."""
    from PIL import Image

    rng = np.random.default_rng(0)
    for images, labels in (("data/images/train", "data/labels/train"), ("data/valid/images", "data/valid/labels")):
        for folder in (images, labels):
            pathlib.Path(folder).mkdir(parents=True)
        for i in range(12):
            picture = rng.integers(0, 60, (40, 60), dtype="uint8")
            picture[10:30, 15:45] = 220
            Image.fromarray(picture).save(f"{images}/{i}.png")
            if i:  # a picture without a label file has nothing in it
                pathlib.Path(f"{labels}/{i}.txt").write_text("0 0.5 0.5 0.5 0.5\n")


def batch(meta):
    if meta["tokens"]:
        return np.random.randint(0, meta["vocab"], (4, *meta["input"])).astype("int64")
    return np.random.rand(4, *meta["input"]).astype("float32")


def check_order(meta, model):
    """Changing the last letters must not change any guess made before them."""
    x = batch(meta)
    changed, half = x.copy(), x.shape[1] // 2
    changed[:, half:] = (changed[:, half:] + 1) % meta["vocab"]
    before, after = model(x)[:, :half], model(changed)[:, :half]
    assert np.abs(before - after).max() < 1e-3, "a step can see later letters"


def check_torch(scope, meta):
    model = scope["Network"]()
    y = model(torch.from_numpy(batch(meta)))
    assert list(y.shape) == [4, *meta["out"]], f"output {tuple(y.shape)}, app says {meta['out']}"
    count = sum(p.numel() for p in model.parameters())
    assert count == meta["params"], f"{count} weights, app says {meta['params']}"
    y.square().mean().backward()
    if meta["data"] == "text":
        model.eval()
        check_order(meta, lambda x: model(torch.from_numpy(x)).detach().numpy())


def check_keras(scope, meta):
    import keras

    model = scope["build_network"]()
    x = batch(meta)
    if x.ndim == 4:
        x = x.transpose(0, 2, 3, 1)
    y = model(x)
    out = meta["out"]
    want = [out[1], out[2], out[0]] if len(out) == 3 else out
    assert list(y.shape) == [4, *want], f"output {tuple(y.shape)}, app says {want}"
    count = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    # PyTorch keeps a second, redundant bias in every LSTM. The app shows PyTorch's count.
    count += sum(4 * layer.units for layer in model._flatten_layers() if isinstance(layer, keras.layers.LSTM))
    assert count == meta["params"], f"{count} weights, app says {meta['params']}"
    if meta["data"] == "text":
        check_order(meta, lambda x: keras.ops.convert_to_numpy(model(x)))


def check(path):
    meta = json.loads((folder / f"{path.name.split('.')[0]}.json").read_text())
    scope = {"__name__": "export"}
    exec(compile(path.read_text(encoding="utf8"), path.name, "exec"), scope)
    (check_torch if framework == "pytorch" else check_keras)(scope, meta)
    notebook = json.loads(path.with_suffix(".ipynb").read_text(encoding="utf8"))
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    space = {"__name__": "__main__"}
    for cell in cells[:-1]:
        exec(cell, space)
    if meta["data"] in GENERATED:
        space["EPOCHS"] = 1
        exec(cells[-1], space)


files = sorted(folder.glob(f"*.{framework}.py"))[shard - 1 :: shards]
assert files, "No exports found."
os.chdir(tempfile.mkdtemp())
write_csv()
write_text()
write_boxes()
failed = 0
for path in files:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            check(path)
        print(f"ok    {path.name}", flush=True)
    except Exception:
        failed += 1
        print(f"FAIL  {path.name}\n{traceback.format_exc(limit=-2)}", flush=True)
print(f"{len(files) - failed} passed, {failed} failed")
sys.exit(bool(failed))
