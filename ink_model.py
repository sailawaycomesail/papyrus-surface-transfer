"""Train or apply the native-only segment-held-out ink ranker. PyTorch is optional.

Inputs are verified before use. No model is downloaded or unpickled. Training sees
only the four other segments in the global training roster. Models return logits.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "ink_transfer"
TEMP = Path(os.environ.get("INK_TRANSFER_CACHE", HERE.parent / "work" / "ink-transfer"))
SEEDS = (43, 137)
STEPS = 900
METHODS = ("native", "identity", "axial", "affine", "smooth")
SEGMENTS = tuple(sorted(json.loads((OUT / "training.json").read_text())))
WEIGHTS = OUT / "weights"


def read(path):
    return json.loads(path.read_text())


def digest(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def locked():
    for f, h in read(OUT / "freeze.json")["files"].items():
        if sha(HERE / f) != h:
            raise ValueError("Frozen file changed " + f)


def load_part(part, s):
    if s not in SEGMENTS or part not in ("train", "test"):
        raise ValueError("Unknown split")
    pins = read(OUT / (part + "ing.json"))[s]
    if part == "train":
        pins = pins["arrays"]
    with np.load(TEMP / part / (s + ".npz"), allow_pickle=False) as z:
        record = dict(z)
    if {k: digest(v) for k, v in record.items()} != pins:
        raise ValueError("Wrong patch bytes")
    rows = [r for r in read(OUT / (part + ".json")) if r["segment"] == s]
    expected = [
        r["origin_rc"] if part == "test" else [128 * q for q in r["tile"]] for r in rows
    ]
    if record["origin_rc"].tolist() != expected or not np.array_equal(
        (record["truth"] >= 0).sum((1, 2)), [x["n_supervised"] for x in rows]
    ):
        raise ValueError("Wrong patches")
    return record


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(),
    )


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.b0 = block(17, 24)
        self.b1 = block(24, 40)
        self.b2 = block(40, 64)
        self.b3 = block(64, 96)
        self.up2 = block(96 + 64, 48)
        self.up1 = block(48 + 40, 32)
        self.up0 = nn.Sequential(
            nn.Conv2d(32 + 24, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, 1, 1),
        )

    def forward(self, x):
        def down(x):
            return F.avg_pool2d(x, 2)

        def up(x, y):
            return torch.cat(
                [
                    F.interpolate(
                        x, scale_factor=2, mode="bilinear", align_corners=False
                    ),
                    y,
                ],
                1,
            )

        a = self.b0(x)
        b = self.b1(down(a))
        c = self.b2(down(b))
        d = self.b3(down(c))
        return self.up0(up(self.up1(up(self.up2(up(d, c)), b)), a))[:, 0]


def aug(z, k):
    z = z.transpose(-1, -2) if k & 1 else z
    if k & 2:
        z = z.flip(-1)
    if k & 4:
        z = z.flip(-2)
    return z


def undo(z, k):
    if k & 2:
        z = z.flip(-1)
    if k & 4:
        z = z.flip(-2)
    return z.transpose(-1, -2) if k & 1 else z


def images(x, device):
    if x.dtype != np.uint8 or x.shape[1:] != (21, 128, 128):
        raise ValueError("Expected 21 native uint8 layers")
    return (torch.as_tensor(x, device=device, dtype=torch.float32) - 85) / 40


def fit(heldout, seed, device, pause):
    if heldout not in SEGMENTS or seed not in SEEDS:
        raise ValueError("Wrong experiment")
    parts = [load_part("train", s) for s in SEGMENTS if s != heldout]
    data = images(np.concatenate([p["native"] for p in parts]), device)
    labels = torch.as_tensor(
        np.concatenate([p["truth"] for p in parts]), device=device, dtype=torch.float32
    )
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Model().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.002, weight_decay=0.01, fused=device == "cuda"
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.002, STEPS, pct_start=0.13)
    model.train()
    started = time.monotonic()
    for j in range(STEPS):
        opt.zero_grad(set_to_none=True)
        which = torch.randint(len(data), (8,), device=device)
        k, z = int(rng.integers(8)), int(rng.integers(5))
        x = aug(data[which, z : z + 17], k)
        y = aug(labels[which], k)
        contrast = 0.9 + torch.rand((len(x), 1, 1, 1), device=device) * 0.2
        shift = (torch.rand((len(x), 1, 1, 1), device=device) - 0.5) * 0.25
        x = (x * contrast + shift).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            p = model(x)
            keep = y >= 0
            target = 0.8 * y.clamp(min=0) + 0.1
            loss = (
                F.binary_cross_entropy_with_logits(p, target, reduction="none") * keep
            ).sum() / keep.sum()
        loss.backward()
        opt.step()
        sched.step()
        if (j + 1) % 300 == 0:
            print(
                heldout,
                seed,
                j + 1,
                "training loss",
                round(loss.item(), 5),
                "elapsed",
                round(time.monotonic() - started, 2),
                flush=True,
            )
        if pause and (j + 1) % 4 == 0:
            if device == "cuda":
                torch.cuda.synchronize()
            time.sleep(pause)
    state = {k: v.cpu().numpy() for k, v in model.state_dict().items()}
    if not all(np.isfinite(a).all() for a in state.values()):
        raise ValueError("Nonfinite model")
    return state


def path_for(folder, s, seed):
    return folder / f"{s}-{seed}.npz"


def train(folder, device, pause):
    if folder.resolve() == WEIGHTS.resolve():
        raise ValueError("Keep the original weights intact")
    folder.mkdir(parents=True, exist_ok=True)
    for s in SEGMENTS:
        for seed in SEEDS:
            dest = path_for(folder, s, seed)
            if dest.exists():
                raise FileExistsError(dest)
            state = fit(s, seed, device, pause)
            with dest.open("xb") as out:
                np.savez_compressed(out, **state)


def restore(path):
    model = Model()
    expected = model.state_dict()
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(expected):
            raise ValueError("Incorrect tensor set")
        states = {k: torch.from_numpy(z[k]) for k in z.files}
    for k, v in states.items():
        if (
            v.dtype != expected[k].dtype
            or v.shape != expected[k].shape
            or not torch.isfinite(v).all()
        ):
            raise ValueError("Unexpected tensor " + k)
    model.load_state_dict(states)
    return model.eval()


@torch.inference_mode()
def predict(models, stack):
    """Mean CPU logit over both seeds and all eight in-plane symmetries."""
    if len(models) != len(SEEDS):
        raise ValueError("Missing ensemble member")
    x = images(stack, "cpu")[:, 2:19]
    result = []
    for batch in x.split(8):
        pred = [undo(m(aug(batch, k)), k) for m in models for k in range(8)]
        result.append(torch.stack(pred).mean(0).numpy())
    return np.concatenate(result)


def score(folder, weights):
    if folder.resolve() == (OUT / "scores").resolve():
        raise ValueError("Use a separate scratch directory")
    folder.mkdir(parents=True, exist_ok=True)
    for s in SEGMENTS:
        cases = load_part("test", s)
        if weights.resolve() == WEIGHTS.resolve():
            pins = read(OUT / "models.json")
            for seed in SEEDS:
                file = path_for(weights, s, seed)
                if sha(file) != pins[file.name]:
                    raise ValueError("Changed model")
        models = [restore(path_for(weights, s, seed)) for seed in SEEDS]
        result = {k: cases[k] for k in ("origin_rc", "truth")}
        for key in METHODS:
            result[key] = predict(models, cases[key])
            result["display_" + key] = np.rint(cases[key][:, 9:12].mean(axis=1)).astype(
                "u1"
            )
        with (folder / (s + ".npz")).open("xb") as f:
            np.savez_compressed(f, **result)
        print(s, len(result["truth"]), "test patches", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("job", choices=("train", "score"))
    a.add_argument("directory", type=Path)
    a.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Training only. Scoring always uses the CPU.",
    )
    a.add_argument("--weights", type=Path, default=WEIGHTS)
    a.add_argument(
        "--pause",
        type=float,
        default=0,
        help="Optional rest in seconds per four training batches",
    )
    args = a.parse_args()
    locked()
    torch.set_num_threads(2)
    if args.job == "train":
        if args.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.24)
        train(args.directory, args.device, args.pause)
    else:
        score(args.directory, args.weights)
