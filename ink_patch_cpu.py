"""Bridge from the CT environment to a local NumPy and PyTorch environment."""

import argparse
from pathlib import Path

import numpy as np

from earlier_predict import predict

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    try:
        batch = np.load(a.input, allow_pickle=False)
        answer = predict(batch, a.checkpoint)
        with a.output.open("xb") as f:
            np.save(f, answer, allow_pickle=False)
    except (ValueError, OSError, ImportError) as e:
        p.error(str(e))
