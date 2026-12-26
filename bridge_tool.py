"""Build or verify the offline, fixed-depth Villa stack matcher from extracted kit A."""

import argparse
import json
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import tifffile

from bridge_depth import plan, select

HERE = Path(__file__).resolve().parent
PUBLISHED = HERE / "results" / "bridge" / "match.html"
SOURCE = "244f1cb0ae1583fbdc179c46b2749c8a3004f918e1baa5c253ddbd519c091332"
REFERENCE = "fff4c5ab0b870c286f07e521b6c94b4f0b227df4849a08585bb8a457216655a9"
ALIGNED = "9f387448a242377e0318c66068346330edbfc3a8fdf52da7c1278e4661ad83d2"


def check(a, count, pin):
    if (
        a.shape != (count, 128, 128)
        or a.dtype != np.uint8
        or sha256(a.tobytes()).hexdigest() != pin
    ):
        raise ValueError(f"Expected the pinned {count}-plane PHerc0841 field A example")


def stack(file, count):
    with tifffile.TiffFile(file) as t:
        if len(t.pages) != count or not all(
            p.shape == (128, 128) and p.dtype == np.uint8 and int(p.photometric) == 1
            for p in t.pages
        ):
            raise ValueError(
                f"Expected {count} unsigned grayscale pages in the example"
            )
        return np.stack([p.asarray() for p in t.pages])


def build(source, reference):
    check(source, 82, SOURCE)
    check(reference, 21, REFERENCE)
    recipe = plan()
    selected, decision = select(source, reference, recipe)
    if decision["direction"] != "reverse":
        raise ValueError("The example did not pass the reference matcher")
    check(selected, 21, ALIGNED)
    model = {
        "plan": recipe,
        "source_sha256": SOURCE,
        "reference_sha256": REFERENCE,
        "aligned_sha256": ALIGNED,
        "sample": "PHerc0841",
        "segment": "20260220213127",
        "origin_rc": [640, 3328],
    }
    page = (HERE / "bridge_tool.html.in").read_text("utf-8")
    for marker, text in [
        (
            "@@MODEL@@",
            json.dumps(model, sort_keys=True, allow_nan=False, separators=(",", ":")),
        ),
        (
            "@@EXAMPLE@@",
            b64encode(source.tobytes() + reference.tobytes()).decode("ascii"),
        ),
        ("@@APP@@", (HERE / "bridge_tool.js").read_text("utf-8")),
    ]:
        if page.count(marker) != 1:
            raise ValueError(f"Expected one {marker} in the template")
        page = page.replace(marker, text)
    return page.encode("utf-8")


def from_kit(path):
    if path.is_dir():
        return build(stack(path / "source.tif", 82), stack(path / "reference.tif", 21))
    with ZipFile(path) as kit:
        arrays = []
        for member, count in (("A/source.tif", 82), ("A/reference.tif", 21)):
            if (
                kit.namelist().count(member) != 1
                or kit.getinfo(member).file_size > 8 * 1024**2
            ):
                raise ValueError(f"Expected one small {member} in kit A")
            arrays.append(stack(BytesIO(kit.read(member)), count))
    return build(*arrays)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "field",
        type=Path,
        nargs="?",
        default=PUBLISHED.with_name("kit-A.zip"),
        help="Kit A archive or the extracted A folder. Defaults to the published local kit.",
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--verify",
        action="store_true",
        help="Compare with the published page byte for byte",
    )
    g.add_argument(
        "--output", type=Path, metavar="NEW_FILE", help="Save the page to a new file"
    )
    args = p.parse_args()
    try:
        page = from_kit(args.field)
        if args.verify:
            if PUBLISHED.read_bytes() != page:
                raise ValueError("Published page differs from the local rebuild")
        else:
            with args.output.open("xb") as f:
                f.write(page)
    except (ValueError, OSError, BadZipFile) as error:
        p.error(str(error))
    print("verified" if args.verify else "wrote", len(page), sha256(page).hexdigest())


if __name__ == "__main__":
    main()
