# Check a label when the direct download fails

If GitHub shows a 503 or the browser displays source code, use this small alternative. It gets the **v2.35.0** checker from the [GitHub Git blob API](https://docs.github.com/en/rest/git/blobs#get-a-blob). No sign-in, Git checkout, package installation or scan download is needed. It checks the bytes before saving anything. Your labels stay local.

## Get only the checker

In a Bash or Zsh terminal with Python 3.9 or later, run the block below. It retrieves three files totaling **35,678 bytes**. For the optional interactive comparison, change `viewer = False` to `viewer = True` before running. This also saves the 2.60 MB offline `check.html`.

```sh
python3 -I - <<'PY'
import hashlib
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener

viewer = False
out = Path("render-check")
if out.exists() or out.is_symlink():
    raise SystemExit("Use a new working directory. Keep the existing render-check folder.")
files = [
    ("canvas_guard.py", 7670, "dcad3bf3237abc8d774c68c247f234b351ed80d4",
     "93a6a60e1872f98f714ce99cfff5000448877e63e0903b9093a2cf4734b65966"),
    ("canvas_pairs.json", 23933, "2ba9839bb341454327f7023d79333bf5eda40754",
     "2c9ee34a43099015d1360236a6c7ec09c7437c49b21346348205c2c68d7697ef"),
    ("canvas_fetch.py", 4075, "7920b4cfcf97d4c9b694fb13a3c5cdff0cb74ac2",
     "da22b61741eebdba6bceeab97c1c0d8e1aaa76f1d25360256ff1e07aeccd81e9"),
]
if viewer:
    files.append(("check.html", 2597234, "b34bd957c0beb643510c5cc6337e68cd7bfebb56",
                  "875f1bca5de8b81b3cf358e3e45844fbab971b5c8409277e228a7fb69b1e786a"))

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None

base = "https://api.github.com/repos/sailawaycomesail/papyrus-surface-transfer/git/blobs/"
opener = build_opener(NoRedirect())
verified = {}
for name, size, blob, digest in files:
    req = Request(base + blob, headers={"Accept": "application/vnd.github.raw+json"})
    with opener.open(req, timeout=40) as response:
        data = response.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit("Unexpected content. Stop and check the version.")
    verified[name] = data
out.mkdir()
for name, data in verified.items():
    with (out / name).open("xb") as f:
        f.write(data)
print("Verified and saved", len(files), "files in render-check")
PY
```

If the API returns 403 or 429, wait for the limit to reset. For a timeout or 503, try again later. If a write failed or you already have a `render-check` folder, start from another empty directory. Only continue after the verified file count appears. The block does not execute the downloaded files.

The object IDs and SHA-256 digests above pin [this release](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/c28ba393ea5b12fd4136b4a5bd41484738f1f6dc). The [index](canvas_pairs.json) records the SHA-256 of the uncompressed catalog and each original label and render descriptor. The checker requires exact bytes, including whitespace.

## Try a real label

The first command below works offline. The second fetches **10,384 bytes** of public metadata from Vesuvius Challenge storage. The last checks the historical render locally. The example stores are incomplete. Keep them separate from training data.

```sh
python3 render-check/canvas_guard.py --segment 20250919125754
python3 render-check/canvas_fetch.py --cache render-check/trial --segment 20250919125754
python3 render-check/canvas_guard.py --cache render-check/trial --segment 20250919125754
```

Expect **LOOKUP**, then **PASS**. For this PHerc0009B set, use the render ending in `20250820154339.zarr`. The `-t2.zarr` replacement has a different canvas. A pass confirms header identity only. It cannot check pixel alignment or the image chunks. If you opted into the viewer, open `render-check/check.html` locally and try **Identify a local label file**.

[Check your own cached stores](CANVAS_GUARD.md#check-your-copy) or [see the full comparison](CANVAS.md). If a check changed your choice or failed, [report the public segment ID and what happened](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md). Keep headers, file paths and scans private.

The checker and guide were prepared with OpenAI Codex. Code is [MIT licensed](LICENSE). Metadata and image derivatives from Vesuvius Challenge contributors are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [data credits](DATA.md).
