#!/usr/bin/env python3
"""Download chest X-ray PNGs from the public Montgomery County CXR directory."""

import argparse
from html.parser import HTMLParser
from pathlib import Path
import re
import shutil
import sys
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import urlopen


SOURCE = (
    "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/"
    "Montgomery-County-CXR-Set/MontgomerySet/CXR_png/"
)
PNG_SIGNATURE = bytes.fromhex("89504e470d0a1a0a")


class ImageIndex(HTMLParser):
    def __init__(self):
        super().__init__()
        self.names = set()

    def handle_starttag(self, tag, attributes):
        if tag != "a":
            return
        href = dict(attributes).get("href") or ""
        filename = urlsplit(href).path.rsplit("/", 1)[-1]
        if re.fullmatch(r"MCUCXR_\d{4}_[01]\.png", filename):
            self.names.add(filename)


def image_names():
    with urlopen(SOURCE + "index.html", timeout=60) as response:
        index = ImageIndex()
        index.feed(response.read().decode("utf-8"))
    if not index.names:
        raise RuntimeError("The NLM index contains no Montgomery chest X-ray links.")
    return sorted(index.names)


def download(path):
    if path.exists():
        with path.open("rb") as existing:
            if existing.read(len(PNG_SIGNATURE)) == PNG_SIGNATURE:
                print(f"Already present: {path.name}", flush=True)
                return

    temporary_path = None
    try:
        with urlopen(SOURCE + path.name, timeout=60) as response:
            expected_size = response.headers.get("Content-Length")
            with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as temporary:
                temporary_path = Path(temporary.name)
                if response.read(len(PNG_SIGNATURE)) != PNG_SIGNATURE:
                    raise RuntimeError(f"NLM did not return a PNG for {path.name}")
                temporary.write(PNG_SIGNATURE)
                shutil.copyfileobj(response, temporary)
                if expected_size is not None and temporary.tell() != int(expected_size):
                    raise RuntimeError(f"Incomplete download of {path.name}")
        temporary_path.replace(path)
        print(f"Downloaded: {path.name}", flush=True)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/montgomery"))
    parser.add_argument("--count", type=int, default=0, help="first N images (0 downloads all)")
    args = parser.parse_args()
    if args.count < 0:
        parser.error("--count must be at least 0")

    try:
        names = image_names()
        args.output.mkdir(parents=True, exist_ok=True)
        for name in names[: args.count or None]:
            download(args.output / name)
    except (OSError, RuntimeError) as error:
        print(f"Download failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
