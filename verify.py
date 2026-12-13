"""Fetch the pinned UCI input, run the CPU experiment and check key results."""

import csv
import json
import subprocess
import sys
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "wine.data"
URL = "https://archive.ics.uci.edu/static/public/109/wine.zip"
DIGEST = "6be6b1203f3d51df0b553a70e57b8a723cd405683958204f96d23d7cd6aea659"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def get_data():
    if DATA.is_file():
        content = DATA.read_bytes()
    else:
        with urlopen(URL, timeout=45) as reply:
            with ZipFile(BytesIO(reply.read())) as archive:
                content = archive.read(DATA.name)
    check(
        sha256(content).hexdigest() == DIGEST,
        "Unexpected input checksum. Check the UCI file.",
    )
    if not DATA.exists():
        DATA.write_bytes(content)


def main():
    get_data()
    subprocess.run([sys.executable, str(ROOT / "wine.py")], check=True)
    result = json.loads((ROOT / "wine_results.json").read_text(encoding="utf-8"))
    with (ROOT / "wine_predictions.csv").open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    check(result["sha256"] == DIGEST, "Input file mismatch")
    check(
        len(rows) == 178 and len({r["id"] for r in rows}) == 178,
        "Expected 178 unique samples",
    )
    for model, n in [("raw", 121), ("scaled", 173), ("pc2", 172), ("pc5", 173)]:
        correct = sum(r["label"] == r[model] for r in rows)
        check(correct == result[model][0] == n, model)
    check(sum(r["raw"] != r["raw_div1000"] for r in rows) == 63, "Scale sensitivity")
    check(
        all(r["scaled"] == r["scaled_div1000"] == r["pc13"] for r in rows),
        "Scale or rotation invariance",
    )
    print("PASS: wine results verified.")


if __name__ == "__main__":
    main()
