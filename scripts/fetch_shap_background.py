"""Fetch the fixed PhysioNet Challenge 2019 v1.0.0 development windows for SHAP."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://physionet.org/files/challenge-2019/1.0.0/training"


def prepare():
    from io import BytesIO

    references = {}
    manifest = json.loads((ROOT / "deploy/shap_references.json").read_bytes())
    for filename, digest in manifest.items():
        with urlopen(f"{BASE}/{filename}", timeout=60) as response:
            data = response.read().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"SHAP background checksum mismatch for {filename}")
        group, file = filename.split("/")
        frame = pd.read_csv(BytesIO(data), sep="|").drop(columns="SepsisLabel").tail(24)
        references[f"{group[-1]}_{Path(file).stem}"] = (
            frame.astype(object).where(frame.notna(), None).to_dict("records")
        )
    (ROOT / "deploy/shap_background.json").write_text(
        json.dumps(references, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    prepare()
