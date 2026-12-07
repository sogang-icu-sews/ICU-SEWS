"""Compute last-hour permutation SHAP for the local real roster.

Run with the integrated backend's src on PYTHONPATH, using the dashboard environment.
The GRU value function returns the Platt-calibrated probability.
"""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import shap
import torch
from scipy.special import expit, logit

from icu_sews.api.gru_loader import load_gru_bundle
from icu_sews.api.gru_predictor import GruPredictor

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "artifacts/monitoring"
SEED = 42
BACKGROUND_SIZE = 12
PERMUTATIONS = 32


def reference_windows():
    packaged = ROOT / "deploy/shap_background.json"
    if packaged.is_file():
        return json.loads(packaged.read_bytes())
    split = pd.read_csv(ROOT / "artifacts/patient_split.csv")
    background = {}
    for row in split[split.split == "dev"].sample(frac=1, random_state=SEED).itertuples():
        stem = f"p{row.Patient_ID:06d}"
        path = ROOT / f"data/raw/training_set{row.set}/{stem}.psv"
        if not path.is_file():
            continue
        frame = pd.read_csv(path, sep="|").drop(columns="SepsisLabel").tail(24)
        if len(frame) != 24 or not frame.ICULOS.diff().iloc[1:].eq(1).all():
            continue
        background[f"{row.set}_{stem}"] = (
            frame.astype(object).where(frame.notna(), None).to_dict("records")
        )
        if len(background) == BACKGROUND_SIZE:
            return background
    raise ValueError("Insufficient development-set reference windows")


def explain(predictor, records, background, latest):
    bundle = predictor.bundle
    seq_cfg = bundle["config"]["model_prep"]["sequence"]
    variables = seq_cfg["vars"]
    masked = seq_cfg["mask_delta_vars"]
    # All hours, measurement masks and time-since-last-measurement travel with their variable.
    seq_group = torch.tensor([variables.index(v) for v in [*variables, *masked, *masked]])
    names = [*variables, "Age", "Gender", "ICU unit"]
    static_group = torch.tensor(
        [
            names.index("ICU unit" if col.startswith("Unit_") else col)
            for col in bundle["static_columns"]
        ]
    )
    target, static, length = predictor.prepare(records)
    refs = [predictor.prepare(rows[-len(records) :]) for rows in background.values()]
    ref_seq = torch.cat([r[0] for r in refs])
    ref_static = torch.cat([r[1] for r in refs])
    cal = bundle["platt"]

    @torch.inference_mode()
    def value(masks):
        present = torch.as_tensor(masks, dtype=torch.bool)
        seq = torch.where(present[:, None, None, seq_group], target, ref_seq)
        stat = torch.where(present[:, None, static_group], static, ref_static)
        seq = seq.flatten(0, 1)
        stat = stat.flatten(0, 1)
        logits = bundle["model"](seq, stat, length.expand(len(seq)))
        raw = torch.sigmoid(logits).numpy().astype(float)
        probs = expit(
            cal["slope"] * logit(raw.clip(cal["clip"], 1 - cal["clip"])) + cal["intercept"]
        )
        return probs.reshape(len(masks), len(refs)).mean(axis=1)

    return permutation_result(names, value, background, latest)


def permutation_result(names, value, background, latest):
    count = len(names)
    explainer = shap.PermutationExplainer(value, np.zeros((1, count)), seed=SEED)
    result = explainer(np.ones((1, count)), max_evals=(2 * count + 1) * PERMUTATIONS, batch_size=16)
    base = float(result.base_values[0])
    phi = result.values[0]
    np.testing.assert_allclose(value(np.zeros((1, count))), base, atol=1e-7, rtol=0)
    for actual in (value(np.ones((1, count)))[0], base + phi.sum()):
        np.testing.assert_allclose(actual, latest["risk_score"], atol=1e-6, rtol=0)
    return {
        "base": base,
        "contributions": dict(zip(names, phi.tolist(), strict=True)),
        "risk_score": latest["risk_score"],
        "model_version": latest["model_version"],
        "hour": latest["ICULOS"],
        "background": list(background),
        "permutations": PERMUTATIONS,
        "seed": SEED,
    }


def main():
    torch.set_num_threads(1)
    raw = (FOLDER / "roster.json").read_bytes()
    roster = json.loads(raw)
    bundle = load_gru_bundle(ROOT / "artifacts/gru_v2_platt_final")
    predictor = GruPredictor(bundle)
    background = reference_windows()
    patients = {}
    for pid, patient in roster.items():
        latest = patient["history"][-1]
        if latest["model_version"] != bundle["model_version"] or latest["is_mock"]:
            raise ValueError(f"Model identity mismatch for {pid}")
        patients[pid] = explain(predictor, patient["observations"][-24:], background, latest)
        print(pid, "verified", flush=True)
    with NamedTemporaryFile("w", dir=FOLDER, delete=False, encoding="utf8") as out:
        json.dump(
            {"roster_sha256": hashlib.sha256(raw).hexdigest(), "patients": patients},
            out,
            allow_nan=False,
        )
    Path(out.name).replace(FOLDER / "gru_shap.json")


if __name__ == "__main__":
    main()
