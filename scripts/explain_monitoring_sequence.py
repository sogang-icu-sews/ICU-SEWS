"""Grouped permutation SHAP on frozen LSTM or ensemble model inputs."""

import numpy as np
import torch
from explain_monitoring_gru import permutation_result
from scipy.special import expit, logit


def explain_sequence(predictor, records, background, latest):
    bundle = predictor.bundle
    config = bundle["config"]
    sequence = config["model_prep"]["sequence"]
    names = [*sequence["vars"], "Age", "Gender", "ICU unit"]
    seq_groups = [names.index(v) for v in sequence["vars"] + sequence["mask_delta_vars"] * 2]
    static_groups = [
        names.index("ICU unit" if col.startswith("Unit_") else col)
        for col in bundle["static_columns"]
    ]
    ensemble = bundle["mode"] != "lstm"
    tab_groups = []
    if ensemble:
        registry = {f["name"]: f for f in predictor.features.feature_registry(config)}
        for col in bundle["feature_names"]:
            sources = registry[col]["source"]
            # Cross-variable engineered inputs are separate players in model-input space.
            group = sources[0] if len(sources) == 1 else col
            if col.startswith("Unit_"):
                group = "ICU unit"
            if group not in names:
                names.append(group)
            tab_groups.append(names.index(group))

    target = predictor.prepare(records)
    refs = [predictor.prepare(rows[-len(records) :]) for rows in background.values()]

    def mixer(index, groups):
        observed = target[index]
        reference = np.concatenate([ref[index] for ref in refs])

        def mix(mask):
            selected = mask[:, groups].reshape(len(mask), *([1] * (reference.ndim - 1)), -1)
            mixed = np.where(selected, observed, reference)
            return mixed.reshape(-1, *reference.shape[1:])

        return mix

    left = mixer(0, seq_groups)
    static = mixer(2, static_groups)
    if ensemble:
        packed = mixer(1, seq_groups)
        tabular = mixer(4, tab_groups)
    models = bundle["models"]
    calibration = bundle["platt"]

    @torch.inference_mode()
    def value(masks):
        masks = np.asarray(masks, dtype=bool)
        stat = torch.from_numpy(static(masks))
        logits = models["lstm"](torch.from_numpy(left(masks)), stat)
        raw = torch.sigmoid(logits).numpy().astype(float)
        if ensemble:
            lengths = torch.full((len(stat),), len(records), dtype=torch.long)
            gru = models["gru"](torch.from_numpy(packed(masks)), stat, lengths)
            parts = {
                "lgbm": models["lgbm"].predict(tabular(masks), num_threads=1),
                "lstm": raw,
                "gru": torch.sigmoid(gru).numpy().astype(float),
            }
            raw = expit(
                sum(bundle["weights"][k] * logit(p.clip(1e-7, 1 - 1e-7)) for k, p in parts.items())
            )
        probs = expit(
            calibration["slope"] * logit(raw.clip(1e-7, 1 - 1e-7)) + calibration["intercept"]
        )
        return probs.reshape(len(masks), len(refs)).mean(axis=1)

    return permutation_result(names, value, background, latest)
