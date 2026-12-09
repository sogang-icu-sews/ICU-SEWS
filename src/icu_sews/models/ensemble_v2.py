"""Nested base-model selection on folds 0–3; fold 4 only calibrates/sets alarms.

The fitted-weight OOF score is a training diagnostic, NOT ensemble CV performance.
Previously inspected test patients are a reused holdout, not a new external test.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import torch
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score

from icu_sews.evaluation import compare_gru as CG
from icu_sews.models import final_gru as FG
from icu_sews.models import train_gru as T
from icu_sews.models.ensemble_v2_engine import DEFAULTS, MODELS, SPACES, Engine, Windows

DEFAULT_CONFIG = {
    "protocol": "ensemble_v2_nested_base_selection_v1",
    "seed": 42,
    "trials": {"lgbm": 25, "lstm": 15, "gru": 15},
    "epochs": 10,
    "patience": 2,
    "lgbm_rounds": 2000,
    "lgbm_patience": 100,
    "weight_trials": 200,
    "threads": 2,
    "false_alarm_target": 0.10,
    "smoke": False,
}


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def save(path, value):
    T.atomic_json(path, clean_json(value))


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def row_hash(rows):
    return hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()


def protect_output(out):
    out = Path(out).resolve()
    if not out.name.startswith("ens_v2_") or any(p.name == "ens_v1" for p in [out, *out.parents]):
        raise ValueError("Use a separate ens_v2_* directory; ens_v1 is protected")
    if out.exists() and any(out.iterdir()) and not (out / "run_identity.json").exists():
        raise ValueError("Unrecognized nonempty output directory; choose a new run name")
    return out


def contexts_for(em, train_rows):
    """Each OOF holdout is absent even from hyperparameter/epoch selection."""
    fold = em.fold.to_numpy()
    if not (em.iloc[train_rows].split == "dev").all() or set(fold[train_rows]) != {0, 1, 2, 3}:
        raise ValueError("Weight-training patients must be dev folds 0,1,2,3 only")
    result = {}
    for heldout in [0, 1, 2, 3, None]:
        available = [f for f in range(4) if f != heldout]
        inner_val = max(available)
        fit = train_rows[np.isin(fold[train_rows], available)]
        tune_train = fit[fold[fit] != inner_val]
        tune_val = fit[fold[fit] == inner_val]
        predict = (
            train_rows[fold[train_rows] == heldout]
            if heldout is not None
            else np.array([], dtype=int)
        )
        groups = [tune_train, tune_val] + ([predict] if heldout is not None else [])
        for i, a in enumerate(groups):
            if len(np.unique(em.SepsisLabel.iloc[a])) != 2:
                raise ValueError("Every tuning/OOF partition needs both classes")
            for b in groups[i + 1 :]:
                if np.intersect1d(em.Patient_ID.iloc[a], em.Patient_ID.iloc[b]).size:
                    raise ValueError("Patient overlap in nested selection")
        result[f"oof_{heldout}" if heldout is not None else "final"] = {
            "fit": fit,
            "tune_train": tune_train,
            "tune_val": tune_val,
            "predict": predict,
        }
    return result


def load_inputs(root):
    d = T.load_data(root)
    registry = T.read_json(Path(root) / "artifacts/feature_registry.json")
    features = [f["name"] for f in registry["features"] if not f["optional"]]
    if len(features) != 125 or "ICULOS" in features:
        raise ValueError("Expected released 125-feature registry without ICULOS")
    path = Path(root) / "data/features.parquet"
    frame = pd.read_parquet(path, columns=["row_id", *features])
    if not np.array_equal(frame.row_id.to_numpy(), d["em"].row_id.to_numpy()):
        raise ValueError("features.parquet row_id order differs from eval_meta")
    x = frame[features].to_numpy(np.float32)
    if np.isinf(x).any():
        raise ValueError("Infinite feature values")
    d["hashes"]["ensemble_features.parquet"] = T.digest(path)
    return d, x, features


def identity_for(d, config):
    base = FG.identity_for(d)
    base["plan"] = config
    for name in ["ensemble_v2.py", "ensemble_v2_engine.py", "lstm.py"]:
        base["code"][name] = T.digest(Path(__file__).with_name(name))
    for name in ["lightgbm", "optuna"]:
        base["versions"][name] = version(name)
    return base


def study_for(records, seed):
    # A new deterministic sampler per trial makes completed-trial resumes equivalent.
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.NopPruner(),
    )
    for r in records:
        study.add_trial(
            optuna.trial.create_trial(
                state=optuna.trial.TrialState[r["state"]],
                value=r["value"],
                params=r["params"],
                user_attrs=r["attrs"],
                distributions={
                    k: optuna.distributions.json_to_distribution(v)
                    for k, v in r["distributions"].items()
                },
            )
        )
    return study


def run_trials(path, count, seed, objective, initial):
    records = T.read_json(path) if path.exists() else []
    if len(records) > count:
        raise ValueError("Stored trial count exceeds this run's fixed budget")
    for i in range(len(records), count):
        study = study_for(records, seed + i)
        if i == 0:
            study.enqueue_trial(initial)
        study.optimize(objective, n_trials=1)
        trial = study.trials[-1]
        records.append(
            {
                "state": trial.state.name,
                "value": trial.value,
                "params": trial.params,
                "attrs": trial.user_attrs,
                "distributions": {
                    k: optuna.distributions.distribution_to_json(v)
                    for k, v in trial.distributions.items()
                },
            }
        )
        save(path, records)
        print(f"{path.parent.name}/{path.stem}: {i + 1}/{count} trials", flush=True)
    return study_for(records, seed).best_trial


def tune(engine, kind, rows, folder, config):
    def objective(trial):
        hp = {}
        for key, spec in SPACES[kind].items():
            if spec[0] == "cat":
                hp[key] = trial.suggest_categorical(key, spec[1])
            else:
                fn = trial.suggest_int if spec[0] == "int" else trial.suggest_float
                hp[key] = fn(key, spec[1], spec[2], log=spec[3])
        length = config["lgbm_rounds"] if kind == "lgbm" else config["epochs"]
        model, selected, history = engine.fit(
            kind, hp, rows["tune_train"], length, rows["tune_val"], trial
        )
        pred = engine.predict(kind, model, rows["tune_val"])
        trial.set_user_attr("length", int(selected))
        trial.set_user_attr("history", history)
        trial.set_user_attr("AUROC", float(roc_auc_score(engine.y[rows["tune_val"]], pred)))
        value = float(average_precision_score(engine.y[rows["tune_val"]], pred))
        del model
        return value

    best = run_trials(
        folder / f"{kind}_trials.json",
        config["trials"][kind],
        config["seed"],
        objective,
        DEFAULTS[kind],
    )
    return {"hp": best.params, "length": best.user_attrs["length"], "inner_AUPRC": best.value}


def model_path(folder, kind):
    return folder / (kind + (".txt" if kind == "lgbm" else ".pt"))


def save_model(engine, kind, model, selected, path):
    if kind == "lgbm":
        temp = path.with_suffix(".tmp")
        model.save_model(str(temp))
        temp.replace(path)
    else:
        T.atomic_checkpoint(path, {"state_dict": model.state_dict(), **selected})


def load_model(engine, kind, path):
    if kind == "lgbm":
        return lgb.Booster(model_file=str(path))
    saved = torch.load(path, map_location=engine.device, weights_only=False)
    model = engine.make_net(kind, saved["hp"])
    model.load_state_dict(saved["state_dict"])
    return model


def verify_artifacts(out, manifest):
    for name, digest in manifest.items():
        if not (out / name).is_file() or T.digest(out / name) != digest:
            raise ValueError(f"Saved artifact changed: {name}")


def fit_context(d, x, windows, rows, folder, config):
    folder.mkdir(exist_ok=True)
    # Stage membership is recorded before tuning; no calibration/test predictions here.
    membership = {
        key: {
            "rows": len(r),
            "sha256": row_hash(r),
            "patients": int(d["em"].Patient_ID.iloc[r].nunique()),
            "folds": sorted(d["em"].fold.iloc[r].unique().tolist()),
        }
        for key, r in rows.items()
    }
    plan_path = folder / "membership.json"
    if plan_path.exists() and T.read_json(plan_path) != membership:
        raise ValueError("Context membership changed")
    save(plan_path, membership)
    completed = folder / "complete.json"
    if completed.exists():
        verify_artifacts(folder, T.read_json(completed))
        return
    selection_path = folder / "selection.json"
    selected = T.read_json(selection_path) if selection_path.exists() else {}
    if len(selected) != len(MODELS):
        engine = Engine(d, x, windows, rows["tune_train"], config)
        save(folder / "tune_preprocessing.json", engine.params)
        for kind in MODELS:
            if kind not in selected:
                selected[kind] = tune(engine, kind, rows, folder, config)
                save(selection_path, selected)
        del engine
    engine = Engine(d, x, windows, rows["fit"], config)
    save(folder / "preprocessing.json", engine.params)
    for kind in MODELS:
        marker = folder / f"{kind}_complete.json"
        if marker.exists():
            verify_artifacts(folder, T.read_json(marker))
            continue
        choice = selected[kind]
        model, _, history = engine.fit(kind, choice["hp"], rows["fit"], choice["length"])
        path = model_path(folder, kind)
        save_model(engine, kind, model, choice, path)
        artifacts = {path.name: T.digest(path)}
        save(folder / f"{kind}_refit_history.json", history)
        if len(rows["predict"]):
            pred = d["em"].iloc[rows["predict"]][FG.KEYS].copy()
            pred["p"] = engine.predict(kind, model, rows["predict"])
            pred_path = folder / f"{kind}_oof.parquet"
            pred.to_parquet(pred_path, index=False)
            artifacts[pred_path.name] = T.digest(pred_path)
        save(marker, artifacts)
        del model
        print(f"Completed {folder.name}/{kind}", flush=True)
    del engine
    gc.collect()
    if windows.device.type == "cuda":
        torch.cuda.empty_cache()
    save(
        completed,
        {p.name: T.digest(p) for p in folder.iterdir() if p.is_file() and p.suffix != ".tmp"},
    )


def blend(probabilities, weights):
    logits = logit(np.clip(probabilities, 1e-7, 1 - 1e-7))
    return expit(logits @ np.array([weights[k] for k in MODELS]))


def weight_fit(predictions, y, out, config):
    logits = logit(np.clip(predictions, 1e-7, 1 - 1e-7))

    def objective(trial):
        raw = np.array([trial.suggest_float(k, 0.0, 1.0) for k in MODELS])
        if raw.sum() <= 1e-9:
            return 0.0
        return float(average_precision_score(y, expit(logits @ (raw / raw.sum()))))

    best = run_trials(
        out / "weight_trials.json",
        config["weight_trials"],
        config["seed"],
        objective,
        dict.fromkeys(MODELS, 1.0),
    )
    total = sum(best.params.values())
    return {k: best.params[k] / total for k in MODELS}


def windows_for(d, device):
    seq = d["cfg"]["model_prep"]["sequence"]
    mask = [seq["vars"].index(v) for v in seq["mask_delta_vars"]]
    return Windows(d["values"], d["starts"], device, mask)


def final_predictions(d, x, windows, rows, out, config):
    params = T.read_json(out / "final/preprocessing.json")
    engine = Engine(d, x, windows, np.array([], dtype=int), config, params=params)
    frame = d["em"].iloc[rows][FG.KEYS].copy()
    for kind in MODELS:
        model = load_model(engine, kind, model_path(out / "final", kind))
        frame[kind] = engine.predict(kind, model, rows)
        del model
    weights = T.read_json(out / "weights.json")
    frame["p_raw"] = blend(frame[MODELS].to_numpy(), weights)
    return frame


def select_smoke_rows(d, roles, seed):
    """Small patient-level dev-only execution; never evaluates the real test."""
    rng = np.random.default_rng(seed)
    em = d["em"]
    result = {}
    for role, rows in roles.items():
        if role == "test":
            result[role] = np.array([], dtype=np.int64)
            continue
        pt = (
            em.iloc[rows]
            .groupby("Patient_ID")
            .agg(fold=("fold", "first"), site=("set", "first"), sepsis=("SepsisLabel", "max"))
        )
        keep = []
        for _, group in pt.groupby(["fold", "site", "sepsis"]):
            keep.extend(rng.choice(group.index, min(8, len(group)), replace=False))
        result[role] = rows[em.Patient_ID.iloc[rows].isin(keep).to_numpy()]
    return result


def fit(d, x, features, out, device, config):
    out = protect_output(out)
    identity = identity_for(d, config)
    if (out / "frozen.json").exists():
        frozen = T.read_json(out / "frozen.json")
        if frozen["identity"] != identity:
            raise ValueError("Frozen identity differs; use a new run name")
        verify_artifacts(out, frozen["artifacts"])
        print("Already frozen; training skipped", flush=True)
        return
    if (out / "test_started.json").exists():
        raise ValueError("Test already opened; refitting is forbidden")
    out.mkdir(parents=True, exist_ok=True)
    id_path = out / "run_identity.json"
    if id_path.exists() and T.read_json(id_path) != identity:
        raise ValueError("Resume requires identical data, code, configuration and versions")
    save(id_path, identity)
    patients, roles = FG.roles_for(d["em"])
    if config["smoke"]:
        roles = select_smoke_rows(d, roles, config["seed"])
        patients["included_in_smoke"] = patients.Patient_ID.isin(
            d["em"].Patient_ID.iloc[np.concatenate(list(roles.values()))]
        )
    patients.to_csv(out / "patient_roles.csv", index=False)
    save(out / "features.json", features)
    windows = windows_for(d, device)
    plans = contexts_for(d["em"], roles["train"])
    # Verify accelerated windows against the released preprocessing reference before fitting.
    check_rows = roles["train"][:: max(1, len(roles["train"]) // 128)]
    params = FG.fit_preprocessing(d, plans["oof_0"]["tune_train"])
    ref = d["pp"].seq_windows(d["values"], d["starts"], check_rows, params["sequence"], d["cfg"])
    rt = torch.from_numpy(check_rows).to(device)
    sc = windows.scaler(params["sequence"])
    np.testing.assert_allclose(
        windows.left(rt, sc).cpu(),
        np.concatenate([ref["x"], ref["mask"], ref["delta"]], axis=2),
        atol=1e-6,
        rtol=1e-6,
    )
    packed, lengths = windows.packed(rt, sc)
    np.testing.assert_allclose(
        packed.cpu(), T.pack_inputs(ref, lengths.cpu().numpy()), atol=1e-6, rtol=1e-6
    )
    for name, rows in plans.items():
        print(f"Starting {name}: { {k: len(v) for k, v in rows.items()} }", flush=True)
        fit_context(d, x, windows, rows, out / name, config)
    train_rows = roles["train"]
    oof = d["em"].iloc[train_rows][FG.KEYS].copy()
    diagnostics = []
    for kind in MODELS:
        pieces = [pd.read_parquet(out / f"oof_{k}/{kind}_oof.parquet") for k in range(4)]
        merged = pd.concat(pieces).sort_values("row_id")
        if not np.array_equal(merged.row_id, oof.row_id):
            raise ValueError("OOF row coverage/order mismatch")
        oof[kind] = merged.p.to_numpy()
        for k, piece in enumerate(pieces):
            diagnostics.append(
                {
                    "model": kind,
                    "fold": k,
                    "AUROC": roc_auc_score(piece.SepsisLabel, piece.p),
                    "AUPRC": average_precision_score(piece.SepsisLabel, piece.p),
                }
            )
    pd.DataFrame(diagnostics).to_csv(out / "base_nested_oof_metrics.csv", index=False)
    weights = weight_fit(oof[MODELS].to_numpy(), oof.SepsisLabel, out, config)
    save(out / "weights.json", weights)
    oof["p_weight_fit"] = blend(oof[MODELS].to_numpy(), weights)
    oof.to_parquet(out / "weight_training_oof.parquet", index=False)
    save(
        out / "weight_fit_diagnostic.json",
        {
            "independent_validation": False,
            "note": "Weights fitted on these labels; not ensemble CV",
            "AUROC": roc_auc_score(oof.SepsisLabel, oof.p_weight_fit),
            "AUPRC": average_precision_score(oof.SepsisLabel, oof.p_weight_fit),
        },
    )
    cal = final_predictions(d, x, windows, roles["calibration"], out, config)
    fitted = CG.fit_calibrator(cal.p_raw.to_numpy(), cal.SepsisLabel.to_numpy(), "platt")
    coefficients = {"slope": float(fitted.coef_[0, 0]), "intercept": float(fitted.intercept_[0])}
    if coefficients["slope"] <= 0:
        raise ValueError("Platt slope is nonpositive; inspect development training before test")
    save(out / "platt.json", coefficients)
    cal["p_calibrated"] = FG.apply_platt(cal.p_raw, coefficients)
    cal.to_parquet(out / "calibration_predictions.parquet", index=False)
    threshold = final_predictions(d, x, windows, roles["threshold"], out, config)
    threshold["p_calibrated"] = FG.apply_platt(threshold.p_raw, coefficients)
    pt = threshold.groupby("Patient_ID").agg(
        sepsis=("SepsisLabel", "max"), p=("p_calibrated", "max")
    )
    cutoff = CG.rate_threshold(pt.loc[pt.sepsis == 0, "p"].to_numpy(), config["false_alarm_target"])
    threshold.to_parquet(out / "threshold_predictions.parquet", index=False)
    save(
        out / "threshold.json",
        {
            "threshold": cutoff,
            "comparison": ">=",
            "target_nonsepsis_patient_false_alarm_rate": config["false_alarm_target"],
            "development_metrics": CG.alarm_metrics(
                threshold, threshold.p_calibrated.to_numpy() >= cutoff
            ),
        },
    )
    save(
        out / "baseline.json",
        {"training_prevalence": float(d["em"].SepsisLabel.iloc[train_rows].mean())},
    )
    artifacts = {
        p.relative_to(out).as_posix(): T.digest(p)
        for p in out.rglob("*")
        if p.is_file() and p.suffix != ".tmp"
    }
    save(
        out / "frozen.json",
        {
            "identity": identity,
            "artifacts": artifacts,
            "test_evaluated": False,
            "test_is_previously_inspected_holdout": True,
            "smoke_not_for_deployment": config["smoke"],
        },
    )
    print("Frozen models, weights, Platt and threshold. Test NOT evaluated.", flush=True)


def evaluate(d, x, out, device, config, acknowledge_reused_test=False):
    out = protect_output(out)
    if not acknowledge_reused_test or config["smoke"]:
        raise ValueError("Explicit acknowledgement of reused test required; smoke test prohibited")
    frozen = T.read_json(out / "frozen.json")
    if frozen["identity"] != identity_for(d, config):
        raise ValueError("Frozen identity mismatch")
    verify_artifacts(out, frozen["artifacts"])
    if (out / "test_summary.json").exists():
        summary = T.read_json(out / "test_summary.json")
        verify_artifacts(out, summary["artifacts"])
        return summary
    save(out / "test_started.json", {"freeze_sha256": T.digest(out / "frozen.json")})
    _, roles = FG.roles_for(d["em"])
    frame = final_predictions(d, x, windows_for(d, device), roles["test"], out, config)
    frame["p_calibrated"] = FG.apply_platt(frame.p_raw, T.read_json(out / "platt.json"))
    cutoff = T.read_json(out / "threshold.json")["threshold"]
    frame["alarm"] = frame.p_calibrated >= cutoff
    path = out / "test_predictions.parquet"
    frame.to_parquet(path, index=False)
    prior = T.read_json(out / "baseline.json")["training_prevalence"]
    probability = {
        name: CG.probability_metrics(
            frame.SepsisLabel.to_numpy(), frame[name].to_numpy(), np.full(len(frame), prior)
        )
        for name in [*MODELS, "p_raw", "p_calibrated"]
    }
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], "--", color="gray")
    for name in ["p_raw", "p_calibrated"]:
        table = CG.reliability(frame.SepsisLabel.to_numpy(), frame[name].to_numpy())
        table.to_csv(out / f"test_reliability_{name}.csv", index=False)
        ax.plot(table.mean_prediction, table.observed_rate, "o-", label=name)
    ax.set(xlabel="Predicted probability", ylabel="Observed proportion", title="Reused holdout")
    ax.legend()
    fig.savefig(out / "test_calibration.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    summary = clean_json(
        {
            "complete": True,
            "test_evaluated": True,
            "test_is_previously_inspected_holdout": True,
            "patients": int(frame.Patient_ID.nunique()),
            "rows": len(frame),
            "probability": probability,
            "alarm": CG.alarm_metrics(frame, frame.alarm.to_numpy()),
            "artifacts": {
                p: T.digest(out / p) for p in ["test_predictions.parquet", "test_calibration.png"]
            },
        }
    )
    save(out / "test_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--stage", choices=["fit", "test"], default="fit")
    parser.add_argument("--acknowledge-reused-test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    protect_output(args.out)
    config = json.loads(json.dumps(DEFAULT_CONFIG))
    if args.config:
        custom = T.read_json(args.config)
        if set(custom) - set(config):
            raise ValueError("Unknown configuration keys")
        config.update(custom)
    if args.smoke:
        config.update(
            smoke=True,
            trials=dict.fromkeys(MODELS, 1),
            epochs=2,
            patience=1,
            lgbm_rounds=30,
            lgbm_patience=10,
            weight_trials=10,
        )
    if config["protocol"] != DEFAULT_CONFIG["protocol"]:
        raise ValueError("Unsupported protocol")
    for key in ["epochs", "patience", "lgbm_rounds", "lgbm_patience", "weight_trials", "threads"]:
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if set(config["trials"]) != set(MODELS) or any(v < 1 for v in config["trials"].values()):
        raise ValueError("Each model needs at least one trial")
    if not 0 < config["false_alarm_target"] < 1:
        raise ValueError("False alarm target must be between zero and one")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not config["smoke"]:
        raise RuntimeError("Select a GPU runtime in Colab, or --smoke for a development check")
    torch.set_num_threads(config["threads"])
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    d, x, features = load_inputs(args.root)
    if args.stage == "fit":
        fit(d, x, features, args.out, device, config)
    else:
        print(
            json.dumps(
                evaluate(d, x, args.out, device, config, args.acknowledge_reused_test), indent=2
            )
        )


if __name__ == "__main__":
    main()
