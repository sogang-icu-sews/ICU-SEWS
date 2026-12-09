"""Real tiny CPU fits plus membership, preservation and resume regression checks."""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from test_final_gru import prepared as prepared

from icu_sews.models import ensemble_v2 as E
from icu_sews.models import final_gru as FG
from icu_sews.models import train_gru as T
from icu_sews.models.ensemble_v2_engine import Engine


@pytest.fixture
def inputs(prepared):
    registry = T.read_json(prepared / "artifacts/feature_registry.json")
    names = [f["name"] for f in registry["features"] if not f["optional"]]
    em = pd.read_parquet(prepared / "data/eval_meta.parquet")
    rng = np.random.default_rng(10)
    # Synthetic signal, not a production feature pipeline or a claimed performance test.
    values = rng.normal(size=(len(em), len(names))) + em.SepsisLabel.to_numpy()[:, None] * 5
    features = pd.DataFrame(values, columns=names)
    features.insert(0, "row_id", em.row_id)
    features.to_parquet(prepared / "data/features.parquet", index=False)
    return prepared


def tiny_config():
    config = json.loads(json.dumps(E.DEFAULT_CONFIG))
    config.update(
        trials=dict.fromkeys(E.MODELS, 1),
        epochs=1,
        lgbm_rounds=4,
        lgbm_patience=2,
        weight_trials=4,
        threads=2,
    )
    return config


def test_nested_patient_exclusion_and_train_only_scaling(inputs):
    d, x, _ = E.load_inputs(inputs)
    _, roles = FG.roles_for(d["em"])
    plans = E.contexts_for(d["em"], roles["train"])
    forbidden = set(np.r_[roles["calibration"], roles["threshold"], roles["test"]])
    oof_rows = []
    for name, ctx in plans.items():
        assert not forbidden.intersection(np.concatenate(list(ctx.values())))
        assert set(ctx["fit"]) == set(ctx["tune_train"]) | set(ctx["tune_val"])
        if name != "final":
            assert not set(ctx["predict"]).intersection(ctx["fit"])
            oof_rows.extend(ctx["predict"])
        original = FG.fit_preprocessing(d, ctx["tune_train"])
        changed = dict(d, values=np.array(d["values"]), static=d["static"].copy())
        other = np.setdiff1d(np.arange(len(d["em"])), ctx["tune_train"])
        changed["values"][other] = 1e7
        changed["static"].loc[other, T.STATIC] = 1e7
        assert FG.fit_preprocessing(changed, ctx["tune_train"]) == original
    assert sorted(oof_rows) == roles["train"].tolist()
    assert set(d["em"].fold.iloc[plans["final"]["tune_val"]]) == {3}
    smoke = E.select_smoke_rows(d, roles, 42)
    assert not len(smoke["test"])
    assert all(set(v) <= set(roles[k]) for k, v in smoke.items())
    with pytest.raises(ValueError, match="folds 0,1,2,3"):
        E.contexts_for(d["em"], np.r_[roles["train"], roles["calibration"]])


def test_input_alignment_and_feature_identity(inputs):
    d, _, _ = E.load_inputs(inputs)
    path = inputs / "data/features.parquet"
    frame = pd.read_parquet(path)
    frame.iloc[0, 1] += 1
    frame.to_parquet(path, index=False)
    changed, _, _ = E.load_inputs(inputs)
    assert E.identity_for(d, tiny_config()) != E.identity_for(changed, tiny_config())
    frame.iloc[::-1].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="row_id order"):
        E.load_inputs(inputs)


def test_real_three_model_pipeline_resume_and_test_guard(inputs, tmp_path, monkeypatch):
    d, x, features = E.load_inputs(inputs)
    config = tiny_config()
    out = tmp_path / "ens_v2_test"
    device = torch.device("cpu")
    _, roles = FG.roles_for(d["em"])
    fit_calls, predictions = [], []
    actual_fit, actual_predict = Engine.fit, Engine.predict

    def record_fit(self, kind, hp, train, length, val_rows=None, trial=None):
        fit_calls.append((set(train), set(val_rows) if val_rows is not None else set()))
        return actual_fit(self, kind, hp, train, length, val_rows, trial)

    def record_predict(self, kind, model, rows):
        predictions.append(set(rows))
        return actual_predict(self, kind, model, rows)

    monkeypatch.setattr(Engine, "fit", record_fit)
    monkeypatch.setattr(Engine, "predict", record_predict)
    # Simulate a disconnect after an OOF model and its predictions are persisted.
    actual_save = E.save
    interrupted = False

    def interrupt(path, value):
        nonlocal interrupted
        actual_save(path, value)
        if path.name == "lgbm_complete.json" and not interrupted:
            interrupted = True
            raise RuntimeError("simulated disconnect")

    monkeypatch.setattr(E, "save", interrupt)
    with pytest.raises(RuntimeError, match="simulated disconnect"):
        E.fit(d, x, features, out, device, config)
    saved = T.digest(out / "oof_0/lgbm_oof.parquet")
    monkeypatch.setattr(E, "save", actual_save)
    E.fit(d, x, features, out, device, config)
    assert T.digest(out / "oof_0/lgbm_oof.parquet") == saved
    assert len(fit_calls) == 30  # 5 contexts × 3 models × (inner tune + refit), no repeat
    allowed = set(roles["train"])
    assert all(a <= allowed and b <= allowed and not a.intersection(b) for a, b in fit_calls)
    assert all(not p.intersection(roles["test"]) for p in predictions)
    assert not (out / "test_predictions.parquet").exists()
    oof = pd.read_parquet(out / "weight_training_oof.parquet")
    assert oof.row_id.to_list() == roles["train"].tolist()
    assert set(oof.fold) == {0, 1, 2, 3}
    assert not T.read_json(out / "weight_fit_diagnostic.json")["independent_validation"]
    calibration = pd.read_parquet(out / "calibration_predictions.parquet")
    threshold = pd.read_parquet(out / "threshold_predictions.parquet")
    assert set(calibration.Patient_ID).isdisjoint(threshold.Patient_ID)
    policy = T.read_json(out / "threshold.json")
    assert policy["development_metrics"]["nonsepsis_patient_false_alarm_rate"] <= 0.10
    count = len(predictions)
    E.fit(d, x, features, out, device, config)
    assert len(predictions) == count
    with pytest.raises(ValueError, match="Frozen identity"):
        E.fit(d, x, features, out, device, dict(config, seed=43))
    with pytest.raises(ValueError, match="acknowledgement"):
        E.evaluate(d, x, out, device, config)
    monkeypatch.setenv("MPLBACKEND", "module://missing_colab_backend.backend_inline")
    summary = E.evaluate(d, x, out, device, config, acknowledge_reused_test=True)
    assert summary["complete"] and summary["test_is_previously_inspected_holdout"]
    assert all(p == set(roles["test"]) for p in predictions[count:])
    test = pd.read_parquet(out / "test_predictions.parquet")
    assert test.row_id.to_list() == roles["test"].tolist()
    assert test.p_calibrated.between(0, 1).all()
    count = len(predictions)
    assert E.evaluate(d, x, out, device, config, True) == summary
    assert len(predictions) == count
    with pytest.raises(ValueError, match="smoke test prohibited"):
        E.evaluate(d, x, out, device, dict(config, smoke=True), True)
    (out / "weights.json").write_text("{}")
    with pytest.raises(ValueError, match="Saved artifact changed"):
        E.evaluate(d, x, out, device, config, True)


def test_v1_and_unknown_outputs_are_never_modified(tmp_path):
    old = tmp_path / "ens_v1"
    old.mkdir()
    checkpoint = old / "frozen.json"
    checkpoint.write_text('{"existing": true}')
    before = checkpoint.read_bytes()
    with pytest.raises(ValueError, match="ens_v1 is protected"):
        E.protect_output(old)
    with pytest.raises(ValueError, match="ens_v1 is protected"):
        E.protect_output(old / "ens_v2_child")
    assert checkpoint.read_bytes() == before
    assert list(old.iterdir()) == [checkpoint]
    unknown = tmp_path / "ens_v2_unknown"
    unknown.mkdir()
    (unknown / "existing.txt").write_text("keep")
    with pytest.raises(ValueError, match="Unrecognized nonempty"):
        E.protect_output(unknown)


def test_trial_resume_preserves_history_and_next_suggestion(tmp_path):
    def objective(trial):
        x = trial.suggest_float("x", 0.0, 1.0)
        return -((x - 0.3) ** 2)

    resumed, continuous = tmp_path / "resumed.json", tmp_path / "continuous.json"
    E.run_trials(resumed, 2, 42, objective, {"x": 0.5})
    E.run_trials(resumed, 4, 42, objective, {"x": 0.5})
    E.run_trials(continuous, 4, 42, objective, {"x": 0.5})
    assert T.read_json(resumed) == T.read_json(continuous)


def test_colab_cells_compile_and_test_defaults_off():
    notebook = T.read_json(T.REPO / "notebooks/ICU_SEWS_Ensemble_V2.ipynb")
    sources = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, "<ensemble-v2-colab>", "exec")
            sources.append(source)
    assert "OPEN_REUSED_TEST = False" in "\n".join(sources)


def test_colab_input_discovery_requires_complete_unambiguous_root(tmp_path):
    notebook = T.read_json(T.REPO / "notebooks/ICU_SEWS_Ensemble_V2.ipynb")
    source = next(
        "".join(c["source"])
        for c in notebook["cells"]
        if "def resolve_source(" in "".join(c["source"])
    )
    definition = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == "resolve_source"
    )
    namespace = {"Path": Path}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), "<resolver>", "exec"), namespace)
    resolve = namespace["resolve_source"]
    required = ["data/seq_values.npy", "data/features.parquet", "artifacts/seq_meta.json"]
    drive = tmp_path / "drive"
    requested = drive / "capston"
    prepared = drive / "SEWS_GRU/prepared"
    for name in required[:-1]:
        path = prepared / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    with pytest.raises(FileNotFoundError, match="필수 입력"):
        resolve(requested, drive, required)
    final = prepared / required[-1]
    final.parent.mkdir(parents=True)
    final.touch()
    assert resolve(requested, drive, required) == prepared
    other = drive / "another"
    for name in required:
        path = other / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    with pytest.raises(ValueError, match="여러 개"):
        resolve(requested, drive, required)
    assert resolve(other, drive, required) == other
    with pytest.raises(FileNotFoundError, match="연결되지"):
        resolve(requested, tmp_path / "unmounted", required)
