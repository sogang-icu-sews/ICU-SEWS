"""Training primitives for ensemble v2; no work runs at import time.

Architectures, window construction and search spaces match the released v1.
Each Engine owns preprocessing fitted exclusively on its supplied training rows.
"""

import math
import random
import time

import lightgbm as lgb
import numpy as np
import optuna
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from icu_sews.models import final_gru as FG
from icu_sews.models import train_gru as T
from icu_sews.models.gru import GruSepsisModel
from icu_sews.models.lstm import SepsisLSTM

WIN = 24
MODELS = ["lgbm", "lstm", "gru"]


def score(y, p):
    return float(average_precision_score(y, p))


SPACES = {
    "lgbm": {
        "learning_rate": ("float", 0.02, 0.15, True),
        "num_leaves": ("int", 15, 255, True),
        "min_data_in_leaf": ("int", 50, 2000, True),
        "feature_fraction": ("float", 0.3, 1.0, False),
        "bagging_fraction": ("float", 0.5, 1.0, False),
        "lambda_l1": ("float", 1e-8, 10.0, True),
        "lambda_l2": ("float", 1e-8, 10.0, True),
        "pos_weight": ("cat", ["none", "sqrt"]),
    },
    "lstm": {
        "hidden": ("cat", [32, 64, 128]),
        "layers": ("int", 1, 2, False),
        "dropout": ("float", 0.0, 0.5, False),
        "head": ("cat", [16, 32, 64]),
        "lr": ("float", 1e-4, 3e-3, True),
        "weight_decay": ("float", 1e-6, 1e-2, True),
        "batch": ("cat", [512, 1024, 2048]),
        "pos_weight": ("cat", ["sqrt", "ratio"]),
    },
    "gru": {
        "hidden": ("cat", [32, 64, 128]),
        "layers": ("int", 1, 2, False),
        "dropout": ("float", 0.0, 0.5, False),
        "lr": ("float", 1e-4, 3e-3, True),
        "batch": ("cat", [128, 256, 512, 1024]),
        "pos_weight": ("cat", ["ratio", "sqrt"]),
    },
}

DEFAULTS = {
    "lgbm": {  # ICU-3 [3-5] 기준선 점검 설정 (λ≈0)
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "lambda_l1": 1e-8,
        "lambda_l2": 1e-8,
        "pos_weight": "none",
    },
    "lstm": {  # ICU-6 설정 (weight decay 0 ≈ 1e-6)
        "hidden": 64,
        "layers": 1,
        "dropout": 0.2,
        "head": 32,
        "lr": 3e-4,
        "weight_decay": 1e-6,
        "batch": 1024,
        "pos_weight": "sqrt",
    },
    "gru": {  # 팀 최종 GRU v2 설정
        "hidden": 64,
        "layers": 1,
        "dropout": 0.2,
        "lr": 3e-4,
        "batch": 128,
        "pos_weight": "ratio",
    },
}


class Windows:
    def __init__(self, values, starts, device, mask_idx):
        self.vals = torch.from_numpy(np.array(values, dtype=np.float32)).to(device)  # 복사본
        self.start = torch.from_numpy(np.array(starts, dtype=np.int64)).to(device)
        self.steps = torch.arange(WIN, device=device)
        self.mask_idx = torch.tensor(mask_idx, device=device)
        self.device = device

    def scaler(self, sp):
        f = lambda v: torch.tensor(v, dtype=torch.float32, device=self.device)  # noqa: E731
        return {"c": f(sp["center"]), "s": f(sp["scale"]), "clip": float(sp["clip"])}

    def left(self, rows_t, sc):
        """(B, 24, V+2M): 데이터 파트 seq_windows의 x, mask, delta를 이어 붙인 것과 같다."""
        idx = rows_t[:, None] - (WIN - 1 - self.steps)[None, :]
        valid = idx >= self.start[rows_t][:, None]
        raw = self.vals[idx.clamp(min=0)]
        raw = torch.where(valid[..., None], raw, torch.full_like(raw, float("nan")))
        obs = ~torch.isnan(raw)
        neg = torch.full(raw.shape, -1, dtype=torch.long, device=raw.device)
        li = torch.where(obs, self.steps[None, :, None].expand_as(neg), neg).cummax(dim=1).values
        ff = torch.gather(raw, 1, li.clamp(min=0))
        ff = torch.where(li >= 0, ff, torch.full_like(ff, float("nan")))
        delta = torch.where(li >= 0, self.steps[None, :, None] - li, torch.full_like(li, WIN))
        x = torch.nan_to_num(
            torch.clamp((ff - sc["c"]) / sc["s"], -sc["clip"], sc["clip"]), nan=0.0
        )
        m = self.mask_idx
        return torch.cat([x, obs[..., m].float(), delta[..., m].float() / WIN], dim=2)

    def packed(self, rows_t, sc):
        """GRU 입력: 실제 관측(길이 L ≤ 24)을 앞으로 당긴 창과 길이."""
        w = self.left(rows_t, sc)
        lengths = (rows_t - self.start[rows_t] + 1).clamp(max=WIN)
        idx = (WIN - lengths[:, None] + self.steps[None, :]).clamp(max=WIN - 1)
        out = torch.gather(w, 1, idx[..., None].expand(-1, -1, w.shape[2]))
        out = torch.where(self.steps[None, :, None] >= lengths[:, None, None], 0.0, out)
        return out, lengths


class Engine:
    def __init__(self, d, x_tab, windows, train_rows, config, params=None):
        self.d, self.x_tab, self.windows = d, x_tab, windows
        self.device, self.config = windows.device, config
        self.seed = config["seed"]
        self.params = params if params is not None else FG.fit_preprocessing(d, train_rows)
        self.sc = windows.scaler(self.params["sequence"])
        static = d["pp"].apply_tabular(d["static"], self.params["tabular"], T.STATIC)
        self.static = torch.from_numpy(static).to(self.device)
        self.y = d["em"].SepsisLabel.to_numpy(dtype=np.int64)
        self.y_t = torch.from_numpy(self.y.astype(np.float32)).to(self.device)
        self.n_in = len(d["cfg"]["model_prep"]["sequence"]["vars"]) + 2 * len(windows.mask_idx)

    def fit(self, kind, hp, train_rows, length, val_rows=None, trial=None):
        if kind != "lgbm":
            model, history, best_ep, best = self.train_net(
                kind, hp, train_rows, length, val_rows, trial
            )
            return model, best_ep if val_rows is not None else length, history
        train = self.lgbm_dataset(train_rows)
        kwargs = {}
        if val_rows is not None:
            kwargs = dict(
                valid_sets=[self.lgbm_dataset(val_rows, train)],
                callbacks=[lgb.early_stopping(self.config["lgbm_patience"], verbose=False)],
            )
        model = lgb.train(self.lgbm_params(hp, train_rows), train, num_boost_round=length, **kwargs)
        return model, model.best_iteration or length, []

    def predict(self, kind, model, rows):
        if kind == "lgbm":
            return model.predict(self.x_tab[rows])
        return self.predict_net(kind, model, rows)

    def set_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

    def make_net(self, kind, hp):
        if kind == "lstm":
            return SepsisLSTM(
                self.n_in, len(T.STATIC), hp["hidden"], hp["layers"], hp["dropout"], hp["head"]
            ).to(self.device)
        return GruSepsisModel(  # 팀 GRU 모델 그대로
            input_size=self.n_in,
            hidden_size=hp["hidden"],
            num_layers=hp["layers"],
            dropout=hp["dropout"],
            static_size=len(T.STATIC),
        ).to(self.device)

    def net_logits(self, kind, model, rows_t):
        if kind == "lstm":
            return model(self.windows.left(rows_t, self.sc), self.static[rows_t])
        x, lengths = self.windows.packed(rows_t, self.sc)
        return model(x, self.static[rows_t], lengths)

    @torch.no_grad()
    def predict_net(self, kind, model, rows, bs=4096):
        model.eval()
        out = []
        for i in range(0, len(rows), bs):
            r = torch.from_numpy(rows[i : i + bs]).to(self.device)
            out.append(torch.sigmoid(self.net_logits(kind, model, r)).double().cpu())
        return torch.cat(out).numpy()

    def pos_weight(self, rows, how):
        n_pos = float(self.y[rows].sum())
        ratio = (len(rows) - n_pos) / n_pos
        return {"ratio": ratio, "sqrt": math.sqrt(ratio), "none": 1.0}[how]

    def train_net(self, kind, hp, train_rows, epochs, val_rows=None, trial=None):
        """val_rows가 있으면 epoch마다 검증하고 가장 좋은 epoch의 가중치로 돌려준다(탐색).
        없으면 epochs만큼 학습한 마지막 가중치를 돌려준다(재학습)."""
        self.set_seed(self.seed)
        model = self.make_net(kind, hp)
        if kind == "lstm":
            opt = torch.optim.AdamW(
                model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"]
            )
        else:  # 팀 GRU와 같은 Adam
            opt = torch.optim.Adam(model.parameters(), lr=hp["lr"])
        pw = torch.tensor(self.pos_weight(train_rows, hp["pos_weight"]), device=self.device)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
        rng = np.random.default_rng(self.seed)
        best, best_state, best_ep, wait, hist = -np.inf, None, 0, 0, []
        for ep in range(1, epochs + 1):
            model.train()
            t0, total = time.time(), 0.0
            order = rng.permutation(train_rows)
            for i in range(0, len(order), hp["batch"]):
                r = torch.from_numpy(order[i : i + hp["batch"]]).to(self.device)
                opt.zero_grad(set_to_none=True)
                loss = lossf(self.net_logits(kind, model, r), self.y_t[r])
                if not torch.isfinite(loss):
                    raise (
                        optuna.TrialPruned("손실이 발산했다")
                        if trial
                        else RuntimeError("손실 발산")
                    )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += loss.item() * len(r)
            rec = {"epoch": ep, "loss": total / len(order), "sec": round(time.time() - t0, 1)}
            if val_rows is not None:
                p = self.predict_net(kind, model, val_rows)
                rec["val"] = float(score(self.y[val_rows], p))
                rec["val_AUROC"] = float(roc_auc_score(self.y[val_rows], p))
                if rec["val"] > best:
                    best, best_ep, wait = rec["val"], ep, 0
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    wait += 1
            hist.append(rec)
            shown = ", ".join(f"{k} {v:.4f}" for k, v in rec.items() if k not in ("epoch", "sec"))
            print(f"   {kind} epoch {ep}: {shown}, {rec['sec']:.0f}초")
            if trial is not None:
                trial.set_user_attr("history", hist)
                trial.report(rec["val"], ep)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            if val_rows is not None and wait >= self.config["patience"]:
                break
        if val_rows is not None:
            model.load_state_dict(best_state)
        return model, hist, best_ep, best

    def lgbm_params(self, hp, rows):
        params = {
            "objective": "binary",
            "metric": "average_precision",
            "learning_rate": hp["learning_rate"],
            "num_leaves": hp["num_leaves"],
            "min_data_in_leaf": hp["min_data_in_leaf"],
            "feature_fraction": hp["feature_fraction"],
            "bagging_fraction": hp["bagging_fraction"],
            "bagging_freq": 1,
            "lambda_l1": hp["lambda_l1"],
            "lambda_l2": hp["lambda_l2"],
            "seed": self.seed,
            "num_threads": self.config["threads"],
            "force_col_wise": True,
            "verbose": -1,
        }
        if hp["pos_weight"] != "none":  # 양성 가중치는 그 단계의 학습 행에서 계산한다
            params["scale_pos_weight"] = self.pos_weight(rows, hp["pos_weight"])
        return params

    def lgbm_dataset(self, rows, reference=None):
        return lgb.Dataset(
            self.x_tab[rows],
            self.y[rows],
            reference=reference,
            params={"feature_pre_filter": False, "max_bin": 255, "verbose": -1},
            free_raw_data=False,
        ).construct()
