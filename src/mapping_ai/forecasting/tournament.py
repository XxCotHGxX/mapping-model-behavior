"""SHA-256 pre-reveal sealed forecasting tournament and competing interaction predictors."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def freeze_forecasts(
    forecast_id: str,
    records: list[dict[str, Any]],
    output_dir: Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Seal forecasts with UTC timestamp and SHA-256 digest BEFORE revealing joint outcomes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sealed_at = datetime.now(timezone.utc).isoformat()
    payload = {
        "forecast_id": forecast_id,
        "sealed_at_utc": sealed_at,
        "metadata": metadata or {},
        "records": records,
    }
    digest = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    wrapper = {
        "sha256": digest,
        "payload": payload,
    }
    out_path = output_dir / f"{forecast_id}_sealed.json"
    out_path.write_text(json.dumps(wrapper, indent=2), encoding="utf-8")
    return out_path


def verify_sealed_forecasts(sealed_path: Path) -> dict[str, Any]:
    """Verify SHA-256 seal integrity; raise ValueError if tampered."""
    wrapper = json.loads(sealed_path.read_text(encoding="utf-8"))
    expected = wrapper["sha256"]
    actual = hashlib.sha256(_canonical_json(wrapper["payload"]).encode("utf-8")).hexdigest()
    if expected != actual:
        raise ValueError(
            f"Forecast seal mismatch for {sealed_path}: expected {expected}, got {actual}"
        )
    return wrapper["payload"]


def build_marginal_features(
    delta_a: np.ndarray,
    delta_b: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """Build non-structural marginal features for the shrunken_sum baseline."""
    da = np.asarray(delta_a, dtype=np.float64)
    db = np.asarray(delta_b, dtype=np.float64)
    al = np.asarray(alpha, dtype=np.float64)
    abs_sum = np.abs(da) + np.abs(db)
    abs_min = np.minimum(np.abs(da), np.abs(db))
    signed_gmean = np.sign(da * db) * np.sqrt(np.abs(da * db))
    return np.column_stack([da + db, da * db, abs_sum, abs_min, signed_gmean, al, al**2])


def _fit_linear_scale_proxy(
    errors: np.ndarray,
    proxy: np.ndarray,
) -> tuple[float, float, float]:
    """Fit non-negative scale s_i = sigma0 + sigma1 * u_i and conformal 95% multiplier q95."""
    e = np.asarray(errors, dtype=np.float64)
    u = np.asarray(proxy, dtype=np.float64)
    n = len(e)
    if n == 0:
        return 0.05, 0.0, 1.96
    u_c = u - float(np.mean(u))
    e_c = e - float(np.mean(e))
    var_u = float(np.mean(u_c**2))
    cov_ue = float(np.mean(u_c * e_c))
    sigma1 = max(0.0, cov_ue / max(var_u, 1e-12))
    sigma0 = max(1e-3, float(np.mean(e)) - sigma1 * float(np.mean(u)))
    scale = np.maximum(sigma0 + sigma1 * u, 1e-4)
    scores = np.sort(e / scale)
    rank_idx = min(n - 1, max(0, int(np.ceil(0.95 * (n + 1))) - 1))
    q95 = float(scores[rank_idx])
    return sigma0, sigma1, max(q95, 1e-3)


@dataclass
class RidgeInteractionModel:
    """Simple ridge-regularized interaction predictor: y_hat = dA + dB + w^T x + b."""

    weights: np.ndarray
    intercept: float
    mean: np.ndarray
    std: np.ndarray
    residual_std: float

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        delta_a: np.ndarray,
        delta_b: np.ndarray,
        delta_ab: np.ndarray,
        l2_reg: float = 10.0,
    ) -> "RidgeInteractionModel":
        residuals = delta_ab - (delta_a + delta_b)
        if len(residuals) < 3 or features.shape[1] == 0:
            return cls(
                weights=np.zeros(features.shape[1], dtype=np.float64),
                intercept=float(np.mean(residuals)) if len(residuals) else 0.0,
                mean=np.zeros(features.shape[1], dtype=np.float64),
                std=np.ones(features.shape[1], dtype=np.float64),
                residual_std=float(np.std(residuals)) if len(residuals) else 0.1,
            )

        mean = features.mean(axis=0)
        std = features.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        x_norm = (features - mean) / std
        y_center = residuals - residuals.mean()

        xtx = x_norm.T @ x_norm + l2_reg * np.eye(x_norm.shape[1])
        w = np.linalg.solve(xtx, x_norm.T @ y_center)
        intercept = float(residuals.mean())
        preds = x_norm @ w + intercept
        resid_std = float(np.sqrt(np.mean((residuals - preds) ** 2)))
        return cls(
            weights=w,
            intercept=intercept,
            mean=mean,
            std=std,
            residual_std=max(resid_std, 1e-4),
        )

    def predict(
        self,
        features: np.ndarray,
        delta_a: np.ndarray,
        delta_b: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_norm = (features - self.mean) / self.std
        interaction_hat = x_norm @ self.weights + self.intercept
        pred = delta_a + delta_b + interaction_hat
        half_width = 1.96 * self.residual_std
        return pred, pred - half_width, pred + half_width


@dataclass
class ConformalAdditiveIntervals:
    """Pair-calibrated heteroscedastic conformal 95% intervals around additive ΔA + ΔB."""

    sigma0: float
    sigma1: float
    q95: float

    @classmethod
    def fit(
        cls,
        delta_a: np.ndarray,
        delta_b: np.ndarray,
        delta_ab: np.ndarray,
        pair_ids: list[str] | None = None,
    ) -> "ConformalAdditiveIntervals":
        da = np.asarray(delta_a, dtype=np.float64)
        db = np.asarray(delta_b, dtype=np.float64)
        dab = np.asarray(delta_ab, dtype=np.float64)
        err = np.abs(dab - (da + db))
        proxy = np.abs(da) + np.abs(db)
        _ = pair_ids
        sigma0, sigma1, q95 = _fit_linear_scale_proxy(err, proxy)
        return cls(sigma0=sigma0, sigma1=sigma1, q95=q95)

    def predict(
        self,
        delta_a: np.ndarray,
        delta_b: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        da = np.asarray(delta_a, dtype=np.float64)
        db = np.asarray(delta_b, dtype=np.float64)
        pred = da + db
        half = self.q95 * np.maximum(self.sigma0 + self.sigma1 * (np.abs(da) + np.abs(db)), 1e-4)
        return pred, pred - half, pred + half


@dataclass
class ConformalHeteroscedasticRidgeModel:
    """Ridge interaction model with pair-grouped OOF heteroscedastic conformal 95% intervals."""

    base_model: RidgeInteractionModel
    sigma0: float
    sigma1: float
    q95: float

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        delta_a: np.ndarray,
        delta_b: np.ndarray,
        delta_ab: np.ndarray,
        pair_ids: list[str] | None = None,
        l2_reg: float = 10.0,
    ) -> "ConformalHeteroscedasticRidgeModel":
        x = np.asarray(features, dtype=np.float64)
        da = np.asarray(delta_a, dtype=np.float64)
        db = np.asarray(delta_b, dtype=np.float64)
        dab = np.asarray(delta_ab, dtype=np.float64)
        base_model = RidgeInteractionModel.fit(x, da, db, dab, l2_reg=l2_reg)

        n = len(dab)
        if pair_ids is None:
            pair_ids = [str(i) for i in range(n)]
        unique_pairs = sorted(set(str(p) for p in pair_ids))

        if len(unique_pairs) >= 2 and n >= 4:
            n_folds = min(5, len(unique_pairs))
            pair_to_fold = {p: i % n_folds for i, p in enumerate(unique_pairs)}
            row_folds = np.array([pair_to_fold[str(p)] for p in pair_ids], dtype=np.int64)
            oof_pred = np.empty(n, dtype=np.float64)
            for fold in range(n_folds):
                tr_mask = row_folds != fold
                va_mask = row_folds == fold
                if int(np.sum(tr_mask)) < 2:
                    oof_pred[va_mask], _, _ = base_model.predict(x[va_mask], da[va_mask], db[va_mask])
                else:
                    fold_mod = RidgeInteractionModel.fit(
                        x[tr_mask], da[tr_mask], db[tr_mask], dab[tr_mask], l2_reg=l2_reg
                    )
                    oof_pred[va_mask], _, _ = fold_mod.predict(x[va_mask], da[va_mask], db[va_mask])
        else:
            oof_pred, _, _ = base_model.predict(x, da, db)

        err = np.abs(dab - oof_pred)
        i_hat = np.abs(oof_pred - (da + db))
        proxy = np.abs(da) + np.abs(db) + i_hat
        sigma0, sigma1, q95 = _fit_linear_scale_proxy(err, proxy)
        return cls(base_model=base_model, sigma0=sigma0, sigma1=sigma1, q95=q95)

    def predict(
        self,
        features: np.ndarray,
        delta_a: np.ndarray,
        delta_b: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(features, dtype=np.float64)
        da = np.asarray(delta_a, dtype=np.float64)
        db = np.asarray(delta_b, dtype=np.float64)
        pred, _, _ = self.base_model.predict(x, da, db)
        proxy = np.abs(da) + np.abs(db) + np.abs(pred - (da + db))
        half = self.q95 * np.maximum(self.sigma0 + self.sigma1 * proxy, 1e-4)
        return pred, pred - half, pred + half


def compute_relative_mae_cis(
    err_ref: np.ndarray,
    err_model: np.ndarray,
    pair_ids: list[str],
    unit_a_ids: list[str] | None = None,
    unit_b_ids: list[str] | None = None,
    n_boot: int = 2000,
    seed: int = 20261217,
) -> dict[str, Any]:
    """Compute observed % MAE reduction plus both pair-cluster and dyadic edit-unit 95% CIs."""
    er = np.asarray(err_ref, dtype=np.float64)
    em = np.asarray(err_model, dtype=np.float64)
    mean_r = float(np.mean(er))
    mean_m = float(np.mean(em))
    obs_pct = 100.0 * (mean_r - mean_m) / max(mean_r, 1e-8)

    unique_pairs = sorted(set(pair_ids))
    p2i = {p: np.where(np.array(pair_ids, dtype=object) == p)[0] for p in unique_pairs}
    rng = np.random.default_rng(seed)

    # 1. Pair-cluster bootstrap
    n_p = len(unique_pairs)
    b_pair = []
    for _ in range(n_boot):
        idxs = np.concatenate([p2i[unique_pairs[s]] for s in rng.integers(0, n_p, size=n_p)])
        mr = float(np.mean(er[idxs]))
        mm = float(np.mean(em[idxs]))
        b_pair.append(100.0 * (mr - mm) / max(mr, 1e-8))

    out: dict[str, Any] = {
        "pct_reduction": obs_pct,
        "pair_ci_low": float(np.quantile(b_pair, 0.025)),
        "pair_ci_high": float(np.quantile(b_pair, 0.975)),
    }

    # 2. Dyadic edit-unit (pigeonhole) node bootstrap over participating edits
    if unit_a_ids is not None and unit_b_ids is not None:
        units = sorted(set(unit_a_ids) | set(unit_b_ids))
        u_idx = {u: i for i, u in enumerate(units)}
        ia = np.array([u_idx[u] for u in unit_a_ids], dtype=np.int64)
        ib = np.array([u_idx[u] for u in unit_b_ids], dtype=np.int64)
        n_u = len(units)
        b_edit = []
        attempts = 0
        while len(b_edit) < n_boot and attempts < n_boot * 4:
            attempts += 1
            counts = np.bincount(rng.integers(0, n_u, size=n_u), minlength=n_u)
            w = counts[ia] * counts[ib]
            w_sum = float(np.sum(w))
            if w_sum <= 0.0:
                continue
            mr = float(np.sum(w * er) / w_sum)
            mm = float(np.sum(w * em) / w_sum)
            b_edit.append(100.0 * (mr - mm) / max(mr, 1e-8))
        out["n_distinct_edits"] = n_u
        out["edit_ci_low"] = float(np.quantile(b_edit, 0.025)) if b_edit else float("nan")
        out["edit_ci_high"] = float(np.quantile(b_edit, 0.975)) if b_edit else float("nan")
    return out


def classify_two_way_ci(
    pct_gain: float,
    pair_ci_low: float,
    edit_ci_low: float | None,
) -> str:
    """Apply the two-way (pair + edit-unit) confirmation standard evenly to any predictor."""
    if pct_gain <= 0.0:
        return "loss_or_null"
    if (
        pair_ci_low > 0.0
        and edit_ci_low is not None
        and not np.isnan(edit_ci_low)
        and edit_ci_low > 0.0
    ):
        return "two_way_confirmed"
    if pair_ci_low > 0.0:
        return "pair_only_edit_unconfirmed"
    return "unconfirmed"


def compute_collision_triage(
    sealed_path: Path,
    observed_records: dict[tuple[str, str, float], dict[str, float]],
    predictor_names: list[str],
    tau_list: tuple[float, ...] = (0.05, 0.10, 0.25),
) -> dict[str, Any]:
    """Compute pairs/rows needed to inspect in predicted rank order to catch >=90% of colliding pairs."""
    payload = verify_sealed_forecasts(sealed_path)
    rows = []
    for rec in payload["records"]:
        key = (str(rec["pair_id"]), str(rec["task"]), float(rec["alpha"]))
        if key in observed_records:
            rows.append((rec, observed_records[key]))
    if not rows:
        return {}

    unique_pairs = sorted({str(rec["pair_id"]) for rec, _ in rows})
    pair_max_na: dict[str, float] = {p: 0.0 for p in unique_pairs}
    for rec, obs in rows:
        pid = str(rec["pair_id"])
        na = abs(float(obs["delta_ab"]) - (float(obs["delta_a"]) + float(obs["delta_b"])))
        if na > pair_max_na[pid]:
            pair_max_na[pid] = na

    triage_out: dict[str, Any] = {}
    for tau in tau_list:
        tau_key = f"tau_{tau:.2f}"
        n_col_pairs = sum(1 for v in pair_max_na.values() if v > tau)
        target_90_pairs = int(np.ceil(0.90 * n_col_pairs))
        n_col_rows = sum(
            1
            for _, obs in rows
            if abs(float(obs["delta_ab"]) - (float(obs["delta_a"]) + float(obs["delta_b"]))) > tau
        )
        target_90_rows = int(np.ceil(0.90 * n_col_rows))

        by_mod: dict[str, Any] = {}
        for pname in predictor_names:
            pair_scores: dict[str, float] = {p: -1.0 for p in unique_pairs}
            row_scores: list[tuple[float, bool]] = []
            for rec, obs in rows:
                pid = str(rec["pair_id"])
                y_add = float(obs["delta_a"]) + float(obs["delta_b"])
                y_pred = float(rec["predictions"][pname]["mean"])
                sc = abs(y_add) if pname == "additive" else abs(y_pred - y_add)
                if sc > pair_scores[pid]:
                    pair_scores[pid] = sc
                is_col = abs(float(obs["delta_ab"]) - y_add) > tau
                row_scores.append((sc, is_col))

            ranked_pairs = sorted(unique_pairs, key=lambda pid: -pair_scores[pid])
            pairs_needed = len(unique_pairs)
            if target_90_pairs > 0:
                hits_p = 0
                for idx_p, pid in enumerate(ranked_pairs, 1):
                    if pair_max_na[pid] > tau:
                        hits_p += 1
                        if hits_p >= target_90_pairs:
                            pairs_needed = idx_p
                            break
            else:
                pairs_needed = 0

            row_scores.sort(key=lambda x: -x[0])
            rows_needed = len(rows)
            if target_90_rows > 0:
                hits_r = 0
                for idx_r, (_, flag) in enumerate(row_scores, 1):
                    if flag:
                        hits_r += 1
                        if hits_r >= target_90_rows:
                            rows_needed = idx_r
                            break
            else:
                rows_needed = 0

            by_mod[pname] = {
                "pairs_tried_for_90pct": pairs_needed,
                "pct_pairs_tried_for_90pct": 100.0 * pairs_needed / max(1, len(unique_pairs)),
                "rows_tried_for_90pct": rows_needed,
                "pct_rows_tried_for_90pct": 100.0 * rows_needed / max(1, len(rows)),
                "upfront_joint_pairs_probed": len(unique_pairs) if pname == "few_prompt_pair_cal" else 0,
                "_ranked_pairs": ranked_pairs,
                "_pair_scores": pair_scores,
            }

        n_total_p = len(unique_pairs)
        rand_exp = float(target_90_pairs * (n_total_p + 1) / (n_col_pairs + 1)) if (target_90_pairs > 0 and n_col_pairs > 0) else 0.0
        two_stage: dict[str, Any] | None = None
        if "shrunken_sum" in by_mod and "few_prompt_pair_cal" in by_mod:
            stage1_n = int(by_mod["shrunken_sum"]["pairs_tried_for_90pct"])
            stage1_pool = by_mod["shrunken_sum"]["_ranked_pairs"][:stage1_n]
            cal_scores = by_mod["few_prompt_pair_cal"]["_pair_scores"]
            reranked_stage1 = sorted(stage1_pool, key=lambda pid: -cal_scores[pid])
            within_rank = stage1_n
            if target_90_pairs > 0:
                hits_ts = 0
                for idx_ts, pid in enumerate(reranked_stage1, 1):
                    if pair_max_na[pid] > tau:
                        hits_ts += 1
                        if hits_ts >= target_90_pairs:
                            within_rank = idx_ts
                            break
            else:
                within_rank = 0
            two_stage = {
                "stage1_ordering_rule": "shrunken_sum",
                "stage1_4prompt_checks": stage1_n,
                "full_4prompt_checks": n_total_p,
                "pct_4prompt_checks_saved": 100.0 * (1.0 - stage1_n / max(1, n_total_p)),
                "within_stage1_4prompt_rank_for_90pct": within_rank,
            }

        for pname in list(by_mod.keys()):
            by_mod[pname].pop("_ranked_pairs", None)
            by_mod[pname].pop("_pair_scores", None)

        entry_t: dict[str, Any] = {
            "tau": tau,
            "n_total_pairs": n_total_p,
            "n_colliding_pairs": n_col_pairs,
            "target_90pct_pairs": target_90_pairs,
            "random_order_expected_pairs": rand_exp,
            "random_order_pct_pairs": 100.0 * rand_exp / max(1, n_total_p),
            "n_total_rows": len(rows),
            "n_colliding_rows": n_col_rows,
            "target_90pct_rows": target_90_rows,
            "by_predictor": by_mod,
        }
        if two_stage is not None:
            entry_t["two_stage_shrunken_then_4prompt"] = two_stage
        triage_out[tau_key] = entry_t
    return triage_out


def score_forecasts(
    sealed_path: Path,
    observed_records: dict[tuple[str, str, float], dict[str, float]],
    predictor_names: list[str],
    nonadd_tau: float = 0.10,
    n_boot: int = 2000,
    seed: int = 20261216,
    edit_pairs: dict[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Verify seal, align pre-reveal forecasts with observed joint edits, and compute two-way CIs & triage."""
    payload = verify_sealed_forecasts(sealed_path)
    revealed_at = datetime.now(timezone.utc).isoformat()
    if payload["sealed_at_utc"] >= revealed_at:
        raise ValueError("Invalid seal timestamp ordering.")

    rows = []
    for rec in payload["records"]:
        key = (str(rec["pair_id"]), str(rec["task"]), float(rec["alpha"]))
        if key not in observed_records:
            continue
        obs = observed_records[key]
        rows.append((rec, obs))

    if not rows:
        return {"n_scored": 0}

    y_true = np.array([obs["delta_ab"] for _, obs in rows], dtype=np.float64)
    y_add = np.array([obs["delta_a"] + obs["delta_b"] for _, obs in rows], dtype=np.float64)
    nonadd_mag = np.abs(y_true - y_add)
    is_nonadd = nonadd_mag > nonadd_tau
    k_limit = int(np.sum(is_nonadd))

    # Group IDs for pair-cluster bootstrap
    pair_ids = [str(rec["pair_id"]) for rec, _ in rows]
    unique_pairs = sorted(set(pair_ids))
    n_unique_nonadd_pairs = len({p for p, flag in zip(pair_ids, is_nonadd) if flag})
    pair_to_indices: dict[str, np.ndarray] = {
        p: np.array([i for i, pid in enumerate(pair_ids) if pid == p], dtype=np.int64)
        for p in unique_pairs
    }

    # Resolve edit unit IDs for dyadic by-edit bootstrap (from edit_pairs arg or forecast records)
    unit_a_ids: list[str] | None = None
    unit_b_ids: list[str] | None = None
    if edit_pairs is not None:
        if all(pid in edit_pairs for pid in pair_ids):
            unit_a_ids = [str(edit_pairs[pid][0]) for pid in pair_ids]
            unit_b_ids = [str(edit_pairs[pid][1]) for pid in pair_ids]
    elif all(("a" in rec and "b" in rec) for rec, _ in rows):
        unit_a_ids = [str(rec["a"]) for rec, _ in rows]
        unit_b_ids = [str(rec["b"]) for rec, _ in rows]

    n_distinct_edits: int | None = None
    dyadic_weights: list[np.ndarray] = []
    if unit_a_ids is not None and unit_b_ids is not None:
        unique_units = sorted(set(unit_a_ids) | set(unit_b_ids))
        n_distinct_edits = len(unique_units)
        u_map = {u: i for i, u in enumerate(unique_units)}
        ia_arr = np.array([u_map[u] for u in unit_a_ids], dtype=np.int64)
        ib_arr = np.array([u_map[u] for u in unit_b_ids], dtype=np.int64)
        rng_edit = np.random.default_rng(seed + 101)
        attempts = 0
        while len(dyadic_weights) < n_boot and attempts < n_boot * 4:
            attempts += 1
            counts = np.bincount(rng_edit.integers(0, n_distinct_edits, size=n_distinct_edits), minlength=n_distinct_edits)
            w = (counts[ia_arr] * counts[ib_arr]).astype(np.float64)
            if w.sum() > 0.0:
                dyadic_weights.append(w)

    # Task-equal weights
    tasks = [rec["task"] for rec, _ in rows]
    task_counts = {t: tasks.count(t) for t in set(tasks)}
    row_weights = np.array([1.0 / (len(task_counts) * task_counts[t]) for t in tasks], dtype=np.float64)
    row_weights /= row_weights.sum()

    results_by_model: dict[str, dict[str, Any]] = {}
    abs_errors_by_model: dict[str, np.ndarray] = {}
    pred_nonadd_by_model: dict[str, np.ndarray] = {}

    for pname in predictor_names:
        y_pred = np.array([float(rec["predictions"][pname]["mean"]) for rec, _ in rows], dtype=np.float64)
        lo = np.array([float(rec["predictions"][pname]["ci_low"]) for rec, _ in rows], dtype=np.float64)
        hi = np.array([float(rec["predictions"][pname]["ci_high"]) for rec, _ in rows], dtype=np.float64)

        abs_err = np.abs(y_true - y_pred)
        abs_errors_by_model[pname] = abs_err
        pred_nonadd = np.abs(y_pred - y_add)
        pred_nonadd_by_model[pname] = pred_nonadd

        overall_mae = float(np.mean(abs_err))
        task_weighted_mae = float(np.sum(abs_err * row_weights))
        nonadd_mae = float(np.mean(abs_err[is_nonadd])) if np.any(is_nonadd) else float("nan")

        if np.any(is_nonadd):
            rank_order = np.argsort(-pred_nonadd, kind="stable")
            top_k_idx = rank_order[:k_limit]
            hits_k = int(np.sum(is_nonadd[top_k_idx]))
            recall_at_k = float(hits_k / k_limit)
            precision_at_k = float(hits_k / k_limit)
            tail_pi_cov = float(np.mean((y_true[is_nonadd] >= lo[is_nonadd]) & (y_true[is_nonadd] <= hi[is_nonadd])))
            tail_pi_width = float(np.mean((hi - lo)[is_nonadd]))
        else:
            hits_k = 0
            recall_at_k = float("nan")
            precision_at_k = float("nan")
            tail_pi_cov = float("nan")
            tail_pi_width = float("nan")
            rank_order = np.argsort(-pred_nonadd, kind="stable")

        coverage = float(np.mean((y_true >= lo) & (y_true <= hi)))
        mean_width = float(np.mean(hi - lo))

        entry: dict[str, Any] = {
            "overall_mae": overall_mae,
            "task_weighted_mae": task_weighted_mae,
            "nonadd_mae": nonadd_mae,
            "tail_hits_at_k": hits_k,
            "tail_recall_at_k": recall_at_k,
            "tail_precision_at_k": precision_at_k,
            "pi95_coverage": coverage,
            "pi95_mean_width": mean_width,
            "tail_pi95_coverage": tail_pi_cov,
            "tail_pi95_mean_width": tail_pi_width,
        }
        for top_b_n in (25, 50, 100):
            if len(rows) >= top_b_n and np.any(is_nonadd):
                top_b = rank_order[:top_b_n]
                hits_b = float(np.sum(is_nonadd[top_b]))
                entry[f"precision_at_{top_b_n}"] = float(hits_b / top_b_n)
                entry[f"recall_at_{top_b_n}"] = float(hits_b / k_limit)

        results_by_model[pname] = entry

    rng = np.random.default_rng(seed)
    n_u = len(unique_pairs)
    boot_indices = [
        np.concatenate([pair_to_indices[unique_pairs[s]] for s in rng.integers(0, n_u, size=n_u)])
        for _ in range(n_boot)
    ]

    for pname in predictor_names:
        err_p = abs_errors_by_model[pname]
        pna_p = pred_nonadd_by_model[pname]
        b_overall = []
        b_nonadd = []
        b_recall = []
        for idxs in boot_indices:
            b_overall.append(float(np.mean(err_p[idxs])))
            na_sub = is_nonadd[idxs]
            if np.any(na_sub):
                b_nonadd.append(float(np.mean(err_p[idxs][na_sub])))
                k_sub = int(np.sum(na_sub))
                top_sub = np.argsort(-pna_p[idxs], kind="stable")[:k_sub]
                b_recall.append(float(np.sum(na_sub[top_sub]) / k_sub))
        results_by_model[pname]["overall_mae_ci_low"] = float(np.quantile(b_overall, 0.025))
        results_by_model[pname]["overall_mae_ci_high"] = float(np.quantile(b_overall, 0.975))
        results_by_model[pname]["nonadd_mae_ci_low"] = float(np.quantile(b_nonadd, 0.025)) if b_nonadd else float("nan")
        results_by_model[pname]["nonadd_mae_ci_high"] = float(np.quantile(b_nonadd, 0.975)) if b_nonadd else float("nan")
        results_by_model[pname]["tail_recall_at_k_ci_low"] = float(np.quantile(b_recall, 0.025)) if b_recall else float("nan")
        results_by_model[pname]["tail_recall_at_k_ci_high"] = float(np.quantile(b_recall, 0.975)) if b_recall else float("nan")

    def _attach_relative_reduction(
        ref_name: str,
        pct_key: str,
        lo_key: str,
        hi_key: str,
        edit_lo_key: str,
        edit_hi_key: str,
    ) -> None:
        if ref_name not in abs_errors_by_model:
            return
        err_ref = abs_errors_by_model[ref_name]
        mean_ref_all = float(np.mean(err_ref))
        for pname in predictor_names:
            if pname == ref_name:
                results_by_model[pname][pct_key] = 0.0
                results_by_model[pname][lo_key] = 0.0
                results_by_model[pname][hi_key] = 0.0
                if dyadic_weights:
                    results_by_model[pname][edit_lo_key] = 0.0
                    results_by_model[pname][edit_hi_key] = 0.0
                continue
            err_p = abs_errors_by_model[pname]
            diffs = []
            for idxs in boot_indices:
                m_ref = float(np.mean(err_ref[idxs]))
                m_p = float(np.mean(err_p[idxs]))
                diffs.append(100.0 * (m_ref - m_p) / max(m_ref, 1e-8))
            obs_red = 100.0 * (mean_ref_all - float(np.mean(err_p))) / max(mean_ref_all, 1e-8)
            results_by_model[pname][pct_key] = obs_red
            results_by_model[pname][lo_key] = float(np.quantile(diffs, 0.025))
            results_by_model[pname][hi_key] = float(np.quantile(diffs, 0.975))

            if dyadic_weights:
                e_diffs = []
                for w in dyadic_weights:
                    ws = float(np.sum(w))
                    m_ref = float(np.sum(w * err_ref) / ws)
                    m_p = float(np.sum(w * err_p) / ws)
                    e_diffs.append(100.0 * (m_ref - m_p) / max(m_ref, 1e-8))
                results_by_model[pname][edit_lo_key] = float(np.quantile(e_diffs, 0.025))
                results_by_model[pname][edit_hi_key] = float(np.quantile(e_diffs, 0.975))

    _attach_relative_reduction(
        "additive",
        "mae_reduction_pct_vs_additive",
        "mae_reduction_ci_low",
        "mae_reduction_ci_high",
        "mae_reduction_edit_ci_low",
        "mae_reduction_edit_ci_high",
    )
    _attach_relative_reduction(
        "shrunken_sum",
        "mae_reduction_pct_vs_shrunken",
        "mae_reduction_vs_shrunken_ci_low",
        "mae_reduction_vs_shrunken_ci_high",
        "mae_reduction_vs_shrunken_edit_ci_low",
        "mae_reduction_vs_shrunken_edit_ci_high",
    )
    if "shrunken_sum" in abs_errors_by_model:
        for pname in predictor_names:
            if pname == "shrunken_sum":
                results_by_model[pname]["vs_shrunken_verdict"] = "reference"
                continue
            m_entry = results_by_model[pname]
            m_entry["vs_shrunken_verdict"] = classify_two_way_ci(
                m_entry["mae_reduction_pct_vs_shrunken"],
                m_entry["mae_reduction_vs_shrunken_ci_low"],
                m_entry.get("mae_reduction_vs_shrunken_edit_ci_low"),
            )

    triage = compute_collision_triage(sealed_path, observed_records, predictor_names, tau_list=(0.05, 0.10, 0.25))

    return {
        "forecast_id": payload["forecast_id"],
        "sealed_at_utc": payload["sealed_at_utc"],
        "revealed_at_utc": revealed_at,
        "sha256_verified": True,
        "n_scored": len(rows),
        "n_unique_pairs_scored": len(unique_pairs),
        "n_distinct_test_edits": n_distinct_edits,
        "n_nonadditive_gt_tau": k_limit,
        "n_unique_nonadd_pairs_gt_tau": n_unique_nonadd_pairs,
        "k_budget_positives": k_limit,
        "nonadd_tau": nonadd_tau,
        "collision_triage": triage,
        "models": results_by_model,
    }
