"""Plot the frozen daily model's validation rank IC by number of trees.

Shows why early stopping picked best_iteration 9 (10 trees): the validation
rank IC at every tree count from 1 to n_estimators (1000), with the chosen
tree count, the point where early stopping actually stopped, and the
n_estimators cap marked.

How (same trick as scripts/diagnose_w3_training_ceiling.py, item 37):
  1. Retrain the frozen model exactly as run_ml_backtest.train_frozen_model does
     and check its fingerprint against config/frozen_daily_model.json.
  2. Train the same model with the same params but no early stopping, so all
     n_estimators trees exist. With tree_method=exact, n_jobs=1 and
     subsample=1 the first k trees do not depend on the eval set; this is
     checked by fingerprinting the first best_iteration+1 trees of the full run.
  3. For each tree count k, predict validation with iteration_range=(0, k) and
     compute rank IC with daily_rank_ic/summarize_ic directly. XGBoost's
     evals_result() is not used (item 37: unreliable for custom metrics when
     early stopping is not driving the stop).

Data: train (2002-10-29~2019-12-31) and validation (2020-01-01~2023-06-30) only,
through split_by_time. The test and forward segments are never read.
This is a visualization of the existing frozen model, not a new experiment:
nothing here changes the model, the strategy or any decision.

    STOCKLENS_UNIVERSE=top50 PYTHONPATH=. .venv/bin/python scripts/plot_frozen_model_ic_curve.py
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

from scripts.run_ml_backtest import (  # noqa: E402
    DETERMINISTIC_PARAMS,
    _load_priced_dataset,
    expected_frozen_model,
    frozen_model_fingerprint,
    train_frozen_model,
)
from src.ml.cross_section import daily_rank_ic, rank_by_date, summarize_ic  # noqa: E402
from src.models.predict import DEFAULT_PARAMS, EARLY_STOPPING_ROUNDS  # noqa: E402

# Every tree count up to DENSE_UNTIL, then every SPARSE_STEP trees up to n_estimators.
DENSE_UNTIL = 100
SPARSE_STEP = 10
OUT_ROOT = Path("reports/runs")  # git-ignored


def tree_counts(n_estimators: int) -> list[int]:
    dense = list(range(1, min(DENSE_UNTIL, n_estimators) + 1))
    sparse = list(range(DENSE_UNTIL + SPARSE_STEP, n_estimators + 1, SPARSE_STEP))
    return dense + sparse


def prefix_fingerprint(model: XGBRegressor, features: tuple[str, ...], n_trees: int) -> str:
    """Same hash as run_ml_backtest.frozen_model_fingerprint, over the first n_trees trees."""
    trees = model.get_booster().get_dump(with_stats=False)[:n_trees]
    payload = json.dumps({"features": list(features), "trees": trees})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def val_ic_at(model: XGBRegressor, validation: pd.DataFrame, features: tuple[str, ...], n_trees: int) -> float:
    frame = validation[["trade_date", "target_return_5d"]].copy()
    frame["score"] = model.predict(validation[list(features)], iteration_range=(0, n_trees))
    return summarize_ic(daily_rank_ic(frame, "score", "target_return_5d")).mean_ic


def train_without_early_stopping(splits, features: tuple[str, ...]) -> XGBRegressor:
    model = XGBRegressor(**{**DEFAULT_PARAMS, **DETERMINISTIC_PARAMS})
    model.fit(splits.train[list(features)], rank_by_date(splits.train, "target_return_5d"), verbose=False)
    return model


def plot_curve(curve: pd.Series, best_trees: int, stopped_trees: int, n_estimators: int, out_path: Path) -> None:
    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [3, 2]})
    for ax, data in ((ax_full, curve), (ax_zoom, curve[curve.index <= DENSE_UNTIL])):
        ax.plot(data.index, data.values, color="#3b6ea5", linewidth=1.4)
        ax.axhline(0.0, color="#999999", linewidth=0.8)
        ax.axvline(best_trees, color="#c0392b", linestyle="--", label=f"chosen: {best_trees} trees (best_iteration {best_trees - 1})")
        ax.axvline(stopped_trees, color="#e67e22", linestyle=":", label=f"stopped: {stopped_trees} trees (+{EARLY_STOPPING_ROUNDS} rounds)")
        ax.axvspan(best_trees, stopped_trees, color="#e67e22", alpha=0.08)
        ax.scatter([best_trees], [curve.loc[best_trees]], color="#c0392b", zorder=3)
        ax.set_xlabel("number of trees")
        ax.set_ylabel("validation mean daily rank IC")
        ax.grid(alpha=0.3)
    ax_full.axvline(n_estimators, color="#555555", linestyle="-.", label=f"n_estimators cap: {n_estimators}")
    ax_full.set_title(f"Frozen daily model: validation IC, 1-{n_estimators} trees")
    ax_zoom.set_title(f"Zoom: 1-{DENSE_UNTIL} trees")
    ax_full.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    dataset = _load_priced_dataset()
    frozen, splits = train_frozen_model(dataset)
    features = frozen.feature_columns
    expected = expected_frozen_model()
    best_trees = frozen.best_iteration + 1
    stopped_trees = len(frozen.model.get_booster().get_dump())
    fingerprint_ok = frozen_model_fingerprint(frozen) == expected["fingerprint"]
    print(f"train n={len(splits.train)}  validation n={len(splits.validation)}")
    print(f"frozen model: best_iteration={frozen.best_iteration} (recorded {expected['best_iteration']}), "
          f"trees built before stopping={stopped_trees}, fingerprint match={fingerprint_ok}")
    if not fingerprint_ok:
        print("WARNING: retrained model differs from the recorded frozen model (data files changed?). "
              "The curve below is for this retrained model.")

    started = time.time()
    full = train_without_early_stopping(splits, features)
    n_estimators = int(DEFAULT_PARAMS["n_estimators"])
    prefix_ok = prefix_fingerprint(full, features, best_trees) == frozen_model_fingerprint(frozen)
    print(f"no-early-stopping run: {n_estimators} trees in {time.time() - started:.0f}s, "
          f"first {best_trees} trees identical to the early-stopped model={prefix_ok}")
    if not prefix_ok:
        raise SystemExit("First trees differ between the two runs -- the curve would not describe the frozen model.")

    started = time.time()
    counts = tree_counts(n_estimators)
    curve = pd.Series({k: val_ic_at(full, splits.validation, features, k) for k in counts}, name="val_ic")
    curve.index.name = "n_trees"
    print(f"evaluated {len(counts)} tree counts in {time.time() - started:.0f}s")

    out_dir = OUT_ROOT / f"{time.strftime('%Y%m%d-%H%M%S')}_frozen_model_ic_curve"
    out_dir.mkdir(parents=True, exist_ok=True)
    curve.to_csv(out_dir / "val_ic_by_trees.csv")
    plot_curve(curve, best_trees, stopped_trees, n_estimators, out_dir / "val_ic_by_trees.png")

    peak = int(curve.idxmax())
    print(f"\nIC at chosen {best_trees} trees: {curve.loc[best_trees]:+.4f}")
    print(f"max IC on this curve: {curve.max():+.4f} at {peak} trees")
    for k in (1, 5, best_trees, 20, stopped_trees, 100, 200, 500, n_estimators):
        if k in curve.index:
            print(f"  {k:>5} trees: {curve.loc[k]:+.4f}")
    print(f"\nsaved: {out_dir / 'val_ic_by_trees.png'}")


if __name__ == "__main__":
    main()
