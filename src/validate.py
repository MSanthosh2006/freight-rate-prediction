import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
import lightgbm as lgb
import xgboost as xgb

from features import FEATURE_COLS, build_city_lookup, build_market_lookup, engineer_features


def metrics_row(name: str, y_true: np.ndarray, y_pred: np.ndarray, clean_mask: np.ndarray) -> dict:
    return {
        "Model": name,
        "RMSE (All)": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "MAE (All)": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "MAPE % (All)": round(float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0), 2),
        "R2 (All)": round(float(r2_score(y_true, y_pred)), 4),
        "RMSE (Clean)": round(float(root_mean_squared_error(y_true[clean_mask], y_pred[clean_mask])), 2),
        "MAE (Clean)": round(float(mean_absolute_error(y_true[clean_mask], y_pred[clean_mask])), 2),
        "MAPE % (Clean)": round(float(np.mean(np.abs((y_true[clean_mask] - y_pred[clean_mask]) / y_true[clean_mask])) * 100.0), 2),
    }


def run_rolling_validation() -> None:
    train_df = pd.read_csv("data/train_test.csv")
    val_df = pd.read_csv("data/validation.csv")

    city_coords = build_city_lookup(train_df, val_df)
    daily_mkt, global_mkt, global_quote = build_market_lookup(train_df, val_df)
    feat_df = engineer_features(train_df, city_coords, daily_mkt, global_mkt, global_quote)
    feat_df["rpm"] = feat_df["posted_rate"] / feat_df["distance"]

    # Expanding-window 2-month chronological holdout splits (mirrors 2-month Nov-Dec validation horizon)
    splits = [
        ("Fold 1 (Train: Jan-Jun | Val: Jul-Aug)", "2025-07-01", "2025-09-01"),
        ("Fold 2 (Train: Jan-Aug | Val: Sep-Oct)", "2025-09-01", "2025-11-01"),
    ]

    all_results = []
    for label, val_start, val_end in splits:
        tr_mask = feat_df["date"] < val_start
        va_mask = (feat_df["date"] >= val_start) & (feat_df["date"] < val_end)

        X_tr = feat_df.loc[tr_mask, FEATURE_COLS]
        y_tr_rpm = feat_df.loc[tr_mask, "rpm"]
        X_va = feat_df.loc[va_mask, FEATURE_COLS]
        y_va = feat_df.loc[va_mask, "posted_rate"].values
        d_va = feat_df.loc[va_mask, "distance"].values
        clean_va = feat_df.loc[va_mask, "rpm"].between(0.7, 5.0).values

        # 1. Ridge Baseline (on RPM)
        med = X_tr.median()
        ridge = Ridge(alpha=10.0)
        ridge.fit(X_tr.fillna(med), y_tr_rpm)
        p_ridge = ridge.predict(X_va.fillna(med)) * d_va

        # 2. LightGBM (Huber loss on RPM)
        m_lgb = lgb.LGBMRegressor(
            objective="huber", alpha=0.15, n_estimators=1200, learning_rate=0.03,
            num_leaves=63, subsample_for_bin=50000, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbose=-1
        )
        m_lgb.fit(X_tr, y_tr_rpm)
        p_lgb = m_lgb.predict(X_va) * d_va

        # 3. XGBoost (L1 loss on RPM)
        m_xgb = xgb.XGBRegressor(
            objective="reg:absoluteerror", base_score=float(y_tr_rpm.median()),
            n_estimators=1200, learning_rate=0.03, max_depth=7,
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
        )
        m_xgb.fit(X_tr, y_tr_rpm)
        p_xgb = m_xgb.predict(X_va) * d_va

        # 4. HistGradientBoosting (L1 loss on RPM)
        m_hgb = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=600, learning_rate=0.04,
            max_leaf_nodes=63, random_state=42
        )
        m_hgb.fit(X_tr, y_tr_rpm)
        p_hgb = m_hgb.predict(X_va) * d_va

        # 5. Weighted Out-of-Time Ensemble (45% LGBM + 35% XGB + 20% HGB)
        p_ens = 0.45 * p_lgb + 0.35 * p_xgb + 0.20 * p_hgb

        print(f"\n=== {label} (n_train={tr_mask.sum():,}, n_val={va_mask.sum():,}) ===")
        fold_df = pd.DataFrame([
            metrics_row("Ridge Baseline (RPM)", y_va, p_ridge, clean_va),
            metrics_row("LightGBM (Huber RPM)", y_va, p_lgb, clean_va),
            metrics_row("XGBoost (L1 RPM)", y_va, p_xgb, clean_va),
            metrics_row("HistGradBoost (L1 RPM)", y_va, p_hgb, clean_va),
            metrics_row("Weighted Ensemble", y_va, p_ens, clean_va),
        ])
        print(fold_df.to_string(index=False))
        fold_df["Fold"] = label
        all_results.append(fold_df)

    summary = pd.concat(all_results, ignore_index=True).groupby("Model", sort=False).mean(numeric_only=True).round(2)
    print("\n=== MEAN ACROSS BOTH 2-MONTH HOLDOUT FOLDS ===")
    print(summary.to_string())


if __name__ == "__main__":
    run_rolling_validation()
