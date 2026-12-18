import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import lightgbm as lgb
import xgboost as xgb

from features import FEATURE_COLS, build_city_lookup, build_market_lookup, engineer_features


def train_ensemble(X_tr: pd.DataFrame, y_tr_rpm: pd.Series) -> dict:
    """Train multi-seed robust GBDT ensemble predicting normalized rate-per-mile (RPM)."""
    models = {"lgb": [], "xgb": [], "hgb": []}
    seeds = [42, 1024, 2025]

    for seed in seeds:
        m_lgb = lgb.LGBMRegressor(
            objective="huber",
            alpha=0.15,
            n_estimators=1300,
            learning_rate=0.03,
            num_leaves=63,
            subsample_for_bin=50000,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=seed,
            verbose=-1,
        )
        m_lgb.fit(X_tr, y_tr_rpm)
        models["lgb"].append(m_lgb)

        m_xgb = xgb.XGBRegressor(
            objective="reg:absoluteerror",
            base_score=float(y_tr_rpm.median()),
            n_estimators=1300,
            learning_rate=0.03,
            max_depth=7,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
        )
        m_xgb.fit(X_tr, y_tr_rpm)
        models["xgb"].append(m_xgb)

        m_hgb = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=650,
            learning_rate=0.04,
            max_leaf_nodes=63,
            random_state=seed,
        )
        m_hgb.fit(X_tr, y_tr_rpm)
        models["hgb"].append(m_hgb)

    return models


def predict_rates(models: dict, X: pd.DataFrame, distance: np.ndarray) -> np.ndarray:
    pred_lgb = np.mean([m.predict(X) for m in models["lgb"]], axis=0)
    pred_xgb = np.mean([m.predict(X) for m in models["xgb"]], axis=0)
    pred_hgb = np.mean([m.predict(X) for m in models["hgb"]], axis=0)
    rpm_pred = 0.45 * pred_lgb + 0.35 * pred_xgb + 0.20 * pred_hgb
    rates = np.maximum(rpm_pred * distance, 1.0)
    return np.round(rates, 2)


def main() -> None:
    train_df = pd.read_csv("data/train_test.csv")
    val_df = pd.read_csv("data/validation.csv")
    template_df = pd.read_csv("data/validation_predictions_template.csv")
    dec_df = pd.read_csv("data/december_chart_inputs.csv")

    city_coords = build_city_lookup(train_df, val_df)
    daily_mkt, global_mkt, global_quote = build_market_lookup(train_df, val_df)

    train_feat = engineer_features(train_df, city_coords, daily_mkt, global_mkt, global_quote)
    val_feat = engineer_features(val_df, city_coords, daily_mkt, global_mkt, global_quote)
    dec_feat = engineer_features(dec_df, city_coords, daily_mkt, global_mkt, global_quote)

    y_tr_rpm = train_feat["posted_rate"] / train_feat["distance"]
    X_tr = train_feat[FEATURE_COLS]
    X_val = val_feat[FEATURE_COLS]
    X_dec = dec_feat[FEATURE_COLS]

    print(f"Training 3-seed GBDT ensemble on {len(X_tr):,} labeled loads ({len(FEATURE_COLS)} features)...")
    models = train_ensemble(X_tr, y_tr_rpm)

    # 1. Generate validation_predictions.csv aligned strictly to template load_id order
    val_preds = predict_rates(models, X_val, val_feat["distance"].values)
    pred_map = dict(zip(val_df["load_id"], val_preds))
    submission = template_df[["load_id"]].copy()
    submission["predicted_rate"] = submission["load_id"].map(pred_map)
    submission.to_csv("validation_predictions.csv", index=False)

    # 2. Populate predicted_rate in data/december_chart_inputs.csv preserving original columns
    dec_preds = predict_rates(models, X_dec, dec_feat["distance"].values)
    dec_out = dec_df[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    dec_out["predicted_rate"] = dec_preds
    dec_out.to_csv("data/december_chart_inputs.csv", index=False)

    print("\n=== SUBMISSION INTEGRITY SUMMARY ===")
    print(f"Saved validation_predictions.csv: {len(submission):,} rows | nulls={submission['predicted_rate'].isna().sum()}")
    print(
        f"Validation predicted_rate -> min=${submission['predicted_rate'].min():.2f}, "
        f"median=${submission['predicted_rate'].median():.2f}, "
        f"mean=${submission['predicted_rate'].mean():.2f}, "
        f"max=${submission['predicted_rate'].max():.2f}"
    )
    print(
        f"December chart predicted_rate -> min=${dec_out['predicted_rate'].min():.2f}, "
        f"median=${dec_out['predicted_rate'].median():.2f}, "
        f"max=${dec_out['predicted_rate'].max():.2f}"
    )


if __name__ == "__main__":
    main()
