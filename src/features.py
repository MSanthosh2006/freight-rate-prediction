from datetime import date
import numpy as np
import pandas as pd


def build_city_lookup(train_df: pd.DataFrame, val_df: pd.DataFrame) -> pd.DataFrame:
    """Extract canonical (lat, lon) coordinates for every city across train and validation."""
    frames = []
    for df in (train_df, val_df):
        if {"pickup", "pickup_lat", "pickup_lon"}.issubset(df.columns):
            frames.append(
                df[["pickup", "pickup_lat", "pickup_lon"]].rename(
                    columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
                )
            )
        if {"delivery", "delivery_lat", "delivery_lon"}.issubset(df.columns):
            frames.append(
                df[["delivery", "delivery_lat", "delivery_lon"]].rename(
                    columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
                )
            )
    return pd.concat(frames, ignore_index=True).drop_duplicates("city").set_index("city")


def build_market_lookup(train_df: pd.DataFrame, val_df: pd.DataFrame) -> tuple[pd.Series, float, float]:
    """Compute daily median market_index and global fallback medians."""
    combined = pd.concat(
        [train_df[["date", "market_index"]], val_df[["date", "market_index"]]],
        ignore_index=True,
    )
    daily_mkt = combined.groupby("date")["market_index"].median()
    global_mkt = float(train_df["market_index"].median())
    global_quote = float(train_df["quote_signal"].median())
    return daily_mkt, global_mkt, global_quote


def engineer_features(
    df: pd.DataFrame,
    city_coords: pd.DataFrame,
    daily_mkt: pd.Series,
    global_mkt: float,
    global_quote: float,
) -> pd.DataFrame:
    """Clean data-quality anomalies and engineer spatial, temporal, and domain features."""
    out = df.copy()

    # 1. Weight cleaning: fix sign-flipped negative weights and retain missingness indicators
    out["weight_missing"] = out["weight"].isna().astype(int)
    out["weight_was_neg"] = (out["weight"] < 0).astype(int)
    out["weight_clean"] = out["weight"].abs()

    # 2. Populate city coordinates when absent (e.g., december_chart_inputs.csv)
    if "pickup_lat" not in out.columns:
        out["pickup_lat"] = out["pickup"].map(city_coords["lat"])
        out["pickup_lon"] = out["pickup"].map(city_coords["lon"])
    if "delivery_lat" not in out.columns:
        out["delivery_lat"] = out["delivery"].map(city_coords["lat"])
        out["delivery_lon"] = out["delivery"].map(city_coords["lon"])

    # 3. Impute market_index using same-day market median; impute quote_signal with median if absent
    if "market_index" not in out.columns:
        out["market_index"] = np.nan
    out["market_missing"] = out["market_index"].isna().astype(int)
    out["market_index_clean"] = (
        out["market_index"].fillna(out["date"].map(daily_mkt)).fillna(global_mkt)
    )

    if "quote_signal" not in out.columns:
        out["quote_signal"] = global_quote
    out["quote_signal_clean"] = out["quote_signal"].fillna(global_quote)

    # 4. Geospatial & routing geometry (generalizes to unseen cities in validation)
    r = np.radians
    dlat = r(out["delivery_lat"] - out["pickup_lat"])
    dlon = r(out["delivery_lon"] - out["pickup_lon"])
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(r(out["pickup_lat"])) * np.cos(r(out["delivery_lat"])) * np.sin(dlon / 2.0) ** 2
    )
    out["hav_mi"] = 3958.8 * 2.0 * np.arcsin(np.sqrt(a))
    out["dist_ratio"] = out["distance"] / np.maximum(out["hav_mi"], 1.0)
    out["log_distance"] = np.log1p(out["distance"])
    out["inv_distance"] = 1.0 / np.maximum(out["distance"], 1.0)
    out["sqrt_distance"] = np.sqrt(out["distance"])
    out["delta_lat"] = out["delivery_lat"] - out["pickup_lat"]
    out["delta_lon"] = out["delivery_lon"] - out["pickup_lon"]
    out["abs_delta_lat"] = out["delta_lat"].abs()
    out["abs_delta_lon"] = out["delta_lon"].abs()
    out["bearing"] = np.arctan2(dlon, dlat)
    out["mid_lat"] = 0.5 * (out["pickup_lat"] + out["delivery_lat"])
    out["mid_lon"] = 0.5 * (out["pickup_lon"] + out["delivery_lon"])

    # 5. Periodic calendar harmonics (no raw monotonic doy so Nov-Dec wraps smoothly)
    parsed_dates = [date.fromisoformat(str(d)[:10]) for d in out["date"]]
    dow = np.array([d.weekday() for d in parsed_dates])
    dom = np.array([d.day for d in parsed_dates])
    doy = np.array([d.timetuple().tm_yday for d in parsed_dates])

    out["dow"] = dow
    out["dom"] = dom
    out["is_weekend"] = (dow >= 5).astype(int)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.0)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.0)
    out["doy_sin2"] = np.sin(4.0 * np.pi * doy / 365.0)
    out["doy_cos2"] = np.cos(4.0 * np.pi * doy / 365.0)

    # 6. Equipment indicators & domain interaction terms
    for eq in ["Dry Van", "Reefer", "Flatbed"]:
        out[f"eq_{eq.lower().replace(' ', '_')}"] = (out["equipment"] == eq).astype(int)

    out["market_x_quote"] = out["market_index_clean"] * out["quote_signal_clean"]
    out["market_x_weight"] = out["market_index_clean"] * out["weight_clean"]
    out["quote_x_weight"] = out["quote_signal_clean"] * out["weight_clean"]
    out["inv_dist_x_mkt"] = out["inv_distance"] * out["market_index_clean"]
    out["inv_dist_x_quote"] = out["inv_distance"] * out["quote_signal_clean"]
    out["eq_reefer_x_mkt"] = out["eq_reefer"] * out["market_index_clean"]
    out["eq_flatbed_x_mkt"] = out["eq_flatbed"] * out["market_index_clean"]

    return out


FEATURE_COLS = [
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "mid_lat", "mid_lon", "delta_lat", "delta_lon", "abs_delta_lat", "abs_delta_lon", "bearing",
    "distance", "hav_mi", "dist_ratio", "log_distance", "inv_distance", "sqrt_distance",
    "weight_clean", "weight_missing", "weight_was_neg",
    "market_index_clean", "market_missing", "quote_signal_clean",
    "dow", "dom", "is_weekend", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "doy_sin2", "doy_cos2",
    "eq_dry_van", "eq_reefer", "eq_flatbed",
    "market_x_quote", "market_x_weight", "quote_x_weight",
    "inv_dist_x_mkt", "inv_dist_x_quote", "eq_reefer_x_mkt", "eq_flatbed_x_mkt",
]
