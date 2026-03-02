from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

# ---------- paths ----------
THIS_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = THIS_DIR.parent / "backend" / "data" / "farmalytics_dataset.csv"
CSV_PATH = Path(os.environ.get("FARMALYTICS_CSV", str(DEFAULT_CSV))).resolve()

TARGET = "yield_kg_per_hectare"
NUMERIC_FEATURES = [
    "rainfall_mm", "temperature_c", "soil_ph",
    "soil_nitrogen_index", "soil_phosphorus_index",
    "soil_potassium_index", "soil_quality_index",
    "fertilizer_kg_per_hectare", "irrigation_l_per_hectare",
    "rainfall_x_fertilizer",
]
CATEGORICALS = ["region", "district", "irrigated"]


# -------------------------- helpers --------------------------
def nk(s) -> str:
    return (
        str(s or "")
        .lower()
        .replace(" ", "")
        .replace("_", "")
        .replace("/", "")
        .replace("-", "")
        .replace("(", "")
        .replace(")", "")
    )


def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    ren = {}
    for c in df.columns:
        key = nk(c)
        if key in ("year", "yr"): ren[c] = "year"
        elif key in ("region", "state", "regiondistrictstate", "province"): ren[c] = "region"
        elif key in ("district", "dist"): ren[c] = "district"
        elif key in ("crop", "cropname"): ren[c] = "crop_name"
        elif key in ("rainfallmm", "rainfall"): ren[c] = "rainfall_mm"
        elif key in ("temperaturec", "temperature", "tempc"): ren[c] = "temperature_c"
        elif key in ("soilph", "ph"): ren[c] = "soil_ph"
        elif key in ("soilnitrogenindex", "nitrogen", "nindex"): ren[c] = "soil_nitrogen_index"
        elif key in ("soilphosphorusindex", "phosphorus", "pindex"): ren[c] = "soil_phosphorus_index"
        elif key in ("soilpotassiumindex", "potassium", "kindex"): ren[c] = "soil_potassium_index"
        elif key in ("soilqualityindex", "sqi"): ren[c] = "soil_quality_index"
        elif key in ("fertilizerkgperhectare", "fertilizerkg/ha", "fertilizer"): ren[c] = "fertilizer_kg_per_hectare"
        elif key in ("irrigated", "irrigationyes/no"): ren[c] = "irrigated"
        elif key in ("irrigationlperhectare", "irrigationl/ha", "irrigationlitreperhectare"): ren[c] = "irrigation_l_per_hectare"
        elif key in ("yieldkgperhectare", "yield(kg/ha)", "yieldperhectarekg", "cropyieldkg/hectare"): ren[c] = "yield_kg_per_hectare"
        elif key in ("yieldtonsperacre", "yield(tons/acre)"): ren[c] = "yield_tons_per_acre"
        elif key in ("rainfall×fertilizer", "rainfallxfertilizer"): ren[c] = "rainfall_x_fertilizer"
    return df.rename(columns=ren)


def first_non_null_series(df_like: pd.DataFrame) -> pd.Series:
    if df_like.shape[1] == 1: return df_like.iloc[:, 0]
    return df_like.bfill(axis=1).iloc[:, 0]


def get_target_series(df: pd.DataFrame) -> pd.Series:
    if TARGET not in df.columns:
        cands = [c for c in df.columns if nk(c) in {
            "yieldkgperhectare","yield(kg/ha)","yieldperhectarekg","cropyieldkg/hectare"}]
        if not cands: raise KeyError(f"Target column not found: {TARGET}")
        return pd.to_numeric(first_non_null_series(df[cands]), errors="coerce")
    if list(df.columns).count(TARGET) > 1:
        return pd.to_numeric(first_non_null_series(df.loc[:, df.columns == TARGET]), errors="coerce")
    return pd.to_numeric(df[TARGET], errors="coerce")


def reliability_label(r2: float) -> str:
    if r2 >= 0.70: return "high"
    if r2 >= 0.50: return "medium"
    if r2 >= 0.30: return "low"
    return "very low"


def pct_diff(a: float, b: float) -> float:
    if a == 0:
        return 0.0
    return 100.0 * (b - a) / abs(a)


def qvals(s: pd.Series) -> Tuple[float, float, float]:
    return float(s.quantile(0.25)), float(s.quantile(0.50)), float(s.quantile(0.75))


# -------------------------- data & model --------------------------
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found at: {path}")
    df = pd.read_csv(path)
    df = map_columns(df)

    if "crop_name" not in df.columns:
        crop_cols = [c for c in df.columns if nk(c).startsWith("crop")] if hasattr(str, "startsWith") else [c for c in df.columns if nk(c).startswith("crop")]
        if crop_cols:
            df["crop_name"] = (
                df[crop_cols]
                .idxmax(axis=1)
                .str.replace(r"(?i)^crop[_\-\.\s]*", "", regex=True)
                .str.replace("_", " ")
            )
    if "region" not in df.columns:
        reg_cols = [c for c in df.columns if nk(c).startswith("region")]
        if reg_cols:
            df["region"] = (
                df[reg_cols]
                .idxmax(axis=1)
                .str.replace(r"(?i)^region[_\-\.\s]*", "", regex=True)
                .str.replace("_", " ")
            )

    df[TARGET] = get_target_series(df)
    df = df.dropna(subset=["crop_name", TARGET])
    return df


def train_models(df: pd.DataFrame):
    models: Dict[str, Any] = {}
    info: Dict[str, Any] = {}

    nums = [c for c in NUMERIC_FEATURES if c in df.columns]
    cats = [c for c in CATEGORICALS if c in df.columns and c != "district"]  # avoid massive dummy explosion
    dummies = pd.get_dummies(df[cats], drop_first=True) if cats else pd.DataFrame(index=df.index)

    X_base = pd.concat([df[nums], dummies], axis=1).replace([np.inf, -np.inf], np.nan).fillna(0)
    y_all = get_target_series(df).astype(float)

    has_year = "year" in df.columns

    for crop, sub in df.groupby("crop_name"):
        if len(sub) < 8:
            continue

        X = X_base.loc[sub.index]
        y = y_all.loc[sub.index]
        feat_order = X.columns

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1, min_samples_leaf=2)
        model.fit(X_train, y_train)
        r2 = model.score(X_test, y_test)

        pi = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
        importances = sorted(
            [{"feature": f, "importance": float(pi.importances_mean[i])} for i, f in enumerate(feat_order)],
            key=lambda x: x["importance"], reverse=True
        )

        # regional forecasts (keep DataFrame to avoid warnings)
        forecasts: List[Dict[str, Any]] = []
        if "region" in sub.columns:
            for region, g in sub.groupby("region"):
                gg = g.sort_values("year") if has_year else g
                use = gg.tail(3) if len(gg) >= 3 else gg
                x_row = X_base.loc[use.index, feat_order].mean(axis=0)
                x_row = pd.to_numeric(x_row, errors="coerce").fillna(0).reindex(feat_order, fill_value=0)
                x_df  = pd.DataFrame([x_row], columns=feat_order)
                pred  = float(model.predict(x_df)[0])
                forecasts.append({"region": region, "predicted_yield_kg_per_hectare": round(pred, 1)})

        # --------------------- Expert-like Insights (quantified) ---------------------
        insights: List[Dict[str, str]] = []

        # (1) State benchmarking (top vs bottom) — FIXED to handle duplicate TARGET columns
        if "region" in sub.columns:
            cols = [c for c in sub.columns if c == TARGET]
            if cols:
                bench_df = sub.groupby("region")[cols].mean(numeric_only=True)
                # pick the first (only) target column as a Series
                if isinstance(bench_df, pd.DataFrame):
                    bench_series = bench_df.iloc[:, 0]
                else:
                    bench_series = bench_df
                bench = bench_series.sort_values(ascending=False)
                if len(bench) >= 2:
                    top_state, top_val = bench.index[0], float(bench.iloc[0])
                    bot_state, bot_val = bench.index[-1], float(bench.iloc[-1])
                    gap = pct_diff(bot_val, top_val)
                    insights.append({
                        "title": "Where to expect better yields",
                        "text": (
                            f"{top_state} averages ~{top_val:.0f} kg/ha vs {bot_state} at ~{bot_val:.0f} kg/ha "
                            f"— a gap of ~{gap:.0f}%. If conditions allow, adopt practices used in {top_state}."
                        )
                    })

        # (2) Year trend + next-year projection
        if has_year:
            gy = sub.groupby("year")[TARGET].mean().sort_index()
            if isinstance(gy, pd.DataFrame):
                gy = gy.iloc[:, 0]  # ensure Series
            if len(gy) >= 3:
                y0, y1 = gy.index[0], gy.index[-1]
                v0, v1 = float(gy.iloc[0]), float(gy.iloc[-1])
                yrs = max(1, y1 - y0)
                cagr = (v1 / v0) ** (1 / yrs) - 1 if v0 > 0 and yrs > 0 else 0.0
                slope = (v1 - v0) / yrs
                next_year = int(y1 + 1)
                next_pred = v1 + slope
                insights.append({
                    "title": "Yield trend & next season outlook",
                    "text": (
                        f"Average yield moved from ~{v0:.0f} to ~{v1:.0f} kg/ha ({cagr*100:.1f}%/yr). "
                        f"If the trend holds, next season ({next_year}) looks ~{next_pred:.0f} kg/ha. "
                        f"Reliability: {reliability_label(r2)} (R²={r2:.2f})."
                    )
                })

        # (3) Counterfactual: fertilizer Q1→Q3
        if "fertilizer_kg_per_hectare" in sub.columns:
            q1, q2, q3 = qvals(sub["fertilizer_kg_per_hectare"])
            base = X.loc[:, feat_order].median().copy()
            low, high = base.copy(), base.copy()
            if "fertilizer_kg_per_hectare" in base.index:
                low["fertilizer_kg_per_hectare"] = q1
                high["fertilizer_kg_per_hectare"] = q3
                pred_low = float(model.predict(pd.DataFrame([low], columns=feat_order))[0])
                pred_high = float(model.predict(pd.DataFrame([high], columns=feat_order))[0])
                delta = pred_high - pred_low
                pct = pct_diff(pred_low, pred_high) if pred_low > 0 else 0.0
                insights.append({
                    "title": "Fertilizer optimization (what-if)",
                    "text": (
                        f"Moving fertilizer from Q1 (~{q1:.0f} kg/ha) to Q3 (~{q3:.0f} kg/ha) "
                        f"lifts predicted yield by ~{delta:.0f} kg/ha (~{pct:.0f}%). "
                        "Split doses and align with rainfall for best response."
                    )
                })

        # (4) Counterfactual: rainfall Q1→Q3
        if "rainfall_mm" in sub.columns:
            q1, q2, q3 = qvals(sub["rainfall_mm"])
            base = X.loc[:, feat_order].median().copy()
            low, high = base.copy(), base.copy()
            if "rainfall_mm" in base.index:
                low["rainfall_mm"] = q1
                high["rainfall_mm"] = q3
                pred_low = float(model.predict(pd.DataFrame([low], columns=feat_order))[0])
                pred_high = float(model.predict(pd.DataFrame([high], columns=feat_order))[0])
                delta = pred_high - pred_low
                pct = pct_diff(pred_low, pred_high) if pred_low > 0 else 0.0
                insights.append({
                    "title": "Rainfall sensitivity",
                    "text": (
                        f"Higher in-season rainfall from ~{q1:.0f}→{q3:.0f} mm is associated with "
                        f"~{delta:.0f} kg/ha (~{pct:.0f}%) higher predicted yield. "
                        "Add supplementary irrigation when rainfall tracks below median."
                    )
                })

        # (5) Interaction: match N to moisture
        if "rainfall_x_fertilizer" in sub.columns and \
           "fertilizer_kg_per_hectare" in sub.columns and "rainfall_mm" in sub.columns:
            r_q1, r_q2, r_q3 = qvals(sub["rainfall_mm"])
            f_q1, f_q2, f_q3 = qvals(sub["fertilizer_kg_per_hectare"])
            base = X.loc[:, feat_order].median().copy()
            cases = [
                ("dry & low-N", r_q1, f_q1),
                ("dry & mid-N", r_q1, f_q3),
                ("wet & low-N", r_q3, f_q1),
                ("wet & mid-N", r_q3, f_q3),
            ]
            preds = []
            for label, r_val, f_val in cases:
                v = base.copy()
                if "rainfall_mm" in v.index: v["rainfall_mm"] = r_val
                if "fertilizer_kg_per_hectare" in v.index: v["fertilizer_kg_per_hectare"] = f_val
                if "rainfall_x_fertilizer" in v.index: v["rainfall_x_fertilizer"] = r_val * f_val
                preds.append((label, float(model.predict(pd.DataFrame([v], columns=feat_order))[0])))
            preds.sort(key=lambda t: t[1], reverse=True)
            best, worst = preds[0], preds[-1]
            gap = best[1] - worst[1]
            insights.append({
                "title": "Match N to moisture",
                "text": (
                    f"Best scenario is **{best[0]}** (~{best[1]:.0f} kg/ha) vs worst **{worst[0]}** "
                    f"(~{worst[1]:.0f} kg/ha): a gap of ~{gap:.0f} kg/ha. "
                    "Avoid heavy N in dry spells; increase rates when moisture is adequate."
                )
            })

        # summary
        y10 = float(y.quantile(0.10))
        y90 = float(y.quantile(0.90))
        n_states = sub["region"].nunique() if "region" in sub.columns else None
        rel = reliability_label(r2)
        coverage = f" across {n_states} state(s)" if n_states else ""
        summary = f"For {crop}, typical yields range ~{y10:.0f}–{y90:.0f} kg/ha{coverage}. Model reliability: {rel} (R²={r2:.2f})."

        models[crop] = model
        info[crop] = {
            "r2": round(float(r2), 3),
            "features_used": list(feat_order),
            "importances": importances[:10],
            "forecasts": sorted(forecasts, key=lambda z: z["predicted_yield_kg_per_hectare"], reverse=True)[:15],
            "summary": summary,
            "insights": insights[:5],
        }

    return models, info


# -------------------------- app --------------------------
DF = load_data(CSV_PATH)
MODELS, INFO = train_models(DF)

app = FastAPI(title="Farmalytics ML API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/healthz")
def healthz():
    return {"ok": True, "csv": str(CSV_PATH), "crops": sorted(list(INFO.keys()))}

@app.get("/insights")
def insights(crop: str):
    if not crop:
        return {"ok": False, "message": "Missing crop param."}
    lookup = {k.strip().lower(): k for k in INFO.keys()}
    key = lookup.get(crop.strip().lower())
    if not key:
        return {"ok": False, "message": f"No model for '{crop}'. Available: {sorted(list(INFO.keys()))[:20]}"}
    return {"ok": True, "crop": key, **INFO[key]}
