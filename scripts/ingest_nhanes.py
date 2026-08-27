"""
AHOE Phase 1 — NHANES Data Ingestion
=====================================
Adaptive Health Orchestration Engine (AHOE)
Inspired by ATS research pipeline (Bhowal, 2025 — DOI: 10.5281/zenodo.20258056)

Ingests 10 NHANES 2017-March 2020 Pre-Pandemic XPT files and produces:
  - data/nhanes/merged_patients.csv   : one row per patient, all features
  - data/nhanes/stats_summary.json    : Table 1 equivalent for patent filing
  - data/nhanes/split/train.csv       : 70% temporal split
  - data/nhanes/split/val.csv         : 10%
  - data/nhanes/split/test.csv        : 20%

Usage:
    python ingest_nhanes.py --input "C:/Users/Uday-LenovoBPC/Downloads/Medical AHOE"

Author: Uday Shankar Bhowal
"""

import argparse
import json
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import pyreadstat

# ── Configuration ─────────────────────────────────────────────
FILES = {
    "demo":   "P_DEMO.xpt",    # demographics
    "bmx":    "P_BMX.xpt",     # body measurements
    "ghb":    "P_GHB.xpt",     # glycohemoglobin (HbA1c)
    "hdl":    "P_HDL.xpt",     # HDL cholesterol
    "tchol":  "P_TCHOL.xpt",   # total cholesterol
    "trigly": "P_TRIGLY.xpt",  # triglycerides + LDL
    "hscrp":  "P_HSCRP.xpt",   # C-reactive protein (inflammation)
    "paq":    "P_PAQ.xpt",     # physical activity
    "dr1tot": "P_DR1TOT.xpt",  # dietary recall day 1
    "diq":    "P_DIQ.xpt",     # diabetes questionnaire
}

# Columns we keep per file (SEQN = patient ID, kept in all)
KEEP = {
    "demo":   ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH3",
                "INDFMPIR", "DMDEDUC2", "DMDMARTZ"],
    "bmx":    ["SEQN", "BMXBMI", "BMXWT", "BMXHT", "BMXWAIST"],
    "ghb":    ["SEQN", "LBXGH"],                          # HbA1c %
    "hdl":    ["SEQN", "LBDHDD"],                         # HDL mg/dL
    "tchol":  ["SEQN", "LBXTC"],                          # Total cholesterol
    "trigly": ["SEQN", "LBXTR", "LBDLDL"],               # Triglycerides, LDL
    "hscrp":  ["SEQN", "LBXHSCRP"],                      # CRP mg/L
    "paq":    ["SEQN", "PAQ605", "PAQ620", "PAD660",
                "PAQ650", "PAD675"],                       # activity minutes
    "dr1tot": ["SEQN", "DR1TKCAL", "DR1TCARB", "DR1TTFAT",
                "DR1TPROT", "DR1TSODI", "DR1TSFAT"],      # nutrition
    "diq":    ["SEQN", "DIQ010", "DIQ050", "DIQ070"],     # diabetes status
}

RENAME = {
    # demographics
    "RIDAGEYR": "age",
    "RIAGENDR": "gender",         # 1=Male 2=Female
    "RIDRETH3": "ethnicity",
    "INDFMPIR": "poverty_ratio",
    "DMDEDUC2": "education",
    "DMDMARTZ": "marital_status",
    # body measurements
    "BMXBMI":   "bmi",
    "BMXWT":    "weight_kg",
    "BMXHT":    "height_cm",
    "BMXWAIST": "waist_cm",
    # labs
    "LBXGH":    "hba1c",
    "LBDHDD":   "hdl_mgdl",
    "LBXTC":    "total_chol",
    "LBXTR":    "triglycerides",
    "LBDLDL":   "ldl_mgdl",
    "LBXHSCRP": "crp_mgl",
    # physical activity
    "PAQ605":   "vigorous_work_activity",
    "PAQ620":   "moderate_work_activity",
    "PAD660":   "vigorous_minutes_per_day",
    "PAQ650":   "vigorous_recreational",
    "PAD675":   "moderate_rec_minutes",
    # dietary
    "DR1TKCAL": "calories",
    "DR1TCARB": "carbs_g",
    "DR1TTFAT": "fat_g",
    "DR1TPROT": "protein_g",
    "DR1TSODI": "sodium_mg",
    "DR1TSFAT": "saturated_fat_g",
    # diabetes
    "DIQ010":   "diabetes_diagnosed",  # 1=Yes 2=No 3=Borderline
    "DIQ050":   "insulin_use",
    "DIQ070":   "diabetes_pills",
}


def load_xpt(path):
    """Load SAS XPT file into DataFrame."""
    df, _ = pyreadstat.read_xport(path)
    return df


def load_all(data_dir):
    """Load and merge all 10 NHANES files on SEQN."""
    print(f"\n{'='*60}")
    print("  AHOE — NHANES Data Ingestion (Phase 1)")
    print(f"{'='*60}")
    print(f"  Source: {data_dir}\n")

    merged = None
    for key, fname in FILES.items():
        fpath = os.path.join(data_dir, fname)
        if not os.path.exists(fpath):
            print(f"  ✗ MISSING: {fname}")
            continue
        df = load_xpt(fpath)
        cols = [c for c in KEEP[key] if c in df.columns]
        df = df[cols]
        print(f"  ✓ {fname:<20} {len(df):>6} rows  {len(cols)-1} features")
        if merged is None:
            merged = df
        else:
            merged = merged.merge(df, on="SEQN", how="left")

    print(f"\n  Merged: {len(merged):,} patients, {len(merged.columns)} columns")
    return merged


def engineer_features(df):
    """Derive AHOE-specific health features."""

    # --- Metabolic risk label (hidden state proxy for Bayesian tracker) ---
    # Pre-diabetic: HbA1c 5.7-6.4 OR fasting glucose 100-125
    # Diabetic: HbA1c >= 6.5 OR diagnosed diabetic
    conditions = []
    if "hba1c" in df.columns:
        df["hba1c_risk"] = pd.cut(
            df["hba1c"],
            bins=[0, 5.6, 6.4, 100],
            labels=["normal", "prediabetic", "diabetic"]
        )
        conditions.append("hba1c")

    # BMI categories
    if "bmi" in df.columns:
        df["bmi_category"] = pd.cut(
            df["bmi"],
            bins=[0, 18.5, 25, 30, 100],
            labels=["underweight", "normal", "overweight", "obese"]
        )

    # Inflammation flag
    if "crp_mgl" in df.columns:
        df["elevated_crp"] = (df["crp_mgl"] > 3.0).astype(int)

    # Metabolic syndrome proxy (3+ risk factors)
    risk_factors = []
    if "bmi" in df.columns:
        risk_factors.append((df["bmi"] >= 30).astype(int))
    if "triglycerides" in df.columns:
        risk_factors.append((df["triglycerides"] >= 150).astype(int))
    if "hdl_mgdl" in df.columns:
        risk_factors.append((df["hdl_mgdl"] < 40).astype(int))
    if "crp_mgl" in df.columns:
        risk_factors.append((df["crp_mgl"] > 3.0).astype(int))

    if risk_factors:
        df["metabolic_risk_score"] = sum(risk_factors)
        df["metabolic_risk_binary"] = (df["metabolic_risk_score"] >= 2).astype(int)

    # Physical activity score (0-100)
    if "vigorous_minutes_per_day" in df.columns and "moderate_rec_minutes" in df.columns:
        vig = df["vigorous_minutes_per_day"].fillna(0).clip(0, 120)
        mod = df["moderate_rec_minutes"].fillna(0).clip(0, 120)
        df["activity_score"] = ((vig * 2 + mod) / 360 * 100).clip(0, 100)

    # Dietary quality index (simplified)
    if "protein_g" in df.columns and "calories" in df.columns:
        df["protein_ratio"] = (df["protein_g"] * 4 / df["calories"].replace(0, np.nan)).clip(0, 1)

    print(f"\n  Features engineered:")
    new_cols = ["hba1c_risk", "bmi_category", "elevated_crp",
                "metabolic_risk_score", "metabolic_risk_binary",
                "activity_score", "protein_ratio"]
    for c in new_cols:
        if c in df.columns:
            print(f"    ✓ {c}")

    return df


def clean(df):
    """Filter and clean the merged dataset."""
    before = len(df)

    # Keep adults only (18+)
    if "age" in df.columns:
        df = df[df["age"] >= 18]

    # Require HbA1c (primary outcome variable)
    if "hba1c" in df.columns:
        df = df[df["hba1c"].notna()]

    # Require BMI
    if "bmi" in df.columns:
        df = df[df["bmi"].notna() & (df["bmi"] > 10) & (df["bmi"] < 80)]

    after = len(df)
    print(f"\n  Cleaning: {before:,} → {after:,} patients retained")
    print(f"  Dropped:  {before - after:,} ({(before-after)/before*100:.1f}%)")

    # Rename
    df = df.rename(columns={k: v for k, v in RENAME.items() if k in df.columns})

    return df.reset_index(drop=True)


def split(df):
    """Temporal split: 70/10/20 by SEQN order (proxy for survey order)."""
    df = df.sort_values("SEQN").reset_index(drop=True)
    n = len(df)
    t1 = int(n * 0.70)
    t2 = int(n * 0.80)
    train = df.iloc[:t1]
    val   = df.iloc[t1:t2]
    test  = df.iloc[t2:]
    print(f"\n  Split: train={len(train):,}  val={len(val):,}  test={len(test):,}")
    return train, val, test


def summary_stats(df, train, val, test):
    """Generate Table 1 equivalent for patent filing."""
    stats = {
        "dataset": "NHANES 2017-March 2020 Pre-Pandemic",
        "source": "CDC National Center for Health Statistics (public domain)",
        "total_patients": len(df),
        "train_patients": len(train),
        "val_patients": len(val),
        "test_patients": len(test),
        "features": list(df.columns),
        "n_features": len(df.columns),
        "age_mean": round(df["age"].mean(), 1) if "age" in df.columns else None,
        "age_std":  round(df["age"].std(), 1)  if "age" in df.columns else None,
        "bmi_mean": round(df["bmi"].mean(), 1) if "bmi" in df.columns else None,
        "hba1c_mean": round(df["hba1c"].mean(), 2) if "hba1c" in df.columns else None,
        "metabolic_risk_pct": round(df["metabolic_risk_binary"].mean() * 100, 1) if "metabolic_risk_binary" in df.columns else None,
        "missing_pct": round(df.isnull().mean().mean() * 100, 1),
    }
    return stats


def main():
    parser = argparse.ArgumentParser(description="AHOE Phase 1 — NHANES Ingestion")
    parser.add_argument("--input", required=True, help="Folder containing NHANES XPT files")
    parser.add_argument("--output", default="data/nhanes", help="Output folder")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    os.makedirs(os.path.join(args.output, "split"), exist_ok=True)

    # Load
    df = load_all(args.input)

    # Clean
    df = clean(df)

    # Engineer features
    df = engineer_features(df)

    # Split
    train, val, test = split(df)

    # Save
    merged_path = os.path.join(args.output, "merged_patients.csv")
    df.to_csv(merged_path, index=False)
    train.to_csv(os.path.join(args.output, "split", "train.csv"), index=False)
    val.to_csv(os.path.join(args.output, "split", "val.csv"), index=False)
    test.to_csv(os.path.join(args.output, "split", "test.csv"), index=False)

    # Stats
    stats = summary_stats(df, train, val, test)
    stats_path = os.path.join(args.output, "stats_summary.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    # Print Table 1
    print(f"\n{'='*60}")
    print("  TABLE 1 — DATASET SUMMARY (for patent filing)")
    print(f"{'='*60}")
    print(f"  Dataset:          {stats['dataset']}")
    print(f"  Total patients:   {stats['total_patients']:,}")
    print(f"  Train / Val / Test: {stats['train_patients']:,} / {stats['val_patients']:,} / {stats['test_patients']:,}")
    print(f"  Features:         {stats['n_features']}")
    print(f"  Age (mean±SD):    {stats['age_mean']} ± {stats['age_std']} years")
    print(f"  BMI (mean):       {stats['bmi_mean']} kg/m²")
    print(f"  HbA1c (mean):     {stats['hba1c_mean']} %")
    print(f"  Metabolic risk:   {stats['metabolic_risk_pct']}% of cohort")
    print(f"  Missing data:     {stats['missing_pct']}% average")
    print(f"\n  Saved:")
    print(f"    {merged_path}")
    print(f"    {stats_path}")
    print(f"    data/nhanes/split/train.csv")
    print(f"    data/nhanes/split/val.csv")
    print(f"    data/nhanes/split/test.csv")
    print(f"\n  ✓ Phase 1 complete — ready for Phase 2 (Bayesian state tracker)")


if __name__ == "__main__":
    main()
