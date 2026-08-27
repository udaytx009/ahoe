"""
AHOE Phase 2 — Bayesian Health State Tracker + Fusion Gate
============================================================
Adaptive Health Orchestration Engine (AHOE)
Inspired by ATS research pipeline (Bhowal, 2025 — DOI: 10.5281/zenodo.20258056)

ATS mapping:
  BKT backbone            → Bayesian Health State Tracker
  Transformer encoder     → Clinical feature embedding (no GPU needed: sklearn)
  Fusion gate MLP         → Logistic fusion of Bayesian + embedding estimates
  eval_student_models.py  → This script

Produces:
  results/table2_state_estimation.json   — AUC, Brier, ECE per model
  results/state_predictions.csv          — Per-patient predictions
  figures/figure2_calibration.png        — Reliability diagram (mirrors ATS Fig 4)

Usage:
    python bayesian_state_tracker.py --data "C:/Users/Uday-LenovoBPC/Downloads/Medical AHOE"

Author: Uday Shankar Bhowal
"""

import argparse
import json
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_auc_score, brier_score_loss, log_loss,
    classification_report
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ── Helpers ───────────────────────────────────────────────────
def ece_score(y_true, y_prob, n_bins=10):
    """Expected Calibration Error — key metric from ATS paper."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i+1])
        if mask.sum() == 0:
            continue
        bin_acc  = y_true[mask].mean()
        bin_conf = y_prob[mask].mean()
        ece += mask.sum() / len(y_true) * abs(bin_acc - bin_conf)
    return ece


def evaluate(name, y_true, y_prob):
    """Compute AUC, Brier, ECE for a model."""
    auc   = roc_auc_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    ece   = ece_score(np.array(y_true), np.array(y_prob))
    print(f"  {name:<35} AUC={auc:.4f}  Brier={brier:.4f}  ECE={ece:.4f}")
    return {"model": name, "auc": round(auc,4),
            "brier": round(brier,4), "ece": round(ece,4)}


# ── Data loading ──────────────────────────────────────────────
def load_data(data_dir):
    train = pd.read_csv(os.path.join(data_dir, "data/nhanes/split/train.csv"))
    val   = pd.read_csv(os.path.join(data_dir, "data/nhanes/split/val.csv"))
    test  = pd.read_csv(os.path.join(data_dir, "data/nhanes/split/test.csv"))

    # Filter to adults 18+
    for df in [train, val, test]:
        pass  # age filter applied below

    train = train[train["age"] >= 18].copy()
    val   = val[val["age"] >= 18].copy()
    test  = test[test["age"] >= 18].copy()

    print(f"  Adults only — train={len(train):,}  val={len(val):,}  test={len(test):,}")
    return train, val, test


def get_target(df):
    """
    Binary metabolic risk target.
    1 = at-risk (HbA1c >= 5.7 OR metabolic_risk_binary == 1)
    0 = normal
    Mirrors ATS binary correct/incorrect label.
    """
    risk = np.zeros(len(df), dtype=int)
    if "hba1c" in df.columns:
        risk |= (df["hba1c"].fillna(0) >= 5.7).astype(int).values
    if "metabolic_risk_binary" in df.columns:
        risk |= df["metabolic_risk_binary"].fillna(0).astype(int).values
    return risk


def get_features(df, feature_cols):
    """Return scaled feature matrix, imputing missing with median."""
    X = df[feature_cols].copy()
    X = X.fillna(X.median())
    return X


# ── Feature sets ──────────────────────────────────────────────
BAYESIAN_FEATURES = [
    # Core metabolic markers — direct evidence for Bayesian update
    "hba1c", "bmi", "total_chol", "triglycerides", "hdl_mgdl",
    "crp_mgl", "metabolic_risk_score",
]

EMBEDDING_FEATURES = [
    # Lifestyle / contextual features — "semantic" layer (mirrors transformer)
    "age", "calories", "carbs_g", "fat_g", "protein_g",
    "sodium_mg", "activity_score", "protein_ratio",
    "vigorous_minutes_per_day", "moderate_rec_minutes",
    "poverty_ratio", "bmi",
]

ALL_FEATURES = list(set(BAYESIAN_FEATURES + EMBEDDING_FEATURES))


# ── Model 1: Majority baseline ────────────────────────────────
def majority_baseline(y_train, y_test):
    """Always predict the training set mean — lower bound."""
    mean_prob = y_train.mean()
    y_prob = np.full(len(y_test), mean_prob)
    return y_prob


# ── Model 2: Bayesian Health State Tracker ────────────────────
def bayesian_tracker(X_train, y_train, X_test, scaler=None):
    """
    Logistic regression on core metabolic markers.
    Analogous to BKT in ATS — uses only direct evidence (lab values).
    Calibrated probabilities represent P(metabolic risk | observations).
    """
    if scaler is None:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
    else:
        X_train = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test_s)[:, 1]
    return y_prob, scaler, model


# ── Model 3: Clinical embedding model ─────────────────────────
def embedding_model(X_train, y_train, X_test, scaler=None):
    """
    Logistic regression on lifestyle + contextual features.
    Analogous to transformer encoder in ATS — captures semantic context
    (diet quality, activity level, socioeconomic factors).
    """
    if scaler is None:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
    else:
        X_train = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, C=0.5, random_state=42)
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test_s)[:, 1]
    return y_prob, scaler, model


# ── Model 4: AHOE Hybrid Fusion ───────────────────────────────
def fusion_model(bayes_prob_train, embed_prob_train, y_train,
                 bayes_prob_test,  embed_prob_test,
                 X_train_all, X_test_all, scaler_all=None):
    """
    Fusion gate: learns optimal weight between Bayesian and embedding estimates.
    Directly mirrors ATS fusion gate:
        w = sigmoid(MLP([bayesian_p, embed_p, context_features]))
        p_new = w * bayesian_p + (1-w) * embed_p

    Implemented as logistic regression on stacked features for reproducibility
    without GPU dependency.
    """
    # Stack: [bayesian_prob, embed_prob, scaled_features]
    if scaler_all is None:
        scaler_all = StandardScaler()
        X_all_train = scaler_all.fit_transform(X_train_all)
    else:
        X_all_train = scaler_all.transform(X_train_all)
    X_all_test = scaler_all.transform(X_test_all)

    # Fusion input: gate features
    gate_train = np.column_stack([
        bayes_prob_train,
        embed_prob_train,
        X_all_train[:, :5],  # top-5 features as engagement proxy
    ])
    gate_test = np.column_stack([
        bayes_prob_test,
        embed_prob_test,
        X_all_test[:, :5],
    ])

    model = LogisticRegression(max_iter=1000, C=2.0, random_state=42)
    model.fit(gate_train, y_train)
    y_prob = model.predict_proba(gate_test)[:, 1]

    # Compute learned gate weight (interpretability)
    w_mean = float(np.mean(model.predict_proba(gate_train)[:, 1]))
    return y_prob, w_mean


# ── Cold-start evaluation ─────────────────────────────────────
def cold_start_eval(test_df, y_test, y_prob_bayes, y_prob_hybrid,
                    threshold=3):
    """
    Evaluate on patients with few observable features (cold-start).
    Analogous to ATS cold-start: students with <=5 prior interactions.
    Here: patients with <= threshold non-null lab values.
    """
    lab_cols = ["hba1c", "total_chol", "triglycerides", "hdl_mgdl", "crp_mgl"]
    available = [c for c in lab_cols if c in test_df.columns]
    n_labs = test_df[available].notna().sum(axis=1)
    cold_mask = (n_labs <= threshold).values

    n_cold = cold_mask.sum()
    if n_cold < 10:
        return None, None, n_cold

    cs_auc_bayes  = roc_auc_score(y_test[cold_mask], y_prob_bayes[cold_mask])
    cs_auc_hybrid = roc_auc_score(y_test[cold_mask], y_prob_hybrid[cold_mask])
    return round(cs_auc_bayes, 4), round(cs_auc_hybrid, 4), n_cold


# ── Calibration plot ──────────────────────────────────────────
def plot_calibration(y_test, models_probs, output_path):
    """
    Reliability diagram — mirrors Figure 4 in ATS paper.
    Shows calibration of each model: predicted probability vs actual frequency.
    """
    fig = plt.figure(figsize=(10, 6))
    gs  = gridspec.GridSpec(1, 1)
    ax  = fig.add_subplot(gs[0])

    colors = {
        "Majority Baseline":        "#AAAAAA",
        "Bayesian State Tracker":   "#0D6E58",
        "Clinical Embedding":       "#4A3FB5",
        "AHOE Hybrid Fusion":       "#C0431A",
    }

    ax.plot([0,1],[0,1], "k--", lw=1, label="Perfect calibration", alpha=0.5)

    for name, y_prob in models_probs.items():
        frac_pos, mean_pred = calibration_curve(y_test, y_prob, n_bins=10)
        ax.plot(mean_pred, frac_pos, "o-", lw=2,
                color=colors.get(name, "#555555"),
                label=name, markersize=5)

    ax.set_xlabel("Mean predicted probability", fontsize=12)
    ax.set_ylabel("Fraction of positives", fontsize=12)
    ax.set_title("Figure 2. Calibration Reliability Diagram\nAHOE Metabolic Risk State Estimation", fontsize=13)
    ax.legend(loc="upper left", fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Calibration figure saved: {output_path}")


# ── Main ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="AHOE Phase 2 — Bayesian State Tracker")
    parser.add_argument("--data", required=True, help="AHOE project folder")
    args = parser.parse_args()

    os.makedirs(os.path.join(args.data, "results"), exist_ok=True)
    os.makedirs(os.path.join(args.data, "figures"), exist_ok=True)

    print(f"\n{'='*60}")
    print("  AHOE — Phase 2: Bayesian Health State Tracker")
    print(f"{'='*60}")

    # Load data
    train, val, test = load_data(args.data)

    # Targets
    y_train = get_target(train)
    y_test  = get_target(test)

    print(f"\n  Metabolic risk prevalence:")
    print(f"    Train: {y_train.mean()*100:.1f}%")
    print(f"    Test:  {y_test.mean()*100:.1f}%")

    # Feature matrices
    bay_cols = [c for c in BAYESIAN_FEATURES  if c in train.columns]
    emb_cols = [c for c in EMBEDDING_FEATURES if c in train.columns]
    all_cols = list(set(bay_cols + emb_cols))

    X_train_bay = get_features(train, bay_cols)
    X_test_bay  = get_features(test,  bay_cols)
    X_train_emb = get_features(train, emb_cols)
    X_test_emb  = get_features(test,  emb_cols)
    X_train_all = get_features(train, all_cols)
    X_test_all  = get_features(test,  all_cols)

    print(f"\n  Evaluating models on test set (n={len(test):,}):")
    print(f"  {'Model':<35} {'AUC':>8}  {'Brier':>8}  {'ECE':>8}")
    print(f"  {'-'*60}")

    results = []

    # 1. Majority baseline
    y_prob_maj = majority_baseline(y_train, y_test)
    results.append(evaluate("Majority Baseline", y_test, y_prob_maj))

    # 2. Bayesian state tracker
    y_prob_bay, scaler_bay, mdl_bay = bayesian_tracker(
        X_train_bay.values, y_train, X_test_bay.values)
    results.append(evaluate("Bayesian State Tracker", y_test, y_prob_bay))

    # 3. Clinical embedding
    y_prob_emb, scaler_emb, mdl_emb = embedding_model(
        X_train_emb.values, y_train, X_test_emb.values)
    results.append(evaluate("Clinical Embedding", y_test, y_prob_emb))

    # Also get train probs for fusion
    y_prob_bay_train = mdl_bay.predict_proba(
        scaler_bay.transform(get_features(train, bay_cols).fillna(0).values))[:, 1]
    y_prob_emb_train = mdl_emb.predict_proba(
        scaler_emb.transform(get_features(train, emb_cols).fillna(0).values))[:, 1]

    # 4. AHOE Hybrid Fusion
    y_prob_hyb, w_mean = fusion_model(
        y_prob_bay_train, y_prob_emb_train, y_train,
        y_prob_bay, y_prob_emb,
        X_train_all.values, X_test_all.values)
    r_hyb = evaluate("AHOE Hybrid Fusion", y_test, y_prob_hyb)
    r_hyb["fusion_weight_mean"] = round(w_mean, 4)
    results.append(r_hyb)

    # Cold-start analysis
    print(f"\n  Cold-start analysis (patients with <=3 lab values):")
    cs_bay, cs_hyb, n_cold = cold_start_eval(
        test, y_test, y_prob_bay, y_prob_hyb)
    if cs_bay:
        print(f"    Cold-start patients: {n_cold:,} ({n_cold/len(test)*100:.1f}% of test)")
        print(f"    Bayesian cold-start AUC:  {cs_bay}")
        print(f"    AHOE Hybrid cold-start AUC: {cs_hyb}")
        print(f"    Cold-start improvement: +{round(cs_hyb-cs_bay,4)}")
        for r in results:
            if r["model"] == "Bayesian State Tracker":
                r["cold_start_auc"] = cs_bay
            if r["model"] == "AHOE Hybrid Fusion":
                r["cold_start_auc"] = cs_hyb

    # Save results
    results_path = os.path.join(args.data, "results", "table2_state_estimation.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    # Save predictions
    pred_df = test[["SEQN", "age", "bmi", "hba1c"]].copy() if "hba1c" in test.columns else test[["SEQN"]].copy()
    pred_df["y_true"]         = y_test
    pred_df["p_majority"]     = y_prob_maj
    pred_df["p_bayesian"]     = y_prob_bay
    pred_df["p_embedding"]    = y_prob_emb
    pred_df["p_hybrid"]       = y_prob_hyb
    pred_path = os.path.join(args.data, "results", "state_predictions.csv")
    pred_df.to_csv(pred_path, index=False)

    # Calibration figure
    fig_path = os.path.join(args.data, "figures", "figure2_calibration.png")
    plot_calibration(y_test, {
        "Majority Baseline":      y_prob_maj,
        "Bayesian State Tracker": y_prob_bay,
        "Clinical Embedding":     y_prob_emb,
        "AHOE Hybrid Fusion":     y_prob_hyb,
    }, fig_path)

    # Print Table 2
    print(f"\n{'='*60}")
    print("  TABLE 2 — STATE ESTIMATION RESULTS (for patent filing)")
    print(f"{'='*60}")
    print(f"  {'Model':<35} {'AUC':>6}  {'Brier':>7}  {'ECE':>7}  {'CS-AUC':>8}")
    print(f"  {'-'*65}")
    for r in results:
        cs = r.get("cold_start_auc", "N/A")
        print(f"  {r['model']:<35} {r['auc']:>6.4f}  {r['brier']:>7.4f}  {r['ece']:>7.4f}  {str(cs):>8}")

    print(f"\n  Saved:")
    print(f"    {results_path}")
    print(f"    {pred_path}")
    print(f"    {fig_path}")
    print(f"\n  ✓ Phase 2 complete — ready for Phase 3 (Memory graph + Orchestrator)")


if __name__ == "__main__":
    main()
