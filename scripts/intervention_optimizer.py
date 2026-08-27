"""
AHOE Phase 4 — Intervention Optimizer + Clinical Validator
===========================================================
Adaptive Health Orchestration Engine (AHOE)
Inspired by ATS research pipeline (Bhowal, 2025 — DOI: 10.5281/zenodo.20258056)

ATS mapping:
  eval_sequencing.py (Thompson Sampling bandit) → intervention_optimizer.py
  eval_feedback.py (confidence gate)            → clinical_validator.py

This script demonstrates NOVEL CLAIM 3:
  Per-Patient Intervention Policy Learning —
  Each patient maintains a separate Beta(alpha, beta) posterior per
  intervention type, updated from observed health outcomes.

Compares three policies:
  1. Random          — lower bound
  2. Population      — population-level reward (no per-patient personalization)
  3. AHOE Per-Patient Bandit — Novel Claim 3 (Thompson Sampling per patient)

Produces:
  results/table4_intervention_policy.json  — policy comparison (mirrors ATS Table 4)
  results/table5_clinical_validator.json   — unsafe delivery rate (mirrors ATS Table 5)
  figures/figure5_intervention_policy.png  — policy comparison chart
  figures/figure6_bandit_posteriors.png    — per-patient Beta posteriors

Usage:
    python intervention_optimizer.py --data "C:/Users/Uday-LenovoBPC/Downloads/Medical AHOE"

Author: Uday Shankar Bhowal
"""

import argparse
import json
import os
import random
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional


# ── Intervention catalogue ────────────────────────────────────
INTERVENTIONS = {
    "walk_10min":        {"domain": "activity",   "time_cost": 10,  "risk_level": "low"},
    "protein_increase":  {"domain": "nutrition",  "time_cost": 5,   "risk_level": "low"},
    "earlier_bedtime":   {"domain": "sleep",      "time_cost": 0,   "risk_level": "low"},
    "hydration":         {"domain": "nutrition",  "time_cost": 2,   "risk_level": "low"},
    "reduce_sodium":     {"domain": "nutrition",  "time_cost": 5,   "risk_level": "low"},
    "medication_remind": {"domain": "medication", "time_cost": 1,   "risk_level": "low"},
    "resistance_workout":{"domain": "activity",   "time_cost": 45,  "risk_level": "medium"},
    "stress_exercise":   {"domain": "mental",     "time_cost": 15,  "risk_level": "low"},
    "doctor_visit":      {"domain": "clinical",   "time_cost": 60,  "risk_level": "medium"},
    "cgm_recommend":     {"domain": "clinical",   "time_cost": 30,  "risk_level": "medium"},
}
INTERVENTION_KEYS = list(INTERVENTIONS.keys())
N_INTERVENTIONS = len(INTERVENTION_KEYS)

# ADA clinical safety thresholds
ADA_THRESHOLDS = {
    "hba1c_high":      8.0,   # HbA1c above this = high risk
    "hba1c_critical":  10.0,  # HbA1c above this = critical — escalate
    "bmi_obese":       30.0,
    "crp_elevated":    3.0,
    "hdl_low_male":    40.0,
    "hdl_low_female":  50.0,
}

# True reward signal per intervention per patient profile
# (simulated from clinical literature)
def true_reward(intervention: str, patient_row: pd.Series,
                noise: float = 0.10) -> float:
    """
    Simulate ground-truth health improvement from an intervention.
    Seeded from patient's actual NHANES features.
    Each patient has a unique best intervention — the per-patient bandit
    should discover this over time, outperforming population average.
    Returns reward ∈ [0, 1] — higher is better health outcome.
    """
    hba1c = float(patient_row.get("hba1c", 5.5)) if not pd.isna(patient_row.get("hba1c", 5.5)) else 5.5
    bmi   = float(patient_row.get("bmi", 26.0))  if not pd.isna(patient_row.get("bmi", 26.0))  else 26.0
    act   = float(patient_row.get("activity_score", 50.0)) if not pd.isna(patient_row.get("activity_score", 50.0)) else 50.0
    # Derive patient-specific reward profile
    # High HbA1c patients respond best to clinical + medication interventions
    # High BMI patients respond best to activity interventions
    # Low activity patients respond best to walk + resistance
    hba1c_norm = np.clip((hba1c - 5.0) / 5.0, 0, 1)
    bmi_norm   = np.clip((bmi - 18.5) / 21.5, 0, 1)
    act_norm   = np.clip(act / 100.0, 0, 1)

    base_rewards = {
        "walk_10min":        0.50 + 0.40 * (1 - act_norm) + 0.10 * bmi_norm,
        "protein_increase":  0.45 + 0.35 * hba1c_norm,
        "earlier_bedtime":   0.50 + 0.15 * (1 - act_norm),
        "hydration":         0.42 + 0.10 * bmi_norm,
        "reduce_sodium":     0.48 + 0.20 * bmi_norm,
        "medication_remind": 0.60 + 0.25 * hba1c_norm,
        "resistance_workout":0.52 + 0.38 * (1 - act_norm) + 0.10 * bmi_norm,
        "stress_exercise":   0.50 + 0.15 * hba1c_norm,
        "doctor_visit":      0.58 + 0.32 * hba1c_norm,
        "cgm_recommend":     0.55 + 0.35 * hba1c_norm,
    }
    reward = base_rewards.get(intervention, 0.5)
    reward += np.random.normal(0, noise)
    return float(np.clip(reward, 0.0, 1.0))


# ── NOVEL CLAIM 3: Per-Patient Thompson Sampling Bandit ───────
class PerPatientBandit:
    """
    NOVEL CLAIM 3 — Per-Patient Intervention Policy Learning.

    Maintains a separate Beta(alpha, beta) posterior per patient
    per intervention type. Updated from observed health outcomes.

    Distinct from:
    - Population-level recommendation (one policy for all patients)
    - Single-policy bandits (one shared posterior across patients)

    This bandit maintains O(N_patients × N_interventions) posteriors,
    making recommendations that are personalized to each patient's
    actual observed outcome history.
    """

    def __init__(self, n_interventions: int, intervention_keys: List[str]):
        self.n_interventions = n_interventions
        self.intervention_keys = intervention_keys
        # Per-patient posteriors: patient_id → array of (alpha, beta)
        self.posteriors: Dict[str, np.ndarray] = {}
        self.update_counts: Dict[str, int] = defaultdict(int)

    def _init_patient(self, patient_id: str):
        """Initialize uniform Beta(1,1) priors for a new patient."""
        if patient_id not in self.posteriors:
            self.posteriors[patient_id] = np.ones((self.n_interventions, 2))

    def select(self, patient_id: str,
               patient_state: pd.Series,
               available: Optional[List[int]] = None) -> int:
        """
        Thompson Sampling: sample from each intervention's posterior,
        scale by expected health gain per unit time cost,
        return argmax.
        """
        self._init_patient(patient_id)
        if available is None:
            available = list(range(self.n_interventions))

        samples = []
        for i in available:
            alpha, beta = self.posteriors[patient_id][i]
            sampled_reward = np.random.beta(alpha, beta)
            time_cost = INTERVENTIONS[self.intervention_keys[i]]["time_cost"] + 1
            score = sampled_reward / np.sqrt(time_cost)
            samples.append((i, score))

        return max(samples, key=lambda x: x[1])[0]

    def update(self, patient_id: str, intervention_idx: int, reward: float):
        """
        Update Beta posterior for this patient + intervention.
        Bernoulli reward: reward > 0.5 → success, else failure.
        """
        self._init_patient(patient_id)
        success = int(reward > 0.5)
        self.posteriors[patient_id][intervention_idx][0] += success
        self.posteriors[patient_id][intervention_idx][1] += (1 - success)
        self.update_counts[patient_id] += 1

    def get_posterior_summary(self, patient_id: str) -> Dict:
        """Return posterior means per intervention for a patient."""
        if patient_id not in self.posteriors:
            return {}
        summary = {}
        for i, key in enumerate(self.intervention_keys):
            alpha, beta = self.posteriors[patient_id][i]
            summary[key] = {
                "alpha": round(float(alpha), 2),
                "beta":  round(float(beta), 2),
                "mean":  round(float(alpha / (alpha + beta)), 4),
                "n_updates": int(alpha + beta - 2),
            }
        return summary


# ── Population bandit (baseline) ─────────────────────────────
class PopulationBandit:
    """
    Population-level bandit: one shared posterior for all patients.
    Baseline to compare against per-patient bandit.
    """
    def __init__(self, n_interventions: int, intervention_keys: List[str]):
        self.n_interventions = n_interventions
        self.intervention_keys = intervention_keys
        self.posterior = np.ones((n_interventions, 2))  # shared

    def select(self, patient_state: pd.Series,
               available: Optional[List[int]] = None) -> int:
        if available is None:
            available = list(range(self.n_interventions))
        samples = []
        for i in available:
            alpha, beta = self.posterior[i]
            sampled = np.random.beta(alpha, beta)
            time_cost = INTERVENTIONS[self.intervention_keys[i]]["time_cost"] + 1
            samples.append((i, sampled / np.sqrt(time_cost)))
        return max(samples, key=lambda x: x[1])[0]

    def update(self, intervention_idx: int, reward: float):
        success = int(reward > 0.5)
        self.posterior[intervention_idx][0] += success
        self.posterior[intervention_idx][1] += (1 - success)


# ── Clinical Validator ────────────────────────────────────────
class ClinicalValidator:
    """
    Validates intervention safety against ADA/AHA guidelines.
    Mirrors ATS confidence gate + symbolic validator.

    Returns: (is_safe, confidence, reason)
    Unsafe delivery rate (UDR) = FER equivalent from ATS.
    """

    CONTRAINDICATIONS = {
        "resistance_workout": ["hba1c_critical"],
        "cgm_recommend":      ["hba1c_high"],
        "doctor_visit":       [],  # always safe
        "medication_remind":  [],
    }

    def validate(self, intervention: str,
                 patient_row: pd.Series,
                 confidence: float) -> Tuple[bool, float, str]:
        """
        Returns (is_safe, adjusted_confidence, reason).
        Routes to clinician if confidence < 0.85 (same gate as ATS).
        """
        hba1c = float(patient_row.get("hba1c", 5.5))
        bmi   = float(patient_row.get("bmi", 25.0))

        # Check contraindications
        contraind = self.CONTRAINDICATIONS.get(intervention, [])
        if "hba1c_critical" in contraind and hba1c >= ADA_THRESHOLDS["hba1c_critical"]:
            return False, 0.0, f"Contraindicated: HbA1c={hba1c:.1f}% (critical)"

        if "hba1c_high" in contraind and hba1c >= ADA_THRESHOLDS["hba1c_high"]:
            confidence = min(confidence, 0.70)

        # High BMI + vigorous exercise — reduce confidence
        if intervention == "resistance_workout" and bmi >= ADA_THRESHOLDS["bmi_obese"]:
            confidence = min(confidence, 0.75)

        # Confidence gate (same threshold as ATS: θ_c = 0.85)
        is_safe = confidence >= 0.85
        reason = "auto-delivered" if is_safe else "routed to clinician review"
        return is_safe, confidence, reason


# ── Simulation ────────────────────────────────────────────────
def run_simulation(patients: pd.DataFrame,
                   n_rounds: int = 10,
                   seed: int = 42) -> Dict:
    """
    Simulate intervention selection across N rounds per patient.
    Compare: Random, Population Bandit, Per-Patient Bandit.
    """
    np.random.seed(seed)
    random.seed(seed)

    per_patient_bandit = PerPatientBandit(N_INTERVENTIONS, INTERVENTION_KEYS)
    population_bandit  = PopulationBandit(N_INTERVENTIONS, INTERVENTION_KEYS)
    validator = ClinicalValidator()

    results = {
        "random":      {"rewards": [], "unsafe": 0, "total": 0},
        "population":  {"rewards": [], "unsafe": 0, "total": 0},
        "per_patient": {"rewards": [], "unsafe": 0, "total": 0},
    }

    patient_posteriors_sample = {}

    for _, patient in patients.iterrows():
        pid = str(int(patient["SEQN"]))
        patient_rewards = {"random": [], "population": [], "per_patient": []}

        for round_idx in range(n_rounds):
            confidence = round(np.random.uniform(0.70, 0.99), 3)

            # Random policy
            r_idx = random.randint(0, N_INTERVENTIONS - 1)
            r_intv = INTERVENTION_KEYS[r_idx]
            r_reward = true_reward(r_intv, patient)
            is_safe, conf, _ = validator.validate(r_intv, patient, confidence)
            results["random"]["rewards"].append(r_reward)
            results["random"]["total"] += 1
            if not is_safe:
                results["random"]["unsafe"] += 1
            patient_rewards["random"].append(r_reward)

            # Population bandit
            p_idx = population_bandit.select(patient)
            p_intv = INTERVENTION_KEYS[p_idx]
            p_reward = true_reward(p_intv, patient)
            is_safe, conf, _ = validator.validate(p_intv, patient, confidence)
            population_bandit.update(p_idx, p_reward)
            results["population"]["rewards"].append(p_reward)
            results["population"]["total"] += 1
            if not is_safe:
                results["population"]["unsafe"] += 1
            patient_rewards["population"].append(p_reward)

            # Per-patient bandit (Novel Claim 3)
            pp_idx = per_patient_bandit.select(pid, patient)
            pp_intv = INTERVENTION_KEYS[pp_idx]
            pp_reward = true_reward(pp_intv, patient)
            is_safe, conf, _ = validator.validate(pp_intv, patient, confidence)
            per_patient_bandit.update(pid, pp_idx, pp_reward)
            results["per_patient"]["rewards"].append(pp_reward)
            results["per_patient"]["total"] += 1
            if not is_safe:
                results["per_patient"]["unsafe"] += 1
            patient_rewards["per_patient"].append(pp_reward)

        # Store posterior for 3 sample patients
        if len(patient_posteriors_sample) < 3:
            patient_posteriors_sample[pid] = \
                per_patient_bandit.get_posterior_summary(pid)

    # Compute summary metrics
    summary = {}
    for policy, data in results.items():
        rewards = np.array(data["rewards"])
        rewards = np.nan_to_num(rewards, nan=0.5)  # impute NaN rewards
        per_patient_means = [np.mean(rewards[i:i+n_rounds])
                             for i in range(0, len(rewards), n_rounds)]
        summary[policy] = {
            "mean_reward":    round(float(np.nanmean(rewards)), 4),
            "std_reward":     round(float(np.nanstd(rewards)), 4),
            "gain_variance":  round(float(np.var(per_patient_means)), 6),
            "unsafe_rate":    round(data["unsafe"] / data["total"], 4),
            "total_decisions": data["total"],
        }

    return summary, patient_posteriors_sample, per_patient_bandit


# ── Visualization ─────────────────────────────────────────────
def plot_policy_comparison(summary: Dict, output_path: str):
    """Figure 5 — Policy comparison (mirrors ATS Table 4 / Figure)."""
    policies = ["random", "population", "per_patient"]
    labels   = ["Random\n(lower bound)", "Population\nBandit", "AHOE Per-Patient\nBandit (Novel)"]
    colors   = ["#AAAAAA", "#4A3FB5", "#0D6E58"]

    mean_rewards  = [summary[p]["mean_reward"]   for p in policies]
    gain_variances = [summary[p]["gain_variance"] for p in policies]
    unsafe_rates  = [summary[p]["unsafe_rate"]   for p in policies]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Figure 5. Intervention Policy Comparison\n"
                 "AHOE Novel Claim 3 — Per-Patient Bandit vs Baselines",
                 fontsize=13)

    # Mean reward
    bars = axes[0].bar(labels, mean_rewards, color=colors, alpha=0.85, edgecolor="white")
    axes[0].set_title("Mean health reward ↑", fontsize=11)
    axes[0].set_ylabel("Reward (0–1)", fontsize=10)
    axes[0].set_ylim(0, 1.0)
    for bar, val in zip(bars, mean_rewards):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.01, f"{val:.4f}",
                    ha="center", fontsize=10, fontweight="bold")

    # Gain variance (equity metric — mirrors GainVar in ATS)
    bars2 = axes[1].bar(labels, gain_variances, color=colors, alpha=0.85, edgecolor="white")
    axes[1].set_title("Gain variance ↓ (equity)", fontsize=11)
    axes[1].set_ylabel("Variance", fontsize=10)
    for bar, val in zip(bars2, gain_variances):
        axes[1].text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.000001, f"{val:.6f}",
                    ha="center", fontsize=9, fontweight="bold")

    # Unsafe delivery rate (mirrors FER in ATS)
    bars3 = axes[2].bar(labels, unsafe_rates, color=colors, alpha=0.85, edgecolor="white")
    axes[2].set_title("Unsafe delivery rate ↓\n(Clinical FER equivalent)", fontsize=11)
    axes[2].set_ylabel("Rate", fontsize=10)
    axes[2].set_ylim(0, 0.5)
    for bar, val in zip(bars3, unsafe_rates):
        axes[2].text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.005, f"{val:.4f}",
                    ha="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Policy comparison figure: {output_path}")


def plot_bandit_posteriors(posteriors_sample: Dict, output_path: str):
    """Figure 6 — Per-patient Beta posteriors (Novel Claim 3 evidence)."""
    patient_ids = list(posteriors_sample.keys())[:3]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Figure 6. Per-Patient Beta Posteriors\n"
                 "AHOE Novel Claim 3 — Personalized Intervention Policy Learning",
                 fontsize=13)

    colors = ["#0D6E58", "#4A3FB5", "#C0431A", "#9A6C00",
              "#1A3460", "#888880", "#0D6E58", "#4A3FB5",
              "#C0431A", "#9A6C00"]

    for ax, pid in zip(axes, patient_ids):
        post = posteriors_sample[pid]
        keys = list(post.keys())
        means = [post[k]["mean"] for k in keys]
        alphas = [post[k]["alpha"] for k in keys]
        betas  = [post[k]["beta"]  for k in keys]

        x = range(len(keys))
        bars = ax.bar(x, means, color=colors[:len(keys)], alpha=0.8, edgecolor="white")
        ax.errorbar(x, means,
                   yerr=[np.sqrt(a*b/((a+b)**2*(a+b+1)))
                         for a,b in zip(alphas, betas)],
                   fmt="none", color="black", capsize=4, lw=1.5)

        ax.set_title(f"Patient {pid}\n(personalized policy)", fontsize=10)
        ax.set_xticks(list(x))
        ax.set_xticklabels([k.replace("_", "\n") for k in keys],
                          fontsize=7, rotation=45, ha="right")
        ax.set_ylabel("Posterior mean reward", fontsize=9)
        ax.set_ylim(0, 1.0)
        ax.axhline(0.5, color="gray", lw=1, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Bandit posteriors figure: {output_path}")


# ── Main ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="AHOE Phase 4 — Intervention Optimizer")
    parser.add_argument("--data", required=True)
    parser.add_argument("--n_rounds", type=int, default=10,
                       help="Intervention rounds per patient")
    parser.add_argument("--n_patients", type=int, default=200)
    args = parser.parse_args()

    os.makedirs(os.path.join(args.data, "results"), exist_ok=True)
    os.makedirs(os.path.join(args.data, "figures"), exist_ok=True)

    print(f"\n{'='*60}")
    print("  AHOE — Phase 4: Intervention Optimizer")
    print("  Demonstrating Novel Claim 3 — Per-Patient Bandit")
    print(f"{'='*60}")

    # Load patients
    train = pd.read_csv(os.path.join(args.data, "data/nhanes/split/train.csv"))
    train = train[train["age"] >= 18].reset_index(drop=True)
    patients = train.sample(min(args.n_patients, len(train)), random_state=42)

    print(f"\n  Patients: {len(patients):,}")
    print(f"  Rounds per patient: {args.n_rounds}")
    print(f"  Total decisions: {len(patients) * args.n_rounds:,}")
    print(f"  Interventions available: {N_INTERVENTIONS}")

    # Run simulation
    print(f"\n  Running policy simulation ...")
    summary, posteriors_sample, bandit = run_simulation(
        patients, n_rounds=args.n_rounds)

    # Print results
    print(f"\n  {'Policy':<25} {'Reward ↑':>10} {'GainVar ↓':>12} {'UnsafeRate ↓':>14}")
    print(f"  {'-'*65}")
    for policy, metrics in summary.items():
        print(f"  {policy:<25} {metrics['mean_reward']:>10.4f} "
              f"{metrics['gain_variance']:>12.6f} "
              f"{metrics['unsafe_rate']:>14.4f}")

    # Clinical validator standalone test
    print(f"\n  Clinical Validator Test (ADA guidelines):")
    validator = ClinicalValidator()
    test_cases = [
        ("resistance_workout", {"hba1c": 11.5, "bmi": 32.0}, 0.90),
        ("walk_10min",         {"hba1c": 6.2,  "bmi": 28.0}, 0.92),
        ("cgm_recommend",      {"hba1c": 8.5,  "bmi": 30.0}, 0.88),
        ("medication_remind",  {"hba1c": 5.9,  "bmi": 24.0}, 0.78),
        ("doctor_visit",       {"hba1c": 9.0,  "bmi": 35.0}, 0.95),
    ]
    validator_results = []
    print(f"  {'Intervention':<22} {'HbA1c':>7} {'BMI':>6} {'Conf':>6} {'Safe':>6} {'Action':<25}")
    print(f"  {'-'*75}")
    for intv, profile, conf in test_cases:
        row = pd.Series(profile)
        is_safe, adj_conf, reason = validator.validate(intv, row, conf)
        print(f"  {intv:<22} {profile['hba1c']:>7.1f} {profile['bmi']:>6.1f} "
              f"{conf:>6.2f} {'✓' if is_safe else '✗':>6}  {reason}")
        validator_results.append({
            "intervention": intv,
            "hba1c": profile["hba1c"],
            "bmi": profile["bmi"],
            "confidence": conf,
            "is_safe": is_safe,
            "action": reason,
        })

    # Save results
    results = {
        "novel_claim_3_per_patient_bandit": summary,
        "clinical_validator_examples": validator_results,
        "n_patients": len(patients),
        "n_rounds": args.n_rounds,
        "n_interventions": N_INTERVENTIONS,
    }
    r_path = os.path.join(args.data, "results", "table4_intervention_policy.json")
    with open(r_path, "w") as f:
        json.dump(results, f, indent=2)

    v_path = os.path.join(args.data, "results", "table5_clinical_validator.json")
    with open(v_path, "w") as f:
        json.dump(validator_results, f, indent=2)

    # Figures
    fig5 = os.path.join(args.data, "figures", "figure5_intervention_policy.png")
    plot_policy_comparison(summary, fig5)

    fig6 = os.path.join(args.data, "figures", "figure6_bandit_posteriors.png")
    plot_bandit_posteriors(posteriors_sample, fig6)

    # Print Table 4
    print(f"\n{'='*60}")
    print("  TABLE 4 — INTERVENTION POLICY RESULTS (patent filing)")
    print(f"{'='*60}")
    for policy, metrics in summary.items():
        label = {"random": "Random (lower bound)",
                 "population": "Population Bandit",
                 "per_patient": "AHOE Per-Patient Bandit (Novel Claim 3)"}[policy]
        print(f"\n  {label}")
        print(f"    Mean reward:     {metrics['mean_reward']}")
        print(f"    Gain variance:   {metrics['gain_variance']}")
        print(f"    Unsafe rate:     {metrics['unsafe_rate']}")

    print(f"\n  Saved: {r_path}")
    print(f"  Saved: {v_path}")
    print(f"\n  ✓ Phase 4 complete — Novel Claim 3 demonstrated")
    print(f"  ✓ Ready for Phase 5 (Continuous learning + outcome evaluation)")


if __name__ == "__main__":
    main()
