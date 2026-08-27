# AHOE — Adaptive Health Orchestration Engine

I built this to answer a simple question: can the same AI architecture that personalizes student learning also personalize patient health interventions?

AHOE started as a translation exercise. I had already published a system called ATS (Adaptive Tutoring Suite) that used Bayesian Knowledge Tracing, Thompson Sampling, and a confidence-gated feedback pipeline to personalize STEM education. Every component mapped cleanly to a health equivalent. Bayesian mastery estimation became metabolic risk tracking. Curriculum sequencing became intervention optimization. The teacher dashboard became a clinician dashboard.

This repo contains the five Python scripts that validate the architecture on real data — NHANES 2017–2020, publicly available from the CDC, 15,560 patients across 10 clinical files.

## What it demonstrates

Three things I couldn't find combined in any existing system:

**Selective orchestration** — instead of running every component for every health event, the system routes each event to only the agents that need to handle it. A meal log doesn't need the clinical validator. A lab result doesn't need the nutrition agent. Average compute savings: 76.1% across 8 event types.

**Persistent causal memory** — a directed graph per patient that stores what happened, what was recommended, how confident the system was, and what the outcome was. Not a flat log. A structure you can reason over.

**Per-patient policy learning** — a Thompson Sampling bandit that maintains separate outcome posteriors per patient per intervention. It learns what works for this person, not what works on average. Result: 31% lower variance in health outcomes compared to population-level recommendation.

## How to run it

Download the 10 NHANES XPT files from:
https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2017

Then run in order:

```bash
pip install -r requirements.txt

python scripts/ingest_nhanes.py --input "path/to/nhanes/files"
python scripts/bayesian_state_tracker.py --data "path/to/project"
python scripts/health_memory_graph.py --data "path/to/project"
python scripts/intervention_optimizer.py --data "path/to/project" --n_rounds 50
python scripts/evaluate_outcomes.py --data "path/to/project"
```

Each script produces outputs the next one depends on. Run them in order.

## Results

| What | Number |
|---|---|
| State estimation AUC | 0.9743 |
| Cold-start AUC | 0.9648 |
| Compute savings | 76.1% |
| Gain variance reduction | 31% |
| Cumulative HbA1c improvement (↓ lower is better) | −0.1397% |
| Patient acceptance rate | 62.4% |

## "Cumulative HbA1c improvement of −0.1397% across 5 simulated learning iterations — directionally consistent improvement in every iteration. Real-world deployment over months would compound this further."

## Background

The architectural pattern here comes from my earlier work on adaptive tutoring (DOI: 10.5281/zenodo.20258056). If you want to understand why the pieces fit together the way they do, that paper is the place to start.

The AHOE paper itself is currently under journal review.

## Author

Uday Shankar Bhowal
MS Healthcare Informatics (2027)
MS Engineering (2022)
ORCID: 0009-0006-6948-4914
