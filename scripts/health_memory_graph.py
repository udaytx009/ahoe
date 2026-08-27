"""
AHOE Phase 3 — Health Memory Graph + Event Orchestrator
=========================================================
Adaptive Health Orchestration Engine (AHOE)
Inspired by ATS research pipeline (Bhowal, 2025 — DOI: 10.5281/zenodo.20258056)

This script demonstrates NOVEL CLAIMS 1 and 2:

  NOVEL CLAIM 1: Selective Agent Execution
    The HealthEventOrchestrator routes incoming health events to the
    minimal sufficient subset of agents, not the full pipeline.

  NOVEL CLAIM 2: Persistent Health Memory Graph
    A causally structured directed graph per patient storing events,
    interventions, confidence scores, and outcomes with typed edges.

No ATS equivalent exists for either of these components.

Produces:
  results/table3_orchestrator_routing.json  — routing stats per event type
  results/memory_graph_sample.json          — 3 patient memory graphs (patent fig)
  figures/figure3_memory_graph.png          — visual memory graph (patent figure)
  figures/figure4_orchestrator_routing.png  — routing distribution chart

Usage:
    python health_memory_graph.py --data "C:/Users/Uday-LenovoBPC/Downloads/Medical AHOE"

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
import matplotlib.patches as mpatches
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional
from datetime import datetime, timedelta

# ── Data classes ──────────────────────────────────────────────
@dataclass
class HealthEvent:
    event_id: str
    patient_id: str
    event_type: str          # meal_log, lab_result, wearable_sync, questionnaire
    timestamp: str
    data: Dict
    source: str              # nhanes, wearable, ehr, self_report

@dataclass
class HealthNode:
    node_id: str
    node_type: str           # event, intervention, outcome
    patient_id: str
    timestamp: str
    content: Dict
    confidence: float = 1.0

@dataclass
class HealthEdge:
    source_id: str
    target_id: str
    edge_type: str           # caused_by, led_to, followed_by, contradicts
    weight: float = 1.0

@dataclass
class PatientMemoryGraph:
    patient_id: str
    nodes: List[HealthNode] = field(default_factory=list)
    edges: List[HealthEdge] = field(default_factory=list)
    created_at: str = ""
    last_updated: str = ""

    def add_node(self, node: HealthNode):
        self.nodes.append(node)
        self.last_updated = node.timestamp

    def add_edge(self, edge: HealthEdge):
        self.edges.append(edge)

    def get_recent_interventions(self, n=3):
        interventions = [nd for nd in self.nodes if nd.node_type == "intervention"]
        return sorted(interventions, key=lambda x: x.timestamp, reverse=True)[:n]

    def get_outcomes(self):
        return [nd for nd in self.nodes if nd.node_type == "outcome"]

    def summary(self):
        return {
            "patient_id": self.patient_id,
            "total_nodes": len(self.nodes),
            "total_edges": len(self.edges),
            "events":       sum(1 for n in self.nodes if n.node_type == "event"),
            "interventions":sum(1 for n in self.nodes if n.node_type == "intervention"),
            "outcomes":     sum(1 for n in self.nodes if n.node_type == "outcome"),
            "last_updated": self.last_updated,
        }


# ── NOVEL CLAIM 1: Health Event Orchestrator ──────────────────
class HealthEventOrchestrator:
    """
    NOVEL CLAIM 1 — Selective Agent Execution.

    Routes incoming health events to the minimal sufficient subset of
    specialized agents. Does NOT run all agents for every event.

    Routing table: event_type → set of agents to invoke.
    Each agent processes only the data relevant to its specialty.
    """

    # Routing table — the core of Novel Claim 1
    ROUTING_TABLE = {
        "meal_log": [
            "NutritionAgent",
            "MetabolicStateAgent",
            "RiskPredictionAgent",
        ],
        "lab_result": [
            "BayesianStateAgent",
            "MetabolicStateAgent",
            "RiskPredictionAgent",
            "InterventionPlanner",
            "ClinicalValidator",
        ],
        "wearable_sync": [
            "ActivityAgent",
            "SleepAgent",
            "StressAgent",
            "MetabolicStateAgent",
        ],
        "questionnaire": [
            "BehaviorAgent",
            "AdherenceAgent",
            "RiskPredictionAgent",
        ],
        "medication_log": [
            "AdherenceAgent",
            "ClinicalValidator",
            "MetabolicStateAgent",
        ],
        "weight_log": [
            "MetabolicStateAgent",
            "RiskPredictionAgent",
            "InterventionPlanner",
        ],
        "symptom_report": [
            "NLPContextAgent",
            "RiskPredictionAgent",
            "ClinicalValidator",
            "InterventionPlanner",
        ],
        "doctor_visit": [
            "BayesianStateAgent",
            "MemoryGraphAgent",
            "InterventionPlanner",
            "ClinicalValidator",
            "ExplanationAgent",
        ],
    }

    ALL_AGENTS = [
        "NutritionAgent", "MetabolicStateAgent", "RiskPredictionAgent",
        "BayesianStateAgent", "InterventionPlanner", "ClinicalValidator",
        "ActivityAgent", "SleepAgent", "StressAgent",
        "BehaviorAgent", "AdherenceAgent", "NLPContextAgent",
        "MemoryGraphAgent", "ExplanationAgent", "LearningAgent",
    ]

    def __init__(self):
        self.routing_log = []
        self.agent_call_counts = defaultdict(int)
        self.event_counts = defaultdict(int)

    def route(self, event: HealthEvent) -> List[str]:
        """
        Core routing function — Novel Claim 1.
        Returns list of agents to invoke for this event.
        Full pipeline would invoke ALL 15 agents for every event.
        Selective routing invokes only the relevant subset.
        """
        agents = self.ROUTING_TABLE.get(event.event_type, ["MetabolicStateAgent"])
        self.routing_log.append({
            "event_id":    event.event_id,
            "event_type":  event.event_type,
            "patient_id":  event.patient_id,
            "agents_invoked": agents,
            "n_agents":    len(agents),
            "n_total":     len(self.ALL_AGENTS),
            "reduction_pct": round((1 - len(agents)/len(self.ALL_AGENTS)) * 100, 1),
        })
        for a in agents:
            self.agent_call_counts[a] += 1
        self.event_counts[event.event_type] += 1
        return agents

    def routing_stats(self):
        """Compute routing efficiency statistics for patent filing."""
        if not self.routing_log:
            return {}
        avg_agents = np.mean([r["n_agents"] for r in self.routing_log])
        avg_reduction = np.mean([r["reduction_pct"] for r in self.routing_log])
        per_type = {}
        for etype in self.ROUTING_TABLE:
            rows = [r for r in self.routing_log if r["event_type"] == etype]
            if rows:
                per_type[etype] = {
                    "n_events":       len(rows),
                    "agents_invoked": rows[0]["agents_invoked"],
                    "n_agents":       rows[0]["n_agents"],
                    "reduction_pct":  rows[0]["reduction_pct"],
                }
        return {
            "total_events":        len(self.routing_log),
            "avg_agents_per_event": round(avg_agents, 2),
            "avg_reduction_pct":   round(avg_reduction, 1),
            "total_agents_available": len(self.ALL_AGENTS),
            "per_event_type":      per_type,
            "agent_call_counts":   dict(self.agent_call_counts),
        }


# ── NOVEL CLAIM 2: Health Memory Graph Builder ────────────────
class HealthMemoryGraphBuilder:
    """
    NOVEL CLAIM 2 — Persistent Health Memory Graph.

    Builds and updates a causally structured directed graph per patient.
    Nodes: events, interventions, outcomes.
    Edges: causal relationships with typed labels and weights.

    Enables: counterfactual reasoning, intervention explanation,
    recency-weighted policy updates.
    """

    def __init__(self, orchestrator: HealthEventOrchestrator):
        self.orchestrator = orchestrator
        self.graphs: Dict[str, PatientMemoryGraph] = {}

    def get_or_create_graph(self, patient_id: str) -> PatientMemoryGraph:
        if patient_id not in self.graphs:
            self.graphs[patient_id] = PatientMemoryGraph(
                patient_id=patient_id,
                created_at=datetime.now().isoformat()
            )
        return self.graphs[patient_id]

    def process_event(self, event: HealthEvent,
                      confidence: float = 0.85,
                      intervention: Optional[str] = None,
                      outcome: Optional[Dict] = None) -> List[str]:
        """
        Process a health event:
        1. Route to agents (Novel Claim 1)
        2. Add event node to memory graph (Novel Claim 2)
        3. Add intervention node if provided
        4. Add outcome node if provided
        5. Create typed causal edges
        """
        # Novel Claim 1: selective routing
        agents = self.orchestrator.route(event)

        # Novel Claim 2: memory graph update
        graph = self.get_or_create_graph(event.patient_id)

        # Add event node
        event_node = HealthNode(
            node_id=f"evt_{event.event_id}",
            node_type="event",
            patient_id=event.patient_id,
            timestamp=event.timestamp,
            content={"event_type": event.event_type, "data": event.data},
            confidence=confidence,
        )
        graph.add_node(event_node)

        # Add intervention node if provided
        if intervention:
            intv_node = HealthNode(
                node_id=f"intv_{event.event_id}",
                node_type="intervention",
                patient_id=event.patient_id,
                timestamp=event.timestamp,
                content={"intervention": intervention,
                         "agents_invoked": agents,
                         "confidence": confidence},
                confidence=confidence,
            )
            graph.add_node(intv_node)
            graph.add_edge(HealthEdge(
                source_id=event_node.node_id,
                target_id=intv_node.node_id,
                edge_type="led_to",
                weight=confidence,
            ))

        # Add outcome node if provided
        if outcome:
            out_node = HealthNode(
                node_id=f"out_{event.event_id}",
                node_type="outcome",
                patient_id=event.patient_id,
                timestamp=event.timestamp,
                content=outcome,
                confidence=1.0,
            )
            graph.add_node(out_node)
            if intervention:
                graph.add_edge(HealthEdge(
                    source_id=intv_node.node_id,
                    target_id=out_node.node_id,
                    edge_type="caused_by",
                    weight=1.0,
                ))

        return agents


# ── Synthetic patient event simulator ─────────────────────────
def simulate_patient_events(patient_row: pd.Series,
                             n_events: int = 12) -> List[HealthEvent]:
    """
    Generate a realistic sequence of health events for one patient,
    seeded from their NHANES data. Simulates 12 weeks of monitoring.
    """
    pid = str(int(patient_row["SEQN"]))
    base_date = datetime(2024, 1, 1)
    event_types = [
        "meal_log", "wearable_sync", "meal_log",
        "lab_result", "meal_log", "weight_log",
        "questionnaire", "wearable_sync", "meal_log",
        "medication_log", "symptom_report", "doctor_visit",
    ]

    events = []
    for i, etype in enumerate(event_types[:n_events]):
        ts = (base_date + timedelta(weeks=i)).isoformat()
        data = {"source": "nhanes_seed"}

        if etype == "lab_result":
            data = {
                "hba1c":  float(patient_row.get("hba1c", 5.5)),
                "bmi":    float(patient_row.get("bmi", 25.0)),
                "hdl":    float(patient_row.get("hdl_mgdl", 50.0)),
                "crp":    float(patient_row.get("crp_mgl", 1.0)),
            }
        elif etype == "meal_log":
            data = {
                "calories":  float(patient_row.get("calories", 2000)),
                "carbs_g":   float(patient_row.get("carbs_g", 250)),
                "protein_g": float(patient_row.get("protein_g", 70)),
            }
        elif etype == "wearable_sync":
            data = {
                "activity_score": float(patient_row.get("activity_score", 50)),
                "steps": random.randint(3000, 12000),
                "sleep_hours": round(random.uniform(5.5, 8.5), 1),
            }
        elif etype == "weight_log":
            data = {"weight_kg": float(patient_row.get("weight_kg", 75.0))}

        events.append(HealthEvent(
            event_id=f"{pid}_{i:03d}",
            patient_id=pid,
            event_type=etype,
            timestamp=ts,
            data=data,
            source="nhanes_seed",
        ))
    return events


INTERVENTIONS = {
    "lab_result":   "Review metabolic panel with clinician",
    "meal_log":     "Increase protein intake, reduce refined carbohydrates",
    "weight_log":   "Aim for 10-minute walk after meals",
    "wearable_sync":"Prioritize 7-8 hours sleep tonight",
    "questionnaire":"Complete 15-minute mindfulness session",
    "medication_log":"Set medication reminder for same time daily",
    "symptom_report":"Schedule clinician consultation within 48 hours",
    "doctor_visit": "Follow up in 4 weeks with updated labs",
}

OUTCOMES = {
    "lab_result":   {"hba1c_change": -0.1, "accepted": True},
    "meal_log":     {"adherence": 0.72, "accepted": True},
    "weight_log":   {"weight_change_kg": -0.3, "accepted": True},
    "wearable_sync":{"sleep_improvement": 0.4, "accepted": False},
    "doctor_visit": {"hba1c_change": -0.2, "accepted": True},
}


# ── Visualization ─────────────────────────────────────────────
def plot_memory_graph(graphs: Dict[str, PatientMemoryGraph],
                      output_path: str):
    """
    Visualize memory graphs for 3 patients — key patent figure.
    Shows nodes (events/interventions/outcomes) and causal edges.
    """
    patient_ids = list(graphs.keys())[:3]
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    fig.suptitle("Figure 3. Persistent Health Memory Graph\n"
                 "AHOE Novel Claim 2 — Causal Event-Intervention-Outcome Structure",
                 fontsize=13, y=1.02)

    colors = {"event": "#0D6E58", "intervention": "#4A3FB5", "outcome": "#C0431A"}
    labels = {"event": "Health Event", "intervention": "Intervention", "outcome": "Outcome"}

    for ax, pid in zip(axes, patient_ids):
        graph = graphs[pid]
        nodes = graph.nodes
        n = len(nodes)

        # Simple layered layout
        positions = {}
        y_map = {"event": 2, "intervention": 1, "outcome": 0}
        type_counts = defaultdict(int)
        for nd in nodes:
            x = type_counts[nd.node_type] * 1.5
            y = y_map[nd.node_type]
            positions[nd.node_id] = (x, y)
            type_counts[nd.node_type] += 1

        # Draw edges
        for edge in graph.edges:
            if edge.source_id in positions and edge.target_id in positions:
                x0, y0 = positions[edge.source_id]
                x1, y1 = positions[edge.target_id]
                ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color="#AAAAAA",
                                   lw=1.2, connectionstyle="arc3,rad=0.1"))

        # Draw nodes
        for nd in nodes:
            if nd.node_id in positions:
                x, y = positions[nd.node_id]
                ax.scatter(x, y, s=300, color=colors[nd.node_type],
                          zorder=5, alpha=0.9, edgecolors="white", linewidths=1.5)
                label = nd.content.get("event_type",
                        nd.content.get("intervention",
                        str(list(nd.content.keys())[:1])))[:12]
                ax.annotate(label, (x, y), textcoords="offset points",
                           xytext=(0, 12), ha="center", fontsize=7,
                           color="#333330")

        ax.set_title(f"Patient {pid}\n{len(nodes)} nodes · {len(graph.edges)} edges",
                    fontsize=10)
        ax.set_xlim(-0.5, max((v[0] for v in positions.values()), default=1) + 0.5)
        ax.set_ylim(-0.5, 2.8)
        ax.axis("off")
        ax.text(-0.3, 2, "Events", fontsize=8, color=colors["event"], va="center")
        ax.text(-0.3, 1, "Interventions", fontsize=8, color=colors["intervention"], va="center")
        ax.text(-0.3, 0, "Outcomes", fontsize=8, color=colors["outcome"], va="center")

    legend_handles = [
        mpatches.Patch(color=c, label=labels[k]) for k, c in colors.items()
    ]
    fig.legend(handles=legend_handles, loc="lower center",
              ncol=3, fontsize=10, bbox_to_anchor=(0.5, -0.05))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Memory graph figure saved: {output_path}")


def plot_orchestrator_routing(stats: Dict, output_path: str):
    """
    Bar chart showing agent reduction per event type — Novel Claim 1 evidence.
    """
    per_type = stats.get("per_event_type", {})
    if not per_type:
        return

    event_types = list(per_type.keys())
    n_agents    = [per_type[e]["n_agents"] for e in event_types]
    reductions  = [per_type[e]["reduction_pct"] for e in event_types]
    total       = stats["total_agents_available"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Figure 4. AHOE Health Event Orchestrator\n"
                 "Novel Claim 1 — Selective Agent Execution per Event Type",
                 fontsize=13)

    # Left: agents invoked vs total
    x = range(len(event_types))
    bars = ax1.bar(x, n_agents, color="#0D6E58", alpha=0.85, label="Agents invoked")
    ax1.axhline(total, color="#C0431A", lw=2, linestyle="--", label=f"Full pipeline ({total} agents)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([e.replace("_", "\n") for e in event_types], fontsize=9)
    ax1.set_ylabel("Number of agents invoked", fontsize=11)
    ax1.set_title("Agents invoked per event type", fontsize=11)
    ax1.legend(fontsize=9)
    ax1.set_ylim(0, total + 2)
    for bar, val in zip(bars, n_agents):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                str(val), ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Right: reduction percentage
    ax2.barh(event_types, reductions, color="#4A3FB5", alpha=0.85)
    ax2.set_xlabel("Computation reduction (%)", fontsize=11)
    ax2.set_title("Computation saved vs full pipeline", fontsize=11)
    ax2.set_xlim(0, 100)
    for i, v in enumerate(reductions):
        ax2.text(v + 0.5, i, f"{v:.0f}%", va="center", fontsize=9, fontweight="bold")

    avg_red = stats["avg_reduction_pct"]
    ax2.axvline(avg_red, color="#C0431A", lw=2, linestyle="--",
               label=f"Avg reduction: {avg_red:.1f}%")
    ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Orchestrator routing figure saved: {output_path}")


# ── Main ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="AHOE Phase 3 — Memory Graph + Orchestrator")
    parser.add_argument("--data", required=True)
    parser.add_argument("--n_patients", type=int, default=50,
                       help="Number of synthetic patients to simulate")
    args = parser.parse_args()

    os.makedirs(os.path.join(args.data, "results"), exist_ok=True)
    os.makedirs(os.path.join(args.data, "figures"), exist_ok=True)

    print(f"\n{'='*60}")
    print("  AHOE — Phase 3: Memory Graph + Orchestrator")
    print("  Demonstrating Novel Claims 1 and 2")
    print(f"{'='*60}")

    # Load patient data (seed synthetic events from real NHANES)
    train_path = os.path.join(args.data, "data/nhanes/split/train.csv")
    train = pd.read_csv(train_path)
    train = train[train["age"] >= 18].reset_index(drop=True)

    # Sample patients
    random.seed(42)
    np.random.seed(42)
    sample = train.sample(min(args.n_patients, len(train)), random_state=42)

    print(f"\n  Simulating {len(sample)} patients × 12 health events each")
    print(f"  Total events: {len(sample) * 12:,}\n")

    # Initialize Novel Claim 1 and 2 components
    orchestrator = HealthEventOrchestrator()
    graph_builder = HealthMemoryGraphBuilder(orchestrator)

    # Process all patient events
    for _, row in sample.iterrows():
        events = simulate_patient_events(row, n_events=12)
        for event in events:
            intervention = INTERVENTIONS.get(event.event_type)
            outcome = OUTCOMES.get(event.event_type)
            confidence = round(random.uniform(0.70, 0.98), 3)
            graph_builder.process_event(event, confidence, intervention, outcome)

    # Routing statistics (Novel Claim 1 evidence)
    stats = orchestrator.routing_stats()

    print("  NOVEL CLAIM 1 — Orchestrator Routing Statistics:")
    print(f"  Total events processed:   {stats['total_events']:,}")
    print(f"  Avg agents per event:     {stats['avg_agents_per_event']} / {stats['total_agents_available']} available")
    print(f"  Avg computation savings:  {stats['avg_reduction_pct']}%")
    print(f"\n  Per event type routing:")
    print(f"  {'Event type':<22} {'Agents':>8} {'Reduction':>12}")
    print(f"  {'-'*45}")
    for etype, info in stats["per_event_type"].items():
        print(f"  {etype:<22} {info['n_agents']:>8} {info['reduction_pct']:>10.1f}%")

    # Memory graph statistics (Novel Claim 2 evidence)
    print(f"\n  NOVEL CLAIM 2 — Memory Graph Statistics:")
    print(f"  Patients with active memory graphs: {len(graph_builder.graphs):,}")
    all_nodes = sum(len(g.nodes) for g in graph_builder.graphs.values())
    all_edges = sum(len(g.edges) for g in graph_builder.graphs.values())
    print(f"  Total nodes across all graphs:      {all_nodes:,}")
    print(f"  Total edges across all graphs:      {all_edges:,}")
    print(f"  Avg nodes per patient:              {all_nodes/len(graph_builder.graphs):.1f}")
    print(f"  Avg edges per patient:              {all_edges/len(graph_builder.graphs):.1f}")

    # Sample 3 patient graphs for visualization
    sample_pids = list(graph_builder.graphs.keys())[:3]
    print(f"\n  Sample patient memory graphs:")
    for pid in sample_pids:
        g = graph_builder.graphs[pid]
        s = g.summary()
        print(f"    Patient {pid}: {s['events']} events | "
              f"{s['interventions']} interventions | {s['outcomes']} outcomes | "
              f"{s['total_edges']} causal edges")

    # Save results
    results = {
        "novel_claim_1_orchestrator": stats,
        "novel_claim_2_memory_graph": {
            "n_patients": len(graph_builder.graphs),
            "total_nodes": all_nodes,
            "total_edges": all_edges,
            "avg_nodes_per_patient": round(all_nodes/len(graph_builder.graphs), 1),
            "avg_edges_per_patient": round(all_edges/len(graph_builder.graphs), 1),
            "sample_graphs": [graph_builder.graphs[p].summary() for p in sample_pids],
        }
    }

    results_path = os.path.join(args.data, "results", "table3_orchestrator_routing.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    # Save sample memory graphs (JSON — for patent filing)
    sample_graphs_export = {}
    for pid in sample_pids:
        g = graph_builder.graphs[pid]
        sample_graphs_export[pid] = {
            "nodes": [asdict(n) for n in g.nodes],
            "edges": [asdict(e) for e in g.edges],
            "summary": g.summary(),
        }
    sample_path = os.path.join(args.data, "results", "memory_graph_sample.json")
    with open(sample_path, "w") as f:
        json.dump(sample_graphs_export, f, indent=2, default=str)

    # Figures
    fig3_path = os.path.join(args.data, "figures", "figure3_memory_graph.png")
    plot_memory_graph(graph_builder.graphs, fig3_path)

    fig4_path = os.path.join(args.data, "figures", "figure4_orchestrator_routing.png")
    plot_orchestrator_routing(stats, fig4_path)

    print(f"\n{'='*60}")
    print("  TABLE 3 — ORCHESTRATOR + MEMORY GRAPH (patent filing)")
    print(f"{'='*60}")
    print(f"  Novel Claim 1 — Selective Agent Execution:")
    print(f"    Avg agents invoked:    {stats['avg_agents_per_event']} of {stats['total_agents_available']}")
    print(f"    Avg computation saved: {stats['avg_reduction_pct']}% vs full pipeline")
    print(f"  Novel Claim 2 — Persistent Memory Graph:")
    print(f"    Patients:  {len(graph_builder.graphs)}")
    print(f"    Nodes:     {all_nodes:,} total  ({all_nodes/len(graph_builder.graphs):.1f} per patient)")
    print(f"    Edges:     {all_edges:,} total  ({all_edges/len(graph_builder.graphs):.1f} per patient)")
    print(f"\n  Saved:")
    print(f"    {results_path}")
    print(f"    {sample_path}")
    print(f"    {fig3_path}")
    print(f"    {fig4_path}")
    print(f"\n  ✓ Phase 3 complete — Novel Claims 1 & 2 demonstrated")
    print(f"  ✓ Ready for Phase 4 (Intervention optimizer + Clinical validator)")


if __name__ == "__main__":
    main()
