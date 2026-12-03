"""Stage 2: per-subgraph solvers (QPU, and degree, betweenness, or SA for the
ablation) and the full-network hybrid solver."""
import networkx as nx
import numpy as np

from graph_utils import adjust_to_k
from qubo import build_bqm_eres, build_qubo_eres
from baselines import simulated_annealing_qubo
from decomposition import extend_subgraph

NUM_READS = 1000
CBF_THRESHOLD = 0.15

_qpu_sampler = None


def get_qpu_sampler():
    """Return EmbeddingComposite(DWaveSampler()), created once on first use."""
    global _qpu_sampler
    if _qpu_sampler is None:
        from dwave.system import DWaveSampler, EmbeddingComposite
        _qpu_sampler = EmbeddingComposite(DWaveSampler())
    return _qpu_sampler


def _extended_graph(G, sub):
    """Subgraph of G induced by sub and its one-hop neighbors."""
    _, extended = extend_subgraph(G, sub)
    return G.subgraph(extended).copy()


def _top_degree(g, ki):
    return sorted(g.nodes(), key=lambda v: g.degree(v), reverse=True)[:ki]


# ── Classical subgraph solvers (ablation) ─────────────────────────────────────
def stage2_degree(G, sub, ki):
    """Remove the ki nodes of highest degree in the extended subgraph."""
    return _top_degree(_extended_graph(G, sub), ki)


def stage2_betweenness(G, sub, ki):
    """Remove the ki nodes of highest betweenness in the extended subgraph."""
    g = _extended_graph(G, sub)
    bc = nx.betweenness_centrality(g)
    return sorted(bc, key=lambda v: bc[v], reverse=True)[:ki]


def stage2_sa(G, sub, ki, seed=42):
    """E_res QUBO of the extended subgraph solved by the swap-move SA of
    baselines.py (exactly ki nodes stay selected, 5e4 steps, T = 10 -> 1e-3)."""
    g = _extended_graph(G, sub)
    nodes = sorted(g.nodes())
    if ki >= len(nodes):
        return nodes
    Q, nodes = build_qubo_eres(g, ki)
    removed, _ = simulated_annealing_qubo(Q, nodes, ki, seed=seed)
    return adjust_to_k(g, removed, ki)


STAGE2_CLASSICAL = {
    'degree':      stage2_degree,
    'betweenness': stage2_betweenness,
    'sa':          stage2_sa,
}


# ── QPU subgraph solver ────────────────────────────────────────────────────────
def best_low_break_sample(sampleset, cbf_threshold=CBF_THRESHOLD):
    """Return the lowest-energy sample whose chain-break fraction is at most the
    threshold, or the lowest-energy sample overall if none qualifies."""
    rec = sampleset.record
    good = np.where(rec.chain_break_fraction <= cbf_threshold)[0]
    if len(good) > 0:
        best_idx = good[np.argmin(rec.energy[good])]
    else:
        best_idx = int(np.argmin(rec.energy))
    return dict(zip(sampleset.variables, rec.sample[best_idx]))


def stage2_qpu(G, sub, ki, label):
    """Solve the E_res QUBO of the extended subgraph on the QPU.

    Uses uniform torque compensation for the chain strength, an annealing time
    of 100 us, and low-chain-break sample selection. Returns ki nodes; falls
    back to degree order if the QPU call fails.
    """
    from dwave.embedding.chain_strength import uniform_torque_compensation
    if ki == 0 or sub.number_of_nodes() == 0:
        return []
    g = _extended_graph(G, sub)
    bqm = build_bqm_eres(g, ki)
    try:
        sampleset = get_qpu_sampler().sample(
            bqm, num_reads=NUM_READS, label=label,
            chain_strength=uniform_torque_compensation,
            annealing_time=100)
        best = best_low_break_sample(sampleset)
        cbf = float(sampleset.record.chain_break_fraction.mean())
        if cbf > 0.3:
            print(f"  [warning] {label} mean chain-break fraction {cbf:.2f}")
        return adjust_to_k(g, [v for v, val in best.items() if val == 1], ki)
    except Exception as e:
        print(f"    ({label} error: {e} -> degree fallback)")
        return _top_degree(g, ki)


# ── Hybrid solver (full network) ───────────────────────────────────────
def solve_hybrid(G, k, time_limit=30, label='hybrid'):
    """Solve the full-network E_res BQM with LeapHybridSampler and repair to k nodes."""
    from dwave.system import LeapHybridSampler
    bqm = build_bqm_eres(G, k)
    sampleset = LeapHybridSampler().sample(bqm, time_limit=time_limit, label=label)
    best = sampleset.first.sample
    return adjust_to_k(G, [v for v, val in best.items() if val == 1], k), bqm
