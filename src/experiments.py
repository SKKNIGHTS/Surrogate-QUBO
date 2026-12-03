"""Experiments of the paper. Each function returns a results DataFrame."""
import time
import numpy as np
import pandas as pd

from graph_utils import pairwise_connectivity, evaluate_removal, result_row
from qubo import build_qubo_eres
from baselines import (degree_centrality_cnd, betweenness_centrality_cnd,
                       simulated_annealing_qubo)
from decomposition import kl_decompose, louvain_decompose, negre_decompose
from solvers import solve_hybrid
from pipeline import run_pipeline_qpu, run_pipeline_classical

TAU = 15     # maximum subgraph size for every partitioning method
SEED = 42    # default seed (partition seed for KL and Louvain, SA seed)


def _print_pc(net_name, G, removed, elapsed):
    init_pc = pairwise_connectivity(G)
    res = evaluate_removal(G, removed)
    print(f"  [{net_name}] PC: {init_pc} -> {res['pc']}  "
          f"(reduction {(init_pc-res['pc'])/init_pc*100:.1f}%)  "
          f"n_comp={res['n_comp']} largest={res['largest_cc']}  ({elapsed:.1f}s)")


# ── Full-network baselines ──────────────────────────────────────────────────
def run_full_baselines(networks, seed=SEED, n_runs=5):
    """Degree centrality, betweenness centrality, and QUBO-SA (n_runs seeds)."""
    rows = []
    for method, fn in [('degree_centrality', degree_centrality_cnd),
                       ('betweenness_centrality', betweenness_centrality_cnd)]:
        for net_name, (G, k) in networks.items():
            t0 = time.time()
            removed = fn(G, k)
            elapsed = time.time() - t0
            _print_pc(net_name, G, removed, elapsed)
            rows.append(result_row(net_name, G, k, method, removed, elapsed))

    for net_name, (G, k) in networks.items():
        Q, nodes = build_qubo_eres(G, k)
        runs = []
        for s in range(n_runs):
            t0 = time.time()
            removed, energy = simulated_annealing_qubo(Q, nodes, k, seed=seed + s)
            runs.append(dict(pc=evaluate_removal(G, removed)['pc'], energy=energy,
                             removed=sorted(removed), elapsed=time.time() - t0))
        pcs = np.array([r['pc'] for r in runs])
        best = min(runs, key=lambda r: r['pc'])
        print(f"  [{net_name}] QUBO-SA best={pcs.min()} mean={pcs.mean():.1f} all={list(pcs)}")
        rows.append(result_row(net_name, G, k, 'qubo_sa', best['removed'],
                               sum(r['elapsed'] for r in runs),
                               n_runs=n_runs, pc_mean=round(float(pcs.mean()), 1),
                               pc_std=round(float(pcs.std(ddof=1)), 1),
                               qubo_energy=round(best['energy'], 2)))
    return pd.DataFrame(rows)


def run_full_hybrid(networks, seed=SEED, time_limit=30):
    """D-Wave hybrid solver on the full-network QUBO (seed is unused)."""
    rows = []
    for net_name, (G, k) in networks.items():
        t0 = time.time()
        removed, bqm = solve_hybrid(G, k, time_limit=time_limit, label=f'hybrid_{net_name}')
        elapsed = time.time() - t0
        _print_pc(net_name, G, removed, elapsed)
        rows.append(result_row(net_name, G, k, 'hybrid', removed, elapsed,
                               bqm_variables=bqm.num_variables))
    return pd.DataFrame(rows)


# ── Decomposition workflow on the QPU ──────────────────────────────────────
def _run_qpu(networks, method, decompose_fn):
    rows = []
    for net_name, (G, k) in networks.items():
        print(f"\n[{net_name}] n={G.number_of_nodes()}, k={k}")
        t0 = time.time()
        subgraphs = decompose_fn(G)
        removed, budgets = run_pipeline_qpu(G, k, subgraphs, net_name)
        elapsed = time.time() - t0
        print(f"  {len(subgraphs)} subgraphs  budgets: {budgets}")
        _print_pc(net_name, G, removed, elapsed)
        rows.append(result_row(net_name, G, k, method, removed, elapsed,
                               n_subgraphs=len(subgraphs)))
    return pd.DataFrame(rows)


def run_kl_qpu(networks, seed=SEED):
    """KL + QPU."""
    return _run_qpu(networks, 'kl_qpu', lambda G: kl_decompose(G, tau=TAU, seed=seed))


def run_louvain_qpu(networks, seed=SEED):
    """Louvain + QPU."""
    return _run_qpu(networks, 'louvain_qpu',
                    lambda G: louvain_decompose(G, tau=TAU, seed=seed))


def run_negre_qpu(networks, seed=SEED):
    """Negre + QPU (the partition is found by the hybrid solver; seed is unused)."""
    return _run_qpu(networks, 'negre_qpu', lambda G: negre_decompose(G, tau=TAU))


# ── Ablation: same partition, classical subgraph solvers ───────────────────────
def _run_ablation(networks, prefix, decompose_fn, methods=('degree', 'betweenness', 'sa')):
    rows = []
    for net_name, (G, k) in networks.items():
        init_pc = pairwise_connectivity(G)
        subgraphs = decompose_fn(G)
        row = {'network': net_name, 'k': k, 'initial_pc': init_pc,
               'n_subgraphs': len(subgraphs)}
        print(f"\n[{net_name}] initial PC={init_pc}  ({len(subgraphs)} subgraphs)")
        for method in methods:
            removed = run_pipeline_classical(G, k, subgraphs, method)
            res = evaluate_removal(G, removed)
            row[f'pc_{method}'] = res['pc']
            row[f'reduction_{method}'] = round(100 * (init_pc - res['pc']) / init_pc, 2)
            row[f'removed_{method}'] = str(sorted(removed))
            print(f"  {prefix}+{method:12} PC={res['pc']} "
                  f"n_comp={res['n_comp']} largest={res['largest_cc']}")
        rows.append(row)
    return pd.DataFrame(rows)


def run_kl_ablation(networks, seed=SEED):
    """KL partition with degree, betweenness, or SA as the subgraph solver."""
    return _run_ablation(networks, 'kl', lambda G: kl_decompose(G, tau=TAU, seed=seed))


def run_louvain_ablation(networks, seed=SEED):
    """Louvain partition with degree, betweenness, or SA as the subgraph solver."""
    return _run_ablation(networks, 'louvain',
                         lambda G: louvain_decompose(G, tau=TAU, seed=seed))
