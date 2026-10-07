"""노트북별 실험 루프 (CND11 ~ CND12f). 각 함수는 결과 DataFrame을 반환."""
import time
import numpy as np
import pandas as pd

from graph_utils import (pairwise_connectivity, evaluate_removal, result_row,
                         decomposition_summary)
from qubo import build_qubo_eres
from baselines import (degree_centrality_cnd, betweenness_centrality_cnd,
                       simulated_annealing_qubo)
from budget import allocate_budget_proportional
from decomposition import (louvain_decompose, kl_decompose, quantum_decompose,
                           modularity_decompose)
from solvers import solve_degree, solve_betweenness, solve_sa, solve_hybrid
from pipeline import (run_stage2_basic, run_stage2_qpu_basic, run_halo_pipeline_qpu,
                      run_halo_pipeline_classical)

# ── 노트북별 τ (분해 상한) ──
TAU_LOUVAIN = 25      # CND12b / 12c
TAU_QDECOMP = 28      # CND12d (25와 번갈아 씀)
TAU_KL = 25           # CND12e
TAU_HALO = 15         # CND12b2 / 12d2 / 12f (halo 포함 후 QPU 임베딩 상한 ~25 이내)

# 논문 Table II 값을 낸 KL seed (고정값 — 시드 스크리닝 과정은 제외)
PAPER_KL_SEED = {
    'IEEE-57':  84,   # 311
    'IEEE-118': 6,    # 700
    'IEEE-300': 24,   # 2143
}
# 12f ablation 노트북 "최종 시드 모음"
FINAL_BEST_SEEDS = {'IEEE-14': 0, 'IEEE-30': 2, **PAPER_KL_SEED}


def _print_pc(net_name, G, removed, elapsed):
    init_pc = pairwise_connectivity(G)
    res = evaluate_removal(G, removed)
    print(f"  [{net_name}] PC: {init_pc:,} → {res['pc']:,}  "
          f"(감소 {(init_pc-res['pc'])/init_pc*100:.1f}%)  "
          f"n_comp={res['n_comp']} largest={res['largest_cc']}  ({elapsed:.1f}s)")


# ── CND11: 고전 베이스라인 ──────────────────────────────────────────────────
def run_cnd11_classical(networks, n_runs=5):
    rows = []
    for method, fn in [('degree_centrality', degree_centrality_cnd),
                       ('betweenness_centrality', betweenness_centrality_cnd)]:
        for net_name, (G, k) in networks.items():
            t0 = time.time()
            removed = fn(G, k)
            elapsed = time.time() - t0
            _print_pc(net_name, G, removed, elapsed)
            rows.append(result_row(net_name, G, k, method, removed, elapsed))

    # QUBO-SA(E_res): seed 0..n_runs-1 반복, best/mean/std 기록
    for net_name, (G, k) in networks.items():
        Q, nodes = build_qubo_eres(G, k)
        runs = []
        for s in range(n_runs):
            t0 = time.time()
            removed, energy = simulated_annealing_qubo(Q, nodes, k, seed=s)
            runs.append(dict(pc=evaluate_removal(G, removed)['pc'], energy=energy,
                             removed=sorted(removed), elapsed=time.time() - t0))
        pcs = np.array([r['pc'] for r in runs])
        best = min(runs, key=lambda r: r['pc'])
        print(f"  [{net_name}] SA best={pcs.min():,} mean={pcs.mean():.1f} all={list(pcs)}")
        rows.append(result_row(net_name, G, k, 'qubo_sa_eres', best['removed'],
                               sum(r['elapsed'] for r in runs),
                               n_runs=n_runs, pc_mean=round(float(pcs.mean()), 1),
                               pc_std=round(float(pcs.std(ddof=1)), 1),
                               qubo_energy=round(best['energy'], 2)))
    return pd.DataFrame(rows)


# ── CND12a: D-Wave Hybrid (전체 그래프) ─────────────────────────────────────
def run_cnd12a_hybrid(networks, time_limit=30):
    rows = []
    for net_name, (G, k) in networks.items():
        t0 = time.time()
        removed, bqm = solve_hybrid(G, k, time_limit=time_limit, label=f'CND12a_{net_name}')
        elapsed = time.time() - t0
        _print_pc(net_name, G, removed, elapsed)
        rows.append(result_row(net_name, G, k, 'hybrid_solver', removed, elapsed,
                               bqm_variables=bqm.num_variables))
    return pd.DataFrame(rows)


# ── 공통: 분해 → 비례 예산 → Stage 2 (halo 없음) ────────────────────────────
def _run_basic_decomp(networks, method, decompose_fn, stage2_fn):
    rows = []
    for net_name, (G, k) in networks.items():
        t0 = time.time()
        subgraphs = decompose_fn(G)
        budgets = allocate_budget_proportional(subgraphs, k)
        removed = stage2_fn(net_name, subgraphs, budgets)
        elapsed = time.time() - t0
        _print_pc(net_name, G, removed, elapsed)
        rows.append(result_row(net_name, G, k, method, removed, elapsed,
                               n_subgraphs=len(subgraphs)))
    return pd.DataFrame(rows)


# ── CND12b: Louvain → QPU ───────────────────────────────────────────────────
def run_cnd12b_louvain_qpu(networks):
    return _run_basic_decomp(
        networks, 'louvain_qpu',
        lambda G: louvain_decompose(G, tau=TAU_LOUVAIN),
        lambda net, subs, b: run_stage2_qpu_basic(subs, b, f'CND12b_{net}'))


# ── CND12c: Louvain → 고전 Stage 2 ──────────────────────────────────────────
CND12C_SOLVERS = {
    'louvain_degree':  solve_degree,
    'louvain_between': solve_betweenness,
    'louvain_sa':      solve_sa,
}


def run_cnd12c_louvain_classical(networks, solvers=CND12C_SOLVERS):
    dfs = []
    for solver_name, solver_fn in solvers.items():
        print(f"\n[Stage 2 방법: {solver_name}]")
        dfs.append(_run_basic_decomp(
            networks, solver_name,
            lambda G: louvain_decompose(G, tau=TAU_LOUVAIN),
            lambda net, subs, b, fn=solver_fn: run_stage2_basic(subs, b, fn)))
    return pd.concat(dfs, ignore_index=True)


# ── CND12d: Modularity-QUBO(Hybrid) 분해 → QPU ──────────────────────────────
def run_cnd12d_quantum_decomp_qpu(networks):
    rows = []
    for net_name, (G, k) in networks.items():
        t0 = time.time()
        G.name = net_name
        subgraphs, meta = quantum_decompose(G, tau=TAU_QDECOMP)
        budgets = allocate_budget_proportional(subgraphs, k)
        removed = run_stage2_qpu_basic(subgraphs, budgets, f'CND12d_{net_name}')
        elapsed = time.time() - t0
        _print_pc(net_name, G, removed, elapsed)
        rows.append(result_row(net_name, G, k, 'quantum_decomp_qpu', removed, elapsed,
                               n_subgraphs=len(subgraphs),
                               decomp_modularity=meta['modularity'],
                               hybrid_time_sec=round(meta['hybrid_time'], 2)))
    return pd.DataFrame(rows)


# ── CND12e: KL → QPU ────────────────────────────────────────────────────────
def run_cnd12e_kl_qpu(networks):
    return _run_basic_decomp(
        networks, 'kl_qpu',
        lambda G: kl_decompose(G, tau=TAU_KL),
        lambda net, subs, b: run_stage2_qpu_basic(subs, b, f'CND12e_{net}'))


# ── 공통: 분해 → 구조예산(B) + halo(C) → QPU — 12b2 / 12d2 / 12f ─────────────
def _run_halo_qpu(networks, method, decompose_fn, use_structural=True,
                  use_halo=True):
    rows = []
    for net_name, (G, k) in networks.items():
        print(f"\n[{net_name}] n={G.number_of_nodes()}, k={k}  "
              f"[B={use_structural} C={use_halo}]")
        t0 = time.time()
        subgraphs = decompose_fn(G)
        removed, budgets = run_halo_pipeline_qpu(
            G, k, subgraphs, net_name, use_structural, use_halo)
        elapsed = time.time() - t0
        print(f"  서브그래프 {len(subgraphs)}개  예산: {budgets}")
        _print_pc(net_name, G, removed, elapsed)
        rows.append(result_row(net_name, G, k, method, removed, elapsed,
                               n_subgraphs=len(subgraphs),
                               use_structural=use_structural, use_halo=use_halo))
    return pd.DataFrame(rows)


def _run_halo_classical_ablation(networks, prefix, decompose_fn, use_structural=True,
                                 methods=('degree', 'betweenness', 'sa')):
    """동일 분해 + halo, Stage 2: degree / betweenness / SA"""
    rows = []
    for net_name, (G, k) in networks.items():
        init_pc = pairwise_connectivity(G)
        subgraphs = decompose_fn(net_name, G)
        row = {'network': net_name, 'k': k, 'initial_pc': init_pc,
               'n_subgraphs': len(subgraphs)}
        print(f"\n[{net_name}] init_pc={init_pc:,}  (서브그래프 {len(subgraphs)}개)")
        for method in methods:
            rem = run_halo_pipeline_classical(G, k, subgraphs, method, use_structural)
            res = evaluate_removal(G, rem)
            row[f'pc_{method}'] = res['pc']
            row[f'reduction_{method}'] = round(100 * (init_pc - res['pc']) / init_pc, 2)
            row[f'removed_{method}'] = str(sorted(rem))
            print(f"  {prefix}+{method:12} PC={res['pc']:,} "
                  f"n_comp={res['n_comp']} largest={res['largest_cc']}")
        rows.append(row)
    return pd.DataFrame(rows)


# ── CND12b2: Louvain + halo → QPU (12f Stage 2 조건 통일) ────────────────────
def run_cnd12b2_louvain_halo_qpu(networks):
    return _run_halo_qpu(networks, 'louvain_halo_struct',
                         lambda G: louvain_decompose(G, tau=TAU_HALO))


def run_cnd12b2_louvain_classical_ablation(networks):
    return _run_halo_classical_ablation(
        networks, 'louvain', lambda net, G: louvain_decompose(G, tau=TAU_HALO))


# ── CND12d2: Modularity + halo → QPU ────────────────────────────────────────
def run_cnd12d2_modularity_halo_qpu(networks, mode='hybrid'):
    return _run_halo_qpu(networks, 'modularity_halo_struct',
                         lambda G: modularity_decompose(G, tau=TAU_HALO, mode=mode))


def run_cnd12d2_modularity_classical_ablation(networks, mode='hybrid'):
    return _run_halo_classical_ablation(
        networks, 'modularity',
        lambda net, G: modularity_decompose(G, tau=TAU_HALO, mode=mode))


# ── CND12f: KL + 구조예산(B) + halo(C) → QPU ────────────────────────────────
def run_cnd12f_kl_halo_qpu(networks, tau=TAU_HALO, seed=42, use_structural=True,
                           use_halo=True):
    return _run_halo_qpu(networks, 'kl_halo_struct',
                         lambda G: kl_decompose(G, tau=tau, seed=seed),
                         use_structural, use_halo)


def run_cnd12f_stage2_ablation(networks, best_seeds, tau=TAU_HALO):
    """동일 seed KL 분해 고정 → Stage 2 degree / betweenness / SA 교체"""
    return _run_halo_classical_ablation(
        networks, 'kl',
        lambda net, G: kl_decompose(G, tau=tau, seed=best_seeds.get(net, 42)))


def preview_decomposition(networks, decompose_fn):
    """분해 미리보기: 서브그래프 수 / 최대 크기 / 엣지 보존율"""
    for net_name, (G, k) in networks.items():
        s = decomposition_summary(G, decompose_fn(G))
        print(f"[{net_name}] 서브그래프 {s['n_subgraphs']}개 max={s['max_size']} "
              f"엣지보존 {s['edges_kept']}/{s['edges_orig']} ({s['edge_keep_pct']:.1f}%)")
