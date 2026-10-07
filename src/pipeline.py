"""2-Stage 파이프라인 — 분해(Stage 1) → 예산 배분 → 서브그래프 CND(Stage 2) → 통합"""
from graph_utils import merge_removed
from budget import allocate
from solvers import (solve_subgraph_qpu_basic, solve_subgraph_qpu,
                     STAGE2_HALO_CLASSICAL)


# ── Stage 2 실행 (halo 없음, 단순 합치기) — 12b / 12c / 12d / 12e ─────────────
def run_stage2_basic(subgraphs, budgets, solver_fn):
    """solver_fn(sg, ki) → 제거 노드. k_i=0 서브그래프는 스킵."""
    all_removed = []
    for sg, ki in zip(subgraphs, budgets):
        if ki == 0 or sg.number_of_nodes() == 0:
            continue
        all_removed.extend(solver_fn(sg, ki))
    return all_removed


def run_stage2_qpu_basic(subgraphs, budgets, label_prefix):
    """12b / 12d / 12e: 서브그래프별 QPU (고정 chain_strength)"""
    all_removed = []
    for idx, (sg, ki) in enumerate(zip(subgraphs, budgets)):
        if ki == 0 or sg.number_of_nodes() == 0:
            continue
        all_removed.extend(solve_subgraph_qpu_basic(sg, ki, f'{label_prefix}_sub{idx+1}'))
    return all_removed


# ── Stage 2 실행 (halo + 구조예산 + 통합) — 12b2 / 12d2 / 12f ─────────────────
def run_halo_pipeline_qpu(G, k, subgraphs, net_name, use_structural=True,
                          use_halo=True):
    """예산(B) → 서브그래프별 QPU(+halo C) → 중복 제거/k 보정.
    반환: (removed, budgets)"""
    budgets = allocate(G, subgraphs, k, use_structural)
    all_removed = []
    for idx, (sg, ki) in enumerate(zip(subgraphs, budgets)):
        if ki == 0:
            continue
        all_removed.extend(solve_subgraph_qpu(G, sg, ki, f'CND12f_{net_name}_sub{idx+1}',
                                              use_halo=use_halo))
    return merge_removed(G, all_removed, k), budgets


def run_halo_pipeline_classical(G, k, subgraphs, method, use_structural=True):
    """동일 분해 위에서 Stage 2만 degree / betweenness / SA로 교체 (halo 포함).
    12b2 _run_louvain_classical, 12d2 _run_modularity_classical, 12f _run_classical 통합."""
    stage2 = STAGE2_HALO_CLASSICAL[method]
    budgets = allocate(G, subgraphs, k, use_structural)
    removed = []
    for sg, ki in zip(subgraphs, budgets):
        if ki == 0:
            continue
        removed.extend(stage2(G, sg, ki))
    return merge_removed(G, removed, k)
