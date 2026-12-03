"""Workflow after Stage 1: budget allocation -> Stage 2 on each extended
subgraph -> merge."""
from graph_utils import merge_removed
from budget import allocate
from solvers import stage2_qpu, STAGE2_CLASSICAL


def run_pipeline_qpu(G, k, subgraphs, net_name, structural=True):
    """Allocate budgets, solve each extended subgraph on the QPU, and merge.

    Returns (removed, budgets).
    """
    budgets = allocate(G, subgraphs, k, structural)
    removed = []
    for idx, (sub, ki) in enumerate(zip(subgraphs, budgets)):
        if ki == 0:
            continue
        removed.extend(stage2_qpu(G, sub, ki, f'{net_name}_sub{idx+1}'))
    return merge_removed(G, removed, k), budgets


def run_pipeline_classical(G, k, subgraphs, method, structural=True):
    """Same partition, extension, and budgets, with Stage 2 replaced by degree,
    betweenness, or SA (ablation)."""
    stage2 = STAGE2_CLASSICAL[method]
    budgets = allocate(G, subgraphs, k, structural)
    removed = []
    for sub, ki in zip(subgraphs, budgets):
        if ki == 0:
            continue
        removed.extend(stage2(G, sub, ki))
    return merge_removed(G, removed, k)
