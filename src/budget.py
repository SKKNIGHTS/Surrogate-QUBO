"""예산 배분 — 서브그래프별 로컬 제거 예산 k_i"""
import math
import numpy as np
import networkx as nx


def allocate_budget_proportional(subgraphs, k_total):
    """균등 비례: k_i = k * |V_i| / |V|, 나머지는 소수부 큰 순서로 1씩 배분
    (12b/12c/12d/12e의 allocate_budget와 동일)"""
    n_total = sum(sg.number_of_nodes() for sg in subgraphs)
    budgets = [k_total * sg.number_of_nodes() / n_total for sg in subgraphs]
    fb = [math.floor(b) for b in budgets]
    rem = k_total - sum(fb)
    fr = sorted([(budgets[i] - fb[i], i) for i in range(len(budgets))], reverse=True)
    for j in range(rem):
        fb[fr[j][1]] += 1
    return fb


def cut_vertex_score(G, sub):
    """구조 점수 = 절점 수·3 + 경계차수 합 + 엣지수·0.1"""
    aps = set(nx.articulation_points(sub)) if sub.number_of_nodes() > 2 else set()
    boundary = sum(max(0, G.degree(v) - sub.degree(v)) for v in sub.nodes())
    return len(aps) * 3 + boundary + sub.number_of_edges() * 0.1


def allocate_budget_structural(G, subgraphs, k_total):
    """구조기반 (B): 절점·경계차수·엣지밀도 비례 (노드수 상한)"""
    scores = [cut_vertex_score(G, s) + 1e-6 for s in subgraphs]
    tot = sum(scores)
    raw = [k_total * sc / tot for sc in scores]
    fb = [min(math.floor(x), s.number_of_nodes()) for x, s in zip(raw, subgraphs)]
    rem = k_total - sum(fb)
    fr = sorted([(raw[i] - math.floor(raw[i]), i) for i in range(len(raw))], reverse=True)
    j = 0
    while rem > 0 and j < len(fr) * 3:
        idx = fr[j % len(fr)][1]
        if fb[idx] < subgraphs[idx].number_of_nodes():
            fb[idx] += 1
            rem -= 1
        j += 1
    return fb


def allocate_budgets(G, subgraphs, k):
    """논문 식 (15): sigma = 3a + b + 0.1|E_i| 비례 배분, 나머지는 소수부 순 (12f ablation 노트북)"""
    sig = []
    for Gi in subgraphs:
        Vi = set(Gi.nodes())
        a = len(list(nx.articulation_points(Gi)))
        b = sum(1 for v in Vi for u in G[v] if u not in Vi)
        sig.append(3 * a + b + 0.1 * Gi.number_of_edges())
    tot = sum(sig)
    if tot <= 0:
        sig = [1.0] * len(subgraphs)
        tot = float(len(subgraphs))

    raw = [k * s / tot for s in sig]
    ki = [min(int(np.floor(r)), Gi.number_of_nodes())
          for r, Gi in zip(raw, subgraphs)]
    rem = k - sum(ki)
    order = sorted(range(len(subgraphs)),
                   key=lambda i: -(raw[i] - np.floor(raw[i])))
    j = 0
    while rem > 0 and j < len(order) * 4:
        i = order[j % len(order)]
        if ki[i] < subgraphs[i].number_of_nodes():
            ki[i] += 1
            rem -= 1
        j += 1
    return ki


def allocate(G, subgraphs, k, structural):
    """USE_STRUCTURAL_BUDGET 토글 분기"""
    if structural:
        return allocate_budget_structural(G, subgraphs, k)
    return allocate_budget_proportional(subgraphs, k)
