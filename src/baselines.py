"""CND11 — 전체 그래프 대상 고전 베이스라인 (Degree / Betweenness / QUBO-SA(E_res))"""
import math
import random
import numpy as np
import networkx as nx


def degree_centrality_cnd(G, k):
    """연결된 엣지 수가 많은 노드 k개 제거"""
    scores = dict(G.degree())
    return sorted(scores, key=scores.get, reverse=True)[:k]


def betweenness_centrality_cnd(G, k):
    """최단 경로를 많이 통과하는 노드 k개 제거  O(VE)"""
    scores = nx.betweenness_centrality(G)
    return sorted(scores, key=scores.get, reverse=True)[:k]


def simulated_annealing_qubo(Q, nodes, k,
                             T_start=10.0, T_end=0.001,
                             n_steps=50_000, seed=42):
    """QUBO 행렬을 SA로 풀기. swap 이웃으로 k개 노드 제거 제약 만족 보장."""
    rng = random.Random(seed)
    n = len(nodes)

    # 초기해: 무작위로 k개 선택
    x = [0] * n
    for i in rng.sample(range(n), k):
        x[i] = 1

    def energy(x):
        xv = np.array(x, dtype=float)
        return float(xv @ Q @ xv)

    def flip_swap(x):
        """x_i=1인 노드와 x_j=0인 노드를 swap → k 불변"""
        ones = [i for i in range(n) if x[i] == 1]
        zeros = [i for i in range(n) if x[i] == 0]
        i = rng.choice(ones)
        j = rng.choice(zeros)
        x_new = x.copy()
        x_new[i], x_new[j] = 0, 1
        return x_new

    cur_e = energy(x)
    best_x, best_e = x.copy(), cur_e
    T = T_start
    alpha = (T_end / T_start) ** (1 / n_steps)

    for _ in range(n_steps):
        x_new = flip_swap(x)
        new_e = energy(x_new)
        delta = new_e - cur_e
        if delta < 0 or rng.random() < math.exp(-delta / T):
            x = x_new
            cur_e = new_e
            if cur_e < best_e:
                best_e, best_x = cur_e, x.copy()
        T *= alpha

    removed = [nodes[i] for i in range(n) if best_x[i] == 1]
    return removed, best_e
