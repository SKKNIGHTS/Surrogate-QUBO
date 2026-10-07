"""QUBO / BQM 정식화 — E_res (CND 목적함수), Newman-Girvan Modularity (분해용)"""
import numpy as np
import networkx as nx


def build_qubo_eres(G, k):
    """E_res 기반 QUBO 행렬 구성 (numpy, CND11 SA용)

    Q(x) = λ(Σx_i - k)^2 + Σ_{(u,v)∈E}(1-x_u)(1-x_v),  λ = max(2, k/2) * d_max
    """
    nodes = sorted(G.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    d_max = max(dict(G.degree()).values())
    lam = max(2, k / 2) * d_max

    Q = np.zeros((n, n))

    # 패널티항: λ(Σx_i - k)^2 → 대각 λ(1-2k), 교차 2λ
    for i in range(n):
        Q[i, i] += lam * (1 - 2 * k)
    for i in range(n):
        for j in range(i + 1, n):
            Q[i, j] += 2 * lam

    # 목적항: Σ(1-x_u)(1-x_v) → 상수 |E| 제외, -x_u -x_v + x_u x_v
    for u, v in G.edges():
        iu, iv = idx[u], idx[v]
        Q[iu, iu] -= 1
        Q[iv, iv] -= 1
        i_, j_ = min(iu, iv), max(iu, iv)
        Q[i_, j_] += 1

    return Q, nodes


def build_bqm_eres(G, k, candidate_nodes=None):
    """E_res BQM (dimod). candidate_nodes 지정 시 그 노드들만 변수화(halo 지원)."""
    import dimod
    nodes = sorted(candidate_nodes) if candidate_nodes is not None else sorted(G.nodes())
    nodeset = set(nodes)
    d_max = max(dict(G.degree()).values()) if G.number_of_edges() > 0 else 1
    lam = max(2, k / 2) * d_max
    bqm = dimod.BinaryQuadraticModel(vartype='BINARY')

    # 패널티항 λ(Σx_i - k)^2
    for v in nodes:
        bqm.add_variable(v, lam * (1 - 2 * k))
    for i, u in enumerate(nodes):
        for v in nodes[i + 1:]:
            bqm.add_interaction(u, v, 2 * lam)

    # 목적항: Σ_{(u,v)∈E}(1-x_u)(1-x_v) → 상수 제외
    for u, v in G.edges():
        if u in nodeset and v in nodeset:
            bqm.add_variable(u, -1.0)
            bqm.add_variable(v, -1.0)
            bqm.add_interaction(u, v, 1.0)
    return bqm


def build_modularity_bqm(G, n_communities):
    """Newman-Girvan Modularity를 QUBO로 정식화 (CND12d / 12d2)
    x_{i,c} = 1 이면 노드 i가 커뮤니티 c에 속함

    H_M = -1/(2|E|) * Σ_c x_c^T B x_c + P * Σ_i (Σ_c x_{i,c} - 1)^2
    반환: (bqm, var)  — var(i, c)는 변수명 함수
    """
    import dimod
    nodes = list(G.nodes())
    n = len(nodes)
    m_edges = G.number_of_edges()
    if m_edges == 0:
        return None, None

    # 모듈성 행렬 B_ij = A_ij - d_i*d_j / (2|E|)
    A = nx.adjacency_matrix(G, nodelist=nodes).toarray().astype(float)
    deg = np.array([G.degree(v) for v in nodes], dtype=float)
    B = A - np.outer(deg, deg) / (2 * m_edges)

    # 페널티 계수: one-hot 제약 강도
    P = float(np.max(np.abs(B))) * n + 1.0

    bqm = dimod.BinaryQuadraticModel(vartype='BINARY')
    var = lambda i, c: f'x_{i}_{c}'

    # 목적함수
    coeff = -1.0 / (2 * m_edges)
    for c in range(n_communities):
        for i in range(n):
            bqm.add_variable(var(i, c), coeff * B[i, i])
            for j in range(i + 1, n):
                if abs(B[i, j]) > 1e-10:
                    bqm.add_interaction(var(i, c), var(j, c), 2 * coeff * B[i, j])

    # 제약: 각 노드는 정확히 1개 커뮤니티
    for i in range(n):
        for c in range(n_communities):
            bqm.add_variable(var(i, c), -P)
        for c1 in range(n_communities):
            for c2 in range(c1 + 1, n_communities):
                bqm.add_interaction(var(i, c1), var(i, c2), 2 * P)

    return bqm, var
