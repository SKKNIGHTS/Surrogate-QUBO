"""QUBO / BQM formulations: the E_res surrogate for CND and the Newman-Girvan
modularity QUBO used by the Negre partition."""
import numpy as np
import networkx as nx


def build_qubo_eres(G, k):
    """Build the E_res QUBO as an upper-triangular numpy matrix (used by the full-graph SA baseline).

    Q(x) = λ(Σx_i - k)^2 + Σ_{(u,v)∈E}(1-x_u)(1-x_v),  λ = max(2, k/2) * d_max
    """
    nodes = sorted(G.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    d_max = max(dict(G.degree()).values())
    lam = max(2, k / 2) * d_max

    Q = np.zeros((n, n))

    # Penalty λ(Σx_i - k)^2: diagonal λ(1-2k), off-diagonal 2λ (constant dropped)
    for i in range(n):
        Q[i, i] += lam * (1 - 2 * k)
    for i in range(n):
        for j in range(i + 1, n):
            Q[i, j] += 2 * lam

    # Objective Σ(1-x_u)(1-x_v) = |E| - x_u - x_v + x_u x_v (constant |E| dropped)
    for u, v in G.edges():
        iu, iv = idx[u], idx[v]
        Q[iu, iu] -= 1
        Q[iv, iv] -= 1
        i_, j_ = min(iu, iv), max(iu, iv)
        Q[i_, j_] += 1

    return Q, nodes


def build_bqm_eres(G, k):
    """Build the E_res QUBO as a dimod BQM (used by the QPU and hybrid solvers)."""
    import dimod
    nodes = sorted(G.nodes())
    d_max = max(dict(G.degree()).values()) if G.number_of_edges() > 0 else 1
    lam = max(2, k / 2) * d_max
    bqm = dimod.BinaryQuadraticModel(vartype='BINARY')

    # Penalty λ(Σx_i - k)^2
    for v in nodes:
        bqm.add_variable(v, lam * (1 - 2 * k))
    for i, u in enumerate(nodes):
        for v in nodes[i + 1:]:
            bqm.add_interaction(u, v, 2 * lam)

    # Objective Σ_{(u,v)∈E}(1-x_u)(1-x_v), constant dropped
    for u, v in G.edges():
        bqm.add_variable(u, -1.0)
        bqm.add_variable(v, -1.0)
        bqm.add_interaction(u, v, 1.0)
    return bqm


def build_modularity_bqm(G, n_communities):
    """Newman-Girvan modularity as a QUBO.

    x_{i,c} = 1 if node i belongs to community c.

    H_M = -1/(2|E|) * Σ_c x_c^T B x_c + P * Σ_i (Σ_c x_{i,c} - 1)^2
    Returns (bqm, var), where var(i, c) gives the variable name.
    """
    import dimod
    nodes = list(G.nodes())
    n = len(nodes)
    m_edges = G.number_of_edges()
    if m_edges == 0:
        return None, None

    # Modularity matrix B_ij = A_ij - d_i d_j / (2|E|)
    A = nx.adjacency_matrix(G, nodelist=nodes).toarray().astype(float)
    deg = np.array([G.degree(v) for v in nodes], dtype=float)
    B = A - np.outer(deg, deg) / (2 * m_edges)

    # Penalty weight for the one-hot constraint
    P = float(np.max(np.abs(B))) * n + 1.0

    bqm = dimod.BinaryQuadraticModel(vartype='BINARY')
    var = lambda i, c: f'x_{i}_{c}'

    # Objective
    coeff = -1.0 / (2 * m_edges)
    for c in range(n_communities):
        for i in range(n):
            bqm.add_variable(var(i, c), coeff * B[i, i])
            for j in range(i + 1, n):
                if abs(B[i, j]) > 1e-10:
                    bqm.add_interaction(var(i, c), var(j, c), 2 * coeff * B[i, j])

    # Constraint: each node belongs to exactly one community
    for i in range(n):
        for c in range(n_communities):
            bqm.add_variable(var(i, c), -P)
        for c1 in range(n_communities):
            for c2 in range(c1 + 1, n_communities):
                bqm.add_interaction(var(i, c1), var(i, c2), 2 * P)

    return bqm, var
