"""Stage 1 — 그래프 분해 (Louvain / Kernighan–Lin / Modularity-QUBO) + Halo 확장"""
import math
import time
import networkx as nx
import networkx.algorithms.community as nx_comm

from qubo import build_modularity_bqm


# ── Louvain (CND12b / 12b2 / 12c) ───────────────────────────────────────────
def louvain_decompose(G, tau, depth=0, max_depth=10):
    """Louvain으로 커뮤니티 탐지 후 τ 초과 서브그래프를 재귀 분해.
    반환: 서브그래프(induced subgraph) 리스트, 모두 |V_i| ≤ τ 보장.
    """
    if G.number_of_nodes() <= tau or depth >= max_depth:
        return [G]
    communities = nx_comm.louvain_communities(G, seed=42)
    subgraphs = []
    for comm in communities:
        sub = G.subgraph(comm).copy()
        if sub.number_of_nodes() > tau:
            subgraphs.extend(louvain_decompose(sub, tau, depth + 1, max_depth))
        else:
            subgraphs.append(sub)
    return subgraphs


# ── Kernighan–Lin (CND12e / 12f) ────────────────────────────────────────────
def kl_decompose(G, tau, seed=42, max_depth=50):
    """KL 이분할 재귀. 비연결은 컴포넌트 분리 후 τ 초과분만 분할. 모두 |V_i| ≤ τ."""
    subgraphs = []
    for comp in nx.connected_components(G):
        _kl_recurse(G.subgraph(comp).copy(), tau, subgraphs, seed, 0, max_depth)
    return subgraphs


def _kl_recurse(G, tau, out, seed, depth, max_depth):
    if G.number_of_nodes() <= tau or depth >= max_depth:
        out.append(G)
        return
    try:
        part_a, part_b = nx_comm.kernighan_lin_bisection(G, seed=seed)
    except Exception:
        # KL 실패 시 (드묾) 노드 리스트 절반 분할로 폴백
        nl = list(G.nodes())
        half = len(nl) // 2
        part_a, part_b = set(nl[:half]), set(nl[half:])
    for part in (part_a, part_b):
        if not part:
            continue
        sub = G.subgraph(part).copy()
        # 이분할 결과가 내부적으로 비연결일 수 있으므로 컴포넌트 재확인
        comps = list(nx.connected_components(sub))
        if len(comps) > 1:
            for comp in comps:
                _kl_recurse(sub.subgraph(comp).copy(), tau, out, seed, depth + 1, max_depth)
        else:
            _kl_recurse(sub, tau, out, seed, depth + 1, max_depth)


# ── Modularity-QUBO (CND12d / 12d2) ─────────────────────────────────────────
def _sample_modularity(G, bqm, mode, time_limit, label):
    if mode == 'hybrid':
        from dwave.system import LeapHybridSampler
        return LeapHybridSampler(time_limit=time_limit).sample(bqm, label=label)
    try:
        from neal import SimulatedAnnealingSampler
    except ImportError:
        from dwave.samplers import SimulatedAnnealingSampler
    return SimulatedAnnealingSampler().sample(bqm, num_reads=50, seed=42)


def _assign_communities(G, best, var, q):
    """x_{i,c}=1인 커뮤니티에 노드 배정. one-hot 붕괴시 i % q fallback."""
    communities = {}
    for i, v in enumerate(G.nodes()):
        assigned = None
        for c in range(q):
            if best.get(var(i, c), 0) == 1:
                assigned = c
                break
        if assigned is None:
            assigned = i % q
        communities.setdefault(assigned, set()).add(v)
    return communities


def quantum_decompose(G, tau, time_limit=30):
    """CND12d Stage 1: Modularity QUBO → LeapHybridSampler → 서브그래프 분해.
    τ 초과 커뮤니티는 Louvain으로 후처리, 그래도 크면 균등 분할.
    반환: (서브그래프 리스트, 분해 메타데이터)
    """
    n = G.number_of_nodes()
    if n <= tau:
        return [G], {'method': 'no_decomp', 'n_communities': 1,
                     'modularity': None, 'hybrid_time': 0.0}

    n_communities = max(2, math.ceil(n / tau))
    t_hybrid = time.time()
    bqm, var = build_modularity_bqm(G, n_communities)
    if bqm is None:
        return [G.subgraph([v]).copy() for v in G.nodes()], \
               {'method': 'no_edges', 'n_communities': n,
                'modularity': None, 'hybrid_time': 0.0}

    sampleset = _sample_modularity(G, bqm, 'hybrid', time_limit, f'CND12d_decomp_{G.name}')
    elapsed_hybrid = time.time() - t_hybrid
    communities = _assign_communities(G, sampleset.first.sample, var, n_communities)

    try:
        modularity = nx.community.modularity(G, list(communities.values()))
    except Exception:
        modularity = None

    subgraphs = []
    for comm_nodes in communities.values():
        if not comm_nodes:
            continue
        sub = G.subgraph(comm_nodes).copy()
        if sub.number_of_nodes() <= tau:
            subgraphs.append(sub)
            continue
        # Louvain 재분해로 τ 이하 보장
        for sc in nx_comm.louvain_communities(sub, seed=42):
            ssub = sub.subgraph(sc).copy()
            if ssub.number_of_nodes() > tau:
                sc_list = list(sc)
                for s in range(0, len(sc_list), tau):
                    subgraphs.append(G.subgraph(sc_list[s:s + tau]).copy())
            else:
                subgraphs.append(ssub)

    meta = {'method': 'hybrid_modularity', 'n_communities': len(communities),
            'modularity': modularity, 'hybrid_time': elapsed_hybrid}
    return subgraphs, meta


def modularity_decompose(G, tau, mode='hybrid', time_limit=30):
    """CND12d2 Stage 1: Modularity QUBO 분해. τ 초과 커뮤니티는 균등분할.
    mode: 'hybrid' (원본 12d 방식) 또는 'sa' (크레딧 절약용 근사)
    """
    n = G.number_of_nodes()
    if n <= tau:
        return [G]
    q = max(2, math.ceil(n / tau))
    bqm, var = build_modularity_bqm(G, q)
    if bqm is None:
        return [G.subgraph([v]).copy() for v in G.nodes()]

    ss = _sample_modularity(G, bqm, mode, time_limit, f'CND12d2_decomp_{G.name}')
    communities = _assign_communities(G, ss.first.sample, var, q)

    subs = []
    for cn in communities.values():
        if not cn:
            continue
        sub = G.subgraph(cn).copy()
        if sub.number_of_nodes() > tau:
            cl = list(cn)
            for s in range(0, len(cl), tau):
                subs.append(G.subgraph(cl[s:s + tau]).copy())
        else:
            subs.append(sub)
    return subs


# ── Halo 확장 (C) ───────────────────────────────────────────────────────────
def get_halo(G, sub):
    """core = 서브그래프 노드, halo = core + 1-hop 이웃"""
    core = set(sub.nodes())
    halo = set(core)
    for v in core:
        halo.update(G.neighbors(v))
    return core, halo


DECOMPOSERS = {
    'louvain':    louvain_decompose,
    'kl':         kl_decompose,
    'modularity': modularity_decompose,
}
