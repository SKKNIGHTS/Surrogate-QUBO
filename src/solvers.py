"""Stage 2 — 서브그래프별 CND 솔버 (고전 / SA / QPU / Hybrid)"""
import networkx as nx

from graph_utils import adjust_to_k
from qubo import build_bqm_eres
from decomposition import get_halo

NUM_READS = 1000

_qpu_sampler = None
_sa_sampler = None


def get_qpu_sampler():
    """EmbeddingComposite(DWaveSampler()) — 최초 호출 시 1회 생성"""
    global _qpu_sampler
    if _qpu_sampler is None:
        from dwave.system import DWaveSampler, EmbeddingComposite
        _qpu_sampler = EmbeddingComposite(DWaveSampler())
    return _qpu_sampler


def get_sa_sampler():
    global _sa_sampler
    if _sa_sampler is None:
        try:
            from neal import SimulatedAnnealingSampler
        except ImportError:
            from dwave.samplers import SimulatedAnnealingSampler
        _sa_sampler = SimulatedAnnealingSampler()
    return _sa_sampler


def _halo_graph(G, sg):
    core, halo = get_halo(G, sg)
    return G.subgraph(halo).copy(), halo


# ── 고전 솔버 (서브그래프 단독, CND12c) ─────────────────────────────────────
def solve_degree(sg, ki):
    """Degree Centrality: 가장 높은 degree 노드 ki개 제거"""
    if ki == 0:
        return []
    return sorted(sg.nodes(), key=lambda v: sg.degree(v), reverse=True)[:ki]


def solve_betweenness(sg, ki):
    """Betweenness Centrality: 가장 높은 BC 노드 ki개 제거"""
    if ki == 0:
        return []
    bc = nx.betweenness_centrality(sg)
    return sorted(sg.nodes(), key=lambda v: bc[v], reverse=True)[:ki]


def solve_sa(sg, ki, num_reads=NUM_READS, seed=None):
    """Simulated Annealing: E_res QUBO를 SA로 풀기"""
    if ki == 0:
        return []
    bqm = build_bqm_eres(sg, ki)
    kwargs = {'num_reads': num_reads}
    if seed is not None:
        kwargs['seed'] = seed
    best = get_sa_sampler().sample(bqm, **kwargs).first.sample
    return adjust_to_k(sg, [v for v, val in best.items() if val == 1], ki)


# ── 고전 솔버 (halo 포함, 12b2 / 12d2 / 12f ablation) ───────────────────────
def stage2_degree(G, sg, ki):
    g, _ = _halo_graph(G, sg)
    return sorted(g.nodes(), key=lambda v: g.degree(v), reverse=True)[:ki]


def stage2_betweenness(G, sg, ki):
    g, _ = _halo_graph(G, sg)
    bc = nx.betweenness_centrality(g)
    return sorted(bc, key=lambda v: bc[v], reverse=True)[:ki]


def stage2_sa(G, sg, ki, num_reads=NUM_READS):
    g, halo = _halo_graph(G, sg)
    bqm = build_bqm_eres(g, ki, candidate_nodes=halo)
    best = get_sa_sampler().sample(bqm, num_reads=num_reads, seed=42).first.sample
    return adjust_to_k(g, [v for v, val in best.items() if val == 1], ki)


STAGE2_HALO_CLASSICAL = {
    'degree':      stage2_degree,
    'betweenness': stage2_betweenness,
    'sa':          stage2_sa,
}


# ── QPU 솔버 ────────────────────────────────────────────────────────────────
def solve_subgraph_qpu_basic(sg, ki, label):
    """12b / 12d / 12e: 서브그래프 E_res QUBO → QPU (고정 chain_strength, first 샘플).
    QPU 오류 시 degree fallback."""
    if ki == 0 or sg.number_of_nodes() == 0:
        return []
    bqm = build_bqm_eres(sg, ki)
    try:
        sampleset = get_qpu_sampler().sample(
            bqm, num_reads=NUM_READS, label=label,
            chain_strength=max(2, ki) * max(dict(sg.degree()).values()))
        best = sampleset.first.sample
        return adjust_to_k(sg, [v for v, val in best.items() if val == 1], ki)
    except Exception as e:
        print(f"→ 오류: {e}")
        return solve_degree(sg, ki)


def best_low_break_sample(sampleset, cbf_threshold=0.15):
    """chain break fraction이 낮은 샘플 중 에너지 최소를 선택.
    모든 샘플의 break가 높으면 그냥 최저 에너지 샘플 반환."""
    import numpy as np
    rec = sampleset.record
    cbf = rec.chain_break_fraction
    energies = rec.energy
    good = np.where(cbf <= cbf_threshold)[0]
    if len(good) > 0:
        best_idx = good[np.argmin(energies[good])]
    else:
        best_idx = int(np.argmin(energies))
    return dict(zip(sampleset.variables, rec.sample[best_idx]))


def solve_subgraph_qpu(G, sub, ki, label, use_halo):
    """12b2 / 12d2 / 12f: 서브그래프(옵션 halo) → E_res QUBO → QPU → k_i개 제거노드.
    uniform_torque_compensation + annealing_time=100 + low-break 샘플 선택."""
    from dwave.embedding.chain_strength import uniform_torque_compensation
    if ki == 0 or sub.number_of_nodes() == 0:
        return []
    if use_halo:
        gsub, halo = _halo_graph(G, sub)
        bqm = build_bqm_eres(gsub, ki, candidate_nodes=halo)
    else:
        gsub = sub
        bqm = build_bqm_eres(gsub, ki)

    try:
        sampleset = get_qpu_sampler().sample(
            bqm, num_reads=NUM_READS, label=label,
            chain_strength=uniform_torque_compensation,
            annealing_time=100,
            return_embedding=True)
        cbf = float(sampleset.record.chain_break_fraction.mean())
        best = best_low_break_sample(sampleset, cbf_threshold=0.15)
        if cbf > 0.3:
            print(f"  [경고] {label} chain_break={cbf:.2f} (해 신뢰도 낮음)", end=' ')
        return adjust_to_k(gsub, [v for v, val in best.items() if val == 1], ki)
    except Exception as e:
        print(f"    ({label} 오류: {e} → degree fallback)")
        return solve_degree(gsub, ki)


def diagnose_subgraphs_qpu(G, subgraphs, budgets, label_prefix='diag'):
    """12f 진단 셀: halo 서브그래프별 core/halo 선택 수, chain break, 최대 체인 길이"""
    for idx, (sg, ki) in enumerate(zip(subgraphs, budgets)):
        if ki == 0:
            continue
        core, halo = get_halo(G, sg)
        gsub = G.subgraph(halo).copy()
        d_max = max(dict(gsub.degree()).values())
        lam = max(2, ki / 2) * d_max
        bqm = build_bqm_eres(gsub, ki, candidate_nodes=halo)
        ss = get_qpu_sampler().sample(bqm, num_reads=NUM_READS,
                                      chain_strength=max(2, ki) * d_max,
                                      return_embedding=True,
                                      label=f'{label_prefix}_sub{idx+1}')
        chosen = [v for v, val in ss.first.sample.items() if val == 1]
        in_core = sum(1 for v in chosen if v in core)
        cbf = ss.record.chain_break_fraction.mean()
        emb = ss.info['embedding_context']['embedding']
        max_chain = max(len(v) for v in emb.values())
        print(f"sub{idx+1}: n={gsub.number_of_nodes()} ki={ki} λ={lam:.0f} "
              f"chosen={len(chosen)}(core={in_core},halo={len(chosen)-in_core}) "
              f"chain_break={cbf:.3f} max_chain={max_chain}")


# ── Hybrid 솔버 (CND12a, 전체 그래프) ───────────────────────────────────────
def solve_hybrid(G, k, time_limit=30, label='CND12a'):
    """전체 그래프 E_res BQM → LeapHybridSampler → k개 보정"""
    from dwave.system import LeapHybridSampler
    bqm = build_bqm_eres(G, k)
    sampleset = LeapHybridSampler().sample(bqm, time_limit=time_limit, label=label)
    best = sampleset.first.sample
    return adjust_to_k(G, [v for v, val in best.items() if val == 1], k), bqm
