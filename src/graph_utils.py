"""공통 유틸리티 — 그래프 로드, PC 평가, k개 맞추기, 분해 결과 출력 (CND11~CND12f 공통)"""
import networkx as nx


# ── 그래프 로드 ──────────────────────────────────────────────────────────────
def load_ieee_graph(case_fn, name):
    ppc = case_fn()
    G = nx.Graph()
    for bus in ppc['bus']:
        G.add_node(int(bus[0]))
    for branch in ppc['branch']:
        u, v = int(branch[0]), int(branch[1])
        if u != v:
            G.add_edge(u, v)
    G.name = name
    return G


def load_networks():
    """{이름: (G, k)} — IEEE 14, 30, 57, 118, 300-bus"""
    from pypower.api import case14, case30, case57, case118, case300
    return {
        'IEEE-14':  (load_ieee_graph(case14,  'IEEE-14'),   2),
        'IEEE-30':  (load_ieee_graph(case30,  'IEEE-30'),   3),
        'IEEE-57':  (load_ieee_graph(case57,  'IEEE-57'),   6),
        'IEEE-118': (load_ieee_graph(case118, 'IEEE-118'), 12),
        'IEEE-300': (load_ieee_graph(case300, 'IEEE-300'), 30),
    }


# ── PC 평가 ──────────────────────────────────────────────────────────────────
def pairwise_connectivity(G):
    return sum(len(c) * (len(c) - 1) // 2
               for c in nx.connected_components(G))


def evaluate_removal(G, removed):
    H = G.copy()
    H.remove_nodes_from(removed)
    comps = list(nx.connected_components(H))
    return {
        'pc': pairwise_connectivity(H),
        'n_comp': len(comps),
        'largest_cc': max(len(c) for c in comps) if comps else 0,
    }


# ── k개 맞추기 ───────────────────────────────────────────────────────────────
def adjust_to_k(G, removed_raw, k):
    """솔버 해를 정확히 k개로 보정: 부족하면 degree 높은 순 보충, 초과면 degree 낮은 노드 trim.
    (12a/12b/12c/12d/12e/12f의 'k_i개 정확히 맞추기' 블록)"""
    removed_set = set(removed_raw)
    if len(removed_set) < k:
        for v in sorted(G.nodes(), key=lambda v: G.degree(v), reverse=True):
            if v not in removed_set:
                removed_set.add(v)
            if len(removed_set) == k:
                break
    elif len(removed_set) > k:
        excess = sorted(removed_set, key=lambda v: G.degree(v))
        removed_set = set(excess[len(removed_set) - k:])
    return list(removed_set)


def merge_removed(G, removed, k):
    """서브그래프 해 통합: 중복 제거 + k개 상한, 부족분은 전역 degree로 채움 (halo 파이프라인)"""
    removed = list(dict.fromkeys(removed))[:k]
    if len(removed) < k:
        for v in sorted(G.nodes(), key=lambda v: G.degree(v), reverse=True):
            if v not in removed:
                removed.append(v)
            if len(removed) == k:
                break
    return removed


def result_row(net_name, G, k, method, removed, elapsed, **extra):
    """결과 DataFrame 한 행 (노트북 공통 컬럼)"""
    init_pc = pairwise_connectivity(G)
    res = evaluate_removal(G, removed)
    row = {'network': net_name, 'n_nodes': G.number_of_nodes(), 'k': k,
           'method': method,
           'pc': res['pc'], 'initial_pc': init_pc,
           'pc_reduction': init_pc - res['pc'],
           'pc_reduction_pct': round((init_pc - res['pc']) / init_pc * 100, 2),
           'n_components': res['n_comp'], 'largest_cc': res['largest_cc'],
           'removed_nodes': str(sorted(removed)), 'elapsed_sec': round(elapsed, 2)}
    row.update(extra)
    return row


# ── 분해 결과 출력 ───────────────────────────────────────────────────────────
def decomposition_summary(G, subgraphs):
    """서브그래프 수·최대 크기·엣지 보존율 (분해 미리보기)"""
    sizes = sorted([sg.number_of_nodes() for sg in subgraphs], reverse=True)
    kept = sum(sg.number_of_edges() for sg in subgraphs)
    orig = G.number_of_edges()
    return {'n_subgraphs': len(subgraphs), 'sizes': sizes, 'max_size': max(sizes),
            'edges_kept': kept, 'edges_orig': orig,
            'edge_keep_pct': 100 * kept / orig if orig else 0.0}


def print_subgraph_details(net_name, G, subgraphs, budgets):
    """서브그래프별 노드·엣지·예산 상세 출력 + 커버리지/엣지보존 검증"""
    covered = set()
    dup = 0
    print("=" * 60)
    print(f"[{net_name}] 분해 결과: 서브그래프 {len(subgraphs)}개")
    print("=" * 60)
    for idx, (sg, ki) in enumerate(zip(subgraphs, budgets), start=1):
        nodes = sorted(sg.nodes())
        edges = sorted(tuple(sorted(e)) for e in sg.edges())
        for v in nodes:
            if v in covered:
                dup += 1
            covered.add(v)
        print(f"\n  ── 서브그래프 {idx} (n={sg.number_of_nodes()}, "
              f"m={sg.number_of_edges()}, k_i={ki}) ──")
        print(f"     노드: {nodes}")
        print(f"     엣지: {edges}")
    missing = set(G.nodes()) - covered
    kept = sum(sg.number_of_edges() for sg in subgraphs)
    print(f"\n  커버된 노드: {len(covered)}/{G.number_of_nodes()}  "
          f"누락={'없음' if not missing else sorted(missing)}  중복={dup}")
    print(f"  엣지 보존: {kept}/{G.number_of_edges()} "
          f"({100*kept/G.number_of_edges():.1f}%)\n")
