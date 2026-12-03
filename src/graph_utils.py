"""Shared utilities: network loading, PC evaluation, enforcing |S| = k."""
import networkx as nx


# ── Graph loading ──────────────────────────────────────────────────────────────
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
    """Return {name: (G, k)} for the IEEE 14-, 30-, 57-, 118-, and 300-bus cases."""
    from pypower.api import case14, case30, case57, case118, case300
    return {
        'IEEE-14':  (load_ieee_graph(case14,  'IEEE-14'),   2),
        'IEEE-30':  (load_ieee_graph(case30,  'IEEE-30'),   3),
        'IEEE-57':  (load_ieee_graph(case57,  'IEEE-57'),   6),
        'IEEE-118': (load_ieee_graph(case118, 'IEEE-118'), 12),
        'IEEE-300': (load_ieee_graph(case300, 'IEEE-300'), 30),
    }


# ── Pairwise connectivity ──────────────────────────────────────────────────────────────────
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


# ── Enforcing |S| = k ───────────────────────────────────────────────────────────────
def adjust_to_k(G, removed_raw, k):
    """Repair a solver output to exactly k nodes: add highest-degree nodes if too
    few, drop lowest-degree nodes if too many."""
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
    """Merge subgraph solutions: de-duplicate, then correct any excess or
    shortfall relative to k by degree order (drop the lowest-degree nodes, or
    add the highest-degree nodes not yet removed)."""
    removed = list(dict.fromkeys(removed))
    if len(removed) > k:
        removed = sorted(removed, key=lambda v: G.degree(v), reverse=True)[:k]
    if len(removed) < k:
        for v in sorted(G.nodes(), key=lambda v: G.degree(v), reverse=True):
            if v not in removed:
                removed.append(v)
            if len(removed) == k:
                break
    return removed


def result_row(net_name, G, k, method, removed, elapsed, **extra):
    """One row of a results DataFrame."""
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
