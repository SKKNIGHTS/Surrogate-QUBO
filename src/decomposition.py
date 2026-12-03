"""Stage 1: partitioning (Kernighan-Lin, Louvain, Negre modularity QUBO) and
one-hop neighborhood extension."""
import math
import networkx as nx
import networkx.algorithms.community as nx_comm

from qubo import build_modularity_bqm


# ── Kernighan–Lin ────────────────────────────────────────────
def kl_decompose(G, tau, seed=42, max_depth=50):
    """Recursive Kernighan-Lin bisection.

    Disconnected graphs are first split into components, and only components
    larger than tau are bisected. Every returned subgraph has |V_i| <= tau.
    """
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
        # If KL fails (rare), fall back to splitting the node list in half
        nl = list(G.nodes())
        half = len(nl) // 2
        part_a, part_b = set(nl[:half]), set(nl[half:])
    for part in (part_a, part_b):
        if not part:
            continue
        sub = G.subgraph(part).copy()
        # A bisection part may be disconnected, so re-check its components
        comps = list(nx.connected_components(sub))
        if len(comps) > 1:
            for comp in comps:
                _kl_recurse(sub.subgraph(comp).copy(), tau, out, seed, depth + 1, max_depth)
        else:
            _kl_recurse(sub, tau, out, seed, depth + 1, max_depth)


# ── Louvain ───────────────────────────────────────────
def louvain_decompose(G, tau, seed=42, depth=0, max_depth=10):
    """Detect communities with Louvain and recursively split those larger than tau.

    Returns a list of induced subgraphs, each with |V_i| <= tau.
    """
    if G.number_of_nodes() <= tau or depth >= max_depth:
        return [G]
    communities = nx_comm.louvain_communities(G, seed=seed)
    subgraphs = []
    for comm in communities:
        sub = G.subgraph(comm).copy()
        if sub.number_of_nodes() > tau:
            subgraphs.extend(louvain_decompose(sub, tau, seed, depth + 1, max_depth))
        else:
            subgraphs.append(sub)
    return subgraphs


# ── Negre modularity QUBO ─────────────────────────────────────────
def _assign_communities(G, best, var, q):
    """Assign node i to the community c with x_{i,c} = 1; use i % q if one-hot fails."""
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


def negre_decompose(G, tau, time_limit=30):
    """Modularity QUBO of Negre et al., solved by the D-Wave hybrid solver.

    Communities larger than tau are split into equal chunks.
    """
    from dwave.system import LeapHybridSampler
    n = G.number_of_nodes()
    if n <= tau:
        return [G]
    q = max(2, math.ceil(n / tau))
    bqm, var = build_modularity_bqm(G, q)
    if bqm is None:
        return [G.subgraph([v]).copy() for v in G.nodes()]

    ss = LeapHybridSampler(time_limit=time_limit).sample(
        bqm, label=f'negre_decomp_{G.name}')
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


# ── One-hop neighborhood extension ────────────────────────────────────────
def extend_subgraph(G, sub):
    """Return (core, extended): core = subgraph nodes, extended = core plus its
    one-hop neighbors, so that the cut edges of the subgraph enter its QUBO."""
    core = set(sub.nodes())
    extended = set(core)
    for v in core:
        extended.update(G.neighbors(v))
    return core, extended
