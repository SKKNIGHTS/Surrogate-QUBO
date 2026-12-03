"""Budget allocation: the local removal budget k_i of each subgraph."""
import math
import networkx as nx


def structural_score(G, sub):
    """Structural score sigma = 3 * (#articulation points) + (boundary degree) + 0.1 * |E_i|."""
    aps = set(nx.articulation_points(sub)) if sub.number_of_nodes() > 2 else set()
    boundary = sum(max(0, G.degree(v) - sub.degree(v)) for v in sub.nodes())
    return len(aps) * 3 + boundary + sub.number_of_edges() * 0.1


def allocate_budget_structural(G, subgraphs, k_total):
    """Budgets proportional to sigma, capped at |V_i|; the remainder is assigned
    by largest fractional part."""
    scores = [structural_score(G, s) + 1e-6 for s in subgraphs]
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


def allocate_budget_proportional(subgraphs, k_total):
    """Size-proportional budgets k_i = k |V_i| / |V|; the remainder is assigned
    by largest fractional part."""
    n_total = sum(sg.number_of_nodes() for sg in subgraphs)
    budgets = [k_total * sg.number_of_nodes() / n_total for sg in subgraphs]
    fb = [math.floor(b) for b in budgets]
    rem = k_total - sum(fb)
    fr = sorted([(budgets[i] - fb[i], i) for i in range(len(budgets))], reverse=True)
    for j in range(rem):
        fb[fr[j][1]] += 1
    return fb


def allocate(G, subgraphs, k, structural=True):
    """Structural budgets (the paper) or size-proportional budgets."""
    if structural:
        return allocate_budget_structural(G, subgraphs, k)
    return allocate_budget_proportional(subgraphs, k)
