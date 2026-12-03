# Surrogate-QUBO

Code for

> S. Kwon and C. Kim, "Decomposition Workflow for Solving a Separable Surrogate QUBO of Critical Node Detection on Quantum Annealers," submitted to *EPJ Quantum Technology*.

The workflow partitions a network into subgraphs of at most $\tau = 15$ nodes, extends each subgraph by its one-hop neighbors, allocates the removal budget by a structural score, and solves on each subgraph a surrogate QUBO that minimizes the residual edge count. Every QPU submission stays within 28 variables. Partitioning is done by recursive Kernighan–Lin bisection, Louvain community detection, or the modularity QUBO of Negre et al., which the paper compares.

## Installation

Python 3.10 or higher (the experiments were run with Python 3.11).

```bash
pip install -r requirements.txt
```

The QPU and hybrid experiments need a D-Wave Leap account. Configure the token with `dwave config create` or the `DWAVE_API_TOKEN` environment variable; the code does not contain a token.

## Usage

Run from the repository root:

```bash
python src/main.py <experiment> [--networks IEEE-14 IEEE-30 ...] [--seed N] [--save]
```

`--networks` selects any of `IEEE-14`, `IEEE-30`, `IEEE-57`, `IEEE-118`, `IEEE-300` (default: all five), `--seed` sets the partition seed for KL and Louvain (default: 42), and `--save` writes `<experiment>_results.csv`.

| Experiment | Method | Paper | D-Wave |
|---|---|---|---|
| `full_baselines` | Degree centrality, betweenness centrality, QUBO-SA | Table 2 | no |
| `full_hybrid` | D-Wave hybrid solver on the full network | Table 2 | yes |
| `kl_qpu` | KL + QPU | Tables 2, 4 | yes |
| `louvain_qpu` | Louvain + QPU | Tables 2, 4 | yes |
| `negre_qpu` | Negre + QPU | Table 2 | yes |
| `kl_ablation` | KL partition with DC, BC, or SA as the subgraph solver | Table 4 | no |
| `louvain_ablation` | Louvain partition with DC, BC, or SA as the subgraph solver | Table 4 | no |

## Reproducibility

- Each call uses one seed, whereas the paper reports means over five runs with a random seed per run, so the numbers will differ from the paper. QPU results also depend on the embedding found at run time.
- The best KL + QPU runs in Table A1 used the KL partition seeds 0, 2, 84, 6, and 24 for the 14-, 30-, 57-, 118-, and 300-bus networks, for example `python src/main.py kl_qpu --networks IEEE-57 --seed 84`.
- `results/` contains the per-run results behind Table 2 (`result_KL.xlsx`, `result_Louvain.xlsx`, `result_Negre.xlsx`, `result_hybrid.xlsx`, `result_classical.xlsx`). The QUBO-SA entries in `result_classical.xlsx` are a single run, as in Table C1.

## Citation

```bibtex
@unpublished{kwon2026decomposition,
  author = {Kwon, Suyeon and Kim, Changouk},
  title  = {Decomposition Workflow for Solving a Separable Surrogate {QUBO} of Critical Node Detection on Quantum Annealers},
  note   = {Submitted to EPJ Quantum Technology},
  year   = {2026}
}
```

## License

MIT. See `LICENSE`.
