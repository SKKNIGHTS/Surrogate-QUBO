"""Command-line entry point for the experiments of the paper.

Modules:
  graph_utils.py   - network loading, PC evaluation, |S| = k repair and merging
  qubo.py          - E_res QUBO (numpy and dimod BQM), modularity QUBO
  baselines.py     - full-network baselines (degree, betweenness, QUBO-SA)
  decomposition.py - Stage 1: KL, Louvain, Negre partitions; one-hop extension
  budget.py        - structural budget allocation
  solvers.py       - Stage 2: QPU, and degree, betweenness, SA for the ablation
  pipeline.py      - budget allocation, Stage 2, and merging
  experiments.py   - experiments of the paper

Examples:
  python src/main.py full_baselines
  python src/main.py kl_qpu --networks IEEE-57 IEEE-118 --save
"""
import argparse

from graph_utils import load_networks
import experiments as ex

EXPERIMENTS = {
    'full_baselines':   ex.run_full_baselines,
    'full_hybrid':      ex.run_full_hybrid,
    'kl_qpu':           ex.run_kl_qpu,
    'louvain_qpu':      ex.run_louvain_qpu,
    'negre_qpu':        ex.run_negre_qpu,
    'kl_ablation':      ex.run_kl_ablation,
    'louvain_ablation': ex.run_louvain_ablation,
}


def main():
    parser = argparse.ArgumentParser(description='Run an experiment of the paper')
    parser.add_argument('experiment', choices=EXPERIMENTS.keys())
    parser.add_argument('--networks', nargs='*', default=None,
                        help='e.g. IEEE-14 IEEE-30 (default: all five)')
    parser.add_argument('--seed', type=int, default=ex.SEED,
                        help=f'partition seed for KL and Louvain (default: {ex.SEED})')
    parser.add_argument('--save', action='store_true', help='save the results as CSV')
    args = parser.parse_args()

    networks = load_networks()
    if args.networks:
        networks = {n: networks[n] for n in args.networks}

    result = EXPERIMENTS[args.experiment](networks, seed=args.seed)

    print(result.to_string(index=False))
    if args.save:
        path = f'{args.experiment}_results.csv'
        result.to_csv(path, index=False, encoding='utf-8-sig')
        print(f"\nSaved: {path}")


if __name__ == '__main__':
    main()
