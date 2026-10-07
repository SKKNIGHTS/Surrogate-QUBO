"""CND 실험 진입점 (CND11 ~ CND12f)

함수 구조:
  graph_utils.py   — 그래프 로드, PC 평가, k개 보정/통합, 분해 결과 출력
  qubo.py          — E_res QUBO(numpy/BQM), Modularity BQM
  baselines.py     — CND11 전체 그래프 베이스라인 (Degree / Betweenness / QUBO-SA)
  decomposition.py — Stage 1: Louvain / KL / Modularity-QUBO 분해, halo
  budget.py        — 예산 배분: 비례 / 구조기반(B) / 식(15)
  solvers.py       — Stage 2: 고전, SA, QPU(basic / halo+low-break), Hybrid
  pipeline.py      — Stage 2 실행·통합
  experiments.py   — 노트북별 실험 루프

사용 예:
  python src/main.py cnd11
  python src/main.py cnd12f --networks IEEE-57 IEEE-118 --save
"""
import argparse

from graph_utils import load_networks
import experiments as ex

EXPERIMENTS = {
    'cnd11':              ex.run_cnd11_classical,
    'cnd12a':             ex.run_cnd12a_hybrid,
    'cnd12b':             ex.run_cnd12b_louvain_qpu,
    'cnd12b2':            ex.run_cnd12b2_louvain_halo_qpu,
    'cnd12b2_ablation':   ex.run_cnd12b2_louvain_classical_ablation,
    'cnd12c':             ex.run_cnd12c_louvain_classical,
    'cnd12d':             ex.run_cnd12d_quantum_decomp_qpu,
    'cnd12d2':            ex.run_cnd12d2_modularity_halo_qpu,
    'cnd12d2_ablation':   ex.run_cnd12d2_modularity_classical_ablation,
    'cnd12e':             ex.run_cnd12e_kl_qpu,
    'cnd12f':             ex.run_cnd12f_kl_halo_qpu,
    'cnd12f_ablation':    lambda nets: ex.run_cnd12f_stage2_ablation(nets, ex.FINAL_BEST_SEEDS),
}


def main():
    parser = argparse.ArgumentParser(description='CND 실험 실행')
    parser.add_argument('experiment', choices=EXPERIMENTS.keys())
    parser.add_argument('--networks', nargs='*', default=None,
                        help='예: IEEE-14 IEEE-30 (기본: 전체)')
    parser.add_argument('--save', action='store_true', help='결과 CSV 저장')
    args = parser.parse_args()

    networks = load_networks()
    if args.networks:
        networks = {n: networks[n] for n in args.networks}

    result = EXPERIMENTS[args.experiment](networks)

    if hasattr(result, 'to_csv'):
        print(result.to_string(index=False))
        if args.save:
            path = f'{args.experiment}_results.csv'
            result.to_csv(path, index=False, encoding='utf-8-sig')
            print(f"\n저장 완료: {path}")


if __name__ == '__main__':
    main()
