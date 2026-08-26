"""
run_csp_scalability.py
------------------------
Esperimento REALE di scalabilita' del solver CSP (AC-3 + MRV + LCV +
Backtracking con Forward Checking + Branch-and-Bound), analogo alla
Tabella 6.2 della documentazione. Per ogni dimensione n (numero di esami)
genera N_INSTANCES istanze casuali e misura tempo di risoluzione e numero
di backtracks, riportando media e deviazione standard.
"""

import sys
import time
import random
import statistics as stats
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import csp_scheduler as csp

N_INSTANCES_PER_SIZE = 30
SIZES = [3, 5, 7, 8, 10, 12, 15, 18]
TIME_LIMIT_S = 8.0
ROOM_CAPACITY = 2      # capienza fissa e stretta (non scalata con n) per aumentare la densita' dei vincoli
N_COHORTS = 2          # poche coorti -> molte coppie di esami in conflitto di sovrapposizione


def random_exam_vars(n: int, seed: int) -> list[csp.ExamVar]:
    rng = random.Random(seed)
    exam_vars = []
    for i in range(n):
        exam_vars.append(csp.ExamVar(
            name=f"Esame_{i}",
            is_intensive=(rng.random() < 0.35),
            cohort=rng.randint(1, N_COHORTS),
            n_iscritti=rng.randint(5, 60),
            avg_risk=round(rng.uniform(0.05, 0.45), 3),
        ))
    return exam_vars


def count_active_constraints(instance) -> int:
    n_unary = len(instance["unary_constraints"])
    n_binary = len(instance["binary_constraints"])
    n_global = len(instance["global_constraints"])
    return n_unary + n_binary + n_global


def run_experiment():
    print(f"{'N esami':>8} {'Vincoli medi':>13} {'Tempo medio (ms)':>18} "
          f"{'Std (ms)':>10} {'Backtracks medi':>17} {'Timeout':>9}")
    print("-" * 82)

    results = []
    for n in SIZES:
        times_ms, backtracks_list, n_constraints_list, timeouts = [], [], [], 0

        for instance_idx in range(N_INSTANCES_PER_SIZE):
            seed = n * 1000 + instance_idx
            exam_vars = random_exam_vars(n, seed)
            instance = csp.build_csp_instance(exam_vars, room_capacity_per_slot=ROOM_CAPACITY)
            n_constraints_list.append(count_active_constraints(instance))

            solution, run_stats = csp.backtracking_search(
                instance["variables"], instance["domains"],
                instance["unary_constraints"], instance["binary_constraints"],
                instance["constraints_for_var"], instance["global_constraints"],
                cost_fn=instance["cost_fn"], time_limit_s=TIME_LIMIT_S,
                incremental_global_constraints=instance["incremental_global_constraints"],
            )
            times_ms.append(run_stats.elapsed_ms)
            backtracks_list.append(run_stats.backtracks)
            if run_stats.timed_out:
                timeouts += 1

        mean_t, std_t = stats.mean(times_ms), (stats.stdev(times_ms) if len(times_ms) > 1 else 0.0)
        mean_bt = stats.mean(backtracks_list)
        mean_c = stats.mean(n_constraints_list)

        print(f"{n:>8} {mean_c:>13.1f} {mean_t:>18.2f} {std_t:>10.2f} {mean_bt:>17.1f} {timeouts:>9}")
        results.append({
            "n_esami": n, "vincoli_medi": round(mean_c, 1),
            "tempo_medio_ms": round(mean_t, 2), "std_ms": round(std_t, 2),
            "backtracks_medi": round(mean_bt, 1), "timeout_su": f"{timeouts}/{N_INSTANCES_PER_SIZE}",
        })

    return results


if __name__ == "__main__":
    t0 = time.time()
    results = run_experiment()
    print(f"\nTempo totale esperimento: {time.time() - t0:.1f}s")

    import pandas as pd
    out_df = pd.DataFrame(results)
    out_path = Path(__file__).parent / "output" / "csp_scalability.csv"
    out_path.parent.mkdir(exist_ok=True, parents=True)
    out_df.to_csv(out_path, index=False)
    print(f"Risultati salvati in: {out_path}")
