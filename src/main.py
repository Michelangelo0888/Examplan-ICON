"""
main.py
--------
Orchestratore della pipeline sequenziale ExamPlan (Capitolo 2 della
documentazione):

  FASE 1 (Data Loading)      -> pandas carica il CSV degli studenti
  FASE 2 (Logica Ontologica) -> owlready2 + HermiT deducono la Background
                                 Knowledge simbolica (Capitolo 3)
  FASE 3 (Apprendimento ML)  -> ensemble RF/SVM/MLP predice P(success|x')
                                 e filtra gli esami sopra soglia theta (Cap. 4)
  FASE 4 (Ottimizzazione CSP)-> AC-3 + MRV + LCV + Backtracking genera il
                                 calendario ottimale (Capitolo 5)

Esecuzione:
    python3 src/main.py --n-students 60 --theta 0.7 --use-hermit
    python3 src/main.py --n-students 200 --no-hermit      # modalita' rapida
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd

import ontology_manager as om
import ml_pipeline as ml
import csp_scheduler as csp


def parse_args():
    p = argparse.ArgumentParser(description="ExamPlan — pipeline neuro-simbolica per lo scheduling esami")
    p.add_argument("--csv", type=str, default="data/students.csv",
                    help="Path al CSV degli studenti (default: data/students.csv)")
    p.add_argument("--n-students", type=int, default=60,
                    help="Numero di studenti da processare nella demo (default: 60)")
    p.add_argument("--theta", type=float, default=ml.THETA_DEFAULT,
                    help="Soglia decisionale P(success) per procedere al CSP (default: 0.7)")
    p.add_argument("--use-hermit", dest="use_hermit", action="store_true", default=True,
                    help="Usa il reasoner OWL2 DL reale HermiT (default)")
    p.add_argument("--no-hermit", dest="use_hermit", action="store_false",
                    help="Disattiva HermiT e usa il fallback deterministico (molto piu' veloce)")
    p.add_argument("--room-capacity", type=int, default=3,
                    help="Numero massimo di esami concorrenti per slot orario (default: 3)")
    p.add_argument("--time-limit", type=float, default=10.0,
                    help="Tempo limite in secondi per il solver CSP (default: 10s, anytime)")
    p.add_argument("--out", type=str, default="output/schedule.csv",
                    help="Path del file CSV di output con il calendario finale")
    return p.parse_args()


def main():
    args = parse_args()
    t_start = time.time()

    # ---------------- FASE 1: Data Loading ----------------
    print("=" * 70)
    print("FASE 1 — Data Loading (pandas)")
    print("=" * 70)
    df = pd.read_csv(args.csv)
    if args.n_students < len(df):
        df = df.sample(n=args.n_students, random_state=7).reset_index(drop=True)
    print(f"Caricati {len(df)} studenti da {args.csv}")
    t1 = time.time()

    # ---------------- FASE 2: Logica Ontologica ----------------
    print("\n" + "=" * 70)
    print("FASE 2 — Inferenza Ontologica OWL2/SWRL (owlready2 + HermiT)")
    print("=" * 70)
    df_enriched = om.enrich_dataframe(df, use_hermit=args.use_hermit)
    t2 = time.time()
    print(f"Tempo Fase 2: {t2 - t1:.2f}s")

    # ---------------- FASE 3: Apprendimento ML ----------------
    print("\n" + "=" * 70)
    print("FASE 3 — Predizione ML (Random Forest + SVM RBF + MLP, soft-voting)")
    print("=" * 70)
    df_scored, ensemble = ml.predict_success_probability(df_enriched, theta=args.theta)
    n_proceed = int(df_scored["proceeds_to_csp"].sum())
    print(f"Soglia theta = {args.theta}")
    print(f"Esami/iscrizioni con P(success) > theta: {n_proceed} / {len(df_scored)}")
    print(df_scored[["id_studente", "esame_scelto", "p_success", "proceeds_to_csp"]]
          .sort_values("p_success", ascending=False).head(10).to_string(index=False))
    t3 = time.time()
    print(f"Tempo Fase 3: {t3 - t2:.2f}s")

    filtered = df_scored[df_scored["proceeds_to_csp"]]
    if filtered.empty:
        print("\nNessun esame supera la soglia theta: pipeline terminata senza scheduling.")
        return

    # ---------------- FASE 4: Ottimizzazione CSP ----------------
    print("\n" + "=" * 70)
    print("FASE 4 — Scheduling CSP (AC-3 + MRV + LCV + Backtracking)")
    print("=" * 70)
    exam_vars = csp.build_exam_variables(filtered, csp.PREREQ_MAP)
    print(f"Esami distinti da calendarizzare: {len(exam_vars)}")
    for ev in exam_vars:
        print(f"  - {ev.name:28s} intensivo={ev.is_intensive!s:5} "
              f"coorte={ev.cohort} iscritti={ev.n_iscritti:3d} rischio_medio={ev.avg_risk:.2f}")

    instance = csp.build_csp_instance(exam_vars, room_capacity_per_slot=args.room_capacity)
    solution, stats = csp.backtracking_search(
        instance["variables"], instance["domains"],
        instance["unary_constraints"], instance["binary_constraints"],
        instance["constraints_for_var"], instance["global_constraints"],
        cost_fn=instance["cost_fn"], time_limit_s=args.time_limit,
        incremental_global_constraints=instance["incremental_global_constraints"],
    )
    t4 = time.time()
    print(f"\nBacktracks: {stats.backtracks} | Nodi esplorati: {stats.nodes_expanded} | "
          f"Tempo: {stats.elapsed_ms:.1f}ms | Timeout: {stats.timed_out}")

    print("\nCalendario d'esame proposto:")
    print(csp.format_schedule(solution, instance["by_name"]))

    if solution:
        out_rows = []
        day_names = ["Lunedì", "Martedì", "Mercoledì", "Giovedì", "Venerdì"]
        for exam, (day, hour) in solution.items():
            ev = instance["by_name"][exam]
            out_rows.append({
                "esame": exam, "giorno": day_names[day], "ora": f"{hour:02d}:00",
                "intensivo": ev.is_intensive, "coorte": ev.cohort,
                "iscritti": ev.n_iscritti, "rischio_medio": round(ev.avg_risk, 3),
            })
        out_df = pd.DataFrame(out_rows).sort_values(["giorno", "ora"])
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(args.out, index=False)
        print(f"\nCalendario salvato in: {args.out}")

    print(f"\nTempo Fase 4: {t4 - t3:.2f}s")
    print(f"\nTempo totale pipeline: {t4 - t_start:.2f}s")


if __name__ == "__main__":
    main()
