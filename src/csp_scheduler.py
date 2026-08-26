"""
csp_scheduler.py
------------------
Implementa il Capitolo 5 della documentazione ExamPlan: formalizzazione del
problema di scheduling degli appelli come CSP (X, D, C) e sua risoluzione
tramite AC-3 (preprocessing) + MRV (ordinamento variabili) + LCV
(ordinamento valori) + Backtracking con Forward Checking, con un layer di
Branch-and-Bound "anytime" per la componente di costo soft (Sezione 5.3/5.9).

Come discusso in Sezione 5.4: python-constraint non implementa nativamente
MRV/LCV/AC-3, quindi queste euristiche sono implementate qui come layer
esterno al solver (solve_with_python_constraint() e' fornita a scopo di
validazione incrociata su istanze piccole, si veda Sezione 5.4.1).
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

DAYS = list(range(5))                      # 5 giorni di sessione (0=Lun ... 4=Ven)
HOURS = [8, 9, 11, 13, 15, 17, 19]          # 7 fasce orarie giornaliere (coerente con Cap. 1.1/1.4)
EVENING_HOURS = {17, 19}                    # fasce penalizzate dal vincolo soft (Sez. 5.2)
MIN_GAP_DAYS_SAME_COHORT = 1                # Delta_min tra esami della stessa coorte


# --------------------------------------------------------------------- #
#  Euristiche generiche: AC-3, MRV, LCV, Backtracking con Forward Check #
#  (riflettono 1:1 lo pseudocodice della Sezione 5.4.1 della documenta- #
#  zione, parametrizzate su domini/vincoli generici)                    #
# --------------------------------------------------------------------- #

def arc_consistency_3(domains: dict, binary_constraints: dict):
    """
    AC-3 (Arc Consistency): riduce i domini rimuovendo i valori che non
    hanno supporto in almeno un vincolo binario con le variabili vicine.

    domains: dict {var: [value, ...]}
    binary_constraints: dict {(var1, var2): callable(v1, v2) -> bool}
    """
    domains_reduced = {var: list(vals) for var, vals in domains.items()}
    queue = [(v1, v2) for v1 in domains_reduced for v2 in domains_reduced if v1 != v2]

    while queue:
        xi, xj = queue.pop(0)
        constraint = binary_constraints.get((xi, xj)) or binary_constraints.get((xj, xi))
        if constraint is None:
            continue

        flip = (xi, xj) not in binary_constraints  # se il vincolo e' definito (xj, xi)
        revised = False
        for vi in list(domains_reduced[xi]):
            has_support = any(
                constraint(vi, vj) if not flip else constraint(vj, vi)
                for vj in domains_reduced[xj]
            )
            if not has_support:
                domains_reduced[xi].remove(vi)
                revised = True

        if not domains_reduced[xi]:
            return domains_reduced, False

        if revised:
            for xk in domains_reduced:
                if xk not in (xi, xj):
                    queue.append((xk, xi))

    return domains_reduced, True


def select_unassigned_variable_mrv(assignment: dict, domains: dict):
    """MRV: seleziona la variabile non assegnata con dominio piu' piccolo."""
    unassigned = [v for v in domains if v not in assignment]
    if not unassigned:
        return None
    return min(unassigned, key=lambda v: len(domains[v]))


def order_domain_values_lcv(var, assignment: dict, domains: dict,
                             constraints_for_var: dict, cost_fn=None):
    """
    LCV: ordina i valori del dominio di `var` preferendo quelli che
    eliminano meno opzioni dalle variabili non ancora assegnate.
    Se `cost_fn` e' fornita, a parita' di conflitti si preferisce il
    valore a costo (soft) minore, per orientare la ricerca "anytime"
    verso soluzioni di buona qualita' fin da subito (Sezione 5.9).
    """
    unassigned = {v for v in domains if v not in assignment}

    def count_conflicts(value):
        conflicts = 0
        for other_var, constraint_func in constraints_for_var.get(var, []):
            if other_var in unassigned:
                for other_value in domains[other_var]:
                    if not constraint_func(value, other_value):
                        conflicts += 1
        return conflicts

    def sort_key(value):
        soft = cost_fn(var, value) if cost_fn else 0.0
        return (count_conflicts(value), soft)

    return sorted(domains[var], key=sort_key)


@dataclass
class SearchStats:
    backtracks: int = 0
    nodes_expanded: int = 0
    elapsed_ms: float = 0.0
    timed_out: bool = False


def backtracking_search(variables, domains, unary_constraints, binary_constraints,
                         constraints_for_var, global_constraints=None,
                         cost_fn=None, time_limit_s: float = 10.0,
                         incremental_global_constraints=None):
    """
    Backtracking con Forward Checking, ordinamento MRV/LCV e comportamento
    "anytime": se il tempo limite viene raggiunto, restituisce la migliore
    soluzione completa trovata fino a quel momento (Sezione 5.7, punto 5).

    global_constraints: lista di funzioni f(assignment_completo) -> bool,
    per vincoli n-ari (es. capienza aula per slot, Sezione 5.2/5.6).
    """
    global_constraints = global_constraints or []
    stats = SearchStats()
    start = time.time()
    best_solution = {"assignment": None, "cost": float("inf")}
    stop_flag = {"stop": False}

    # Lower bound globale sul costo: per ogni variabile il costo minimo
    # possibile e' cost_fn(var, <slot non serale>) (nessuna penalita' soft).
    # Se una soluzione completa raggiunge questo bound, e' garantita ottima
    # e la ricerca puo' terminare immediatamente (Sezione 5.5/5.9).
    lower_bound = 0.0
    if cost_fn is not None:
        for var in variables:
            lower_bound += min(cost_fn(var, val) for val in domains[var])

    def deadline_hit():
        return (time.time() - start) > time_limit_s

    def is_globally_consistent(assignment):
        if len(assignment) < len(variables):
            return True  # controlliamo i vincoli globali solo a fine assegnamento
        return all(g(assignment) for g in global_constraints)

    def evaluate_cost(assignment):
        if cost_fn is None:
            return 0.0
        return sum(cost_fn(v, val) for v, val in assignment.items())

    def backtrack(assignment, domains_local, partial_cost=0.0):
        stats.nodes_expanded += 1
        if stop_flag["stop"]:
            return
        if deadline_hit():
            stats.timed_out = True
            return

        # Branch-and-bound: pota il ramo se il costo parziale gia' eguaglia
        # o supera il costo della migliore soluzione completa trovata finora
        # (Sezione 5.5: "un bound inferiore b permette di troncare rami con
        # costo parziale > b, accelerando la ricerca ottimale")
        if cost_fn is not None and partial_cost >= best_solution["cost"]:
            return

        if len(assignment) == len(variables):
            if is_globally_consistent(assignment):
                cost = evaluate_cost(assignment)
                if cost < best_solution["cost"]:
                    best_solution["assignment"] = dict(assignment)
                    best_solution["cost"] = cost
                    if cost_fn is not None and cost <= lower_bound + 1e-9:
                        stop_flag["stop"] = True  # ottimo globale raggiunto
            return

        var = select_unassigned_variable_mrv(assignment, domains_local)
        for value in order_domain_values_lcv(var, assignment, domains_local,
                                              constraints_for_var, cost_fn):
            if stop_flag["stop"]:
                return
            if deadline_hit():
                stats.timed_out = True
                return

            if var in unary_constraints and not unary_constraints[var](value):
                continue

            value_cost = cost_fn(var, value) if cost_fn is not None else 0.0
            if cost_fn is not None and partial_cost + value_cost >= best_solution["cost"]:
                continue

            # Vincoli globali incrementali (es. capienza aula): verificati
            # non appena la variabile viene assegnata, non solo a fine
            # ricerca, per potare i rami infeasible il prima possibile
            # (altrimenti, con vincoli n-ari verificati solo sull'assegna-
            # mento completo, la ricerca degenera esplorando esaustivamente
            # rami che falliranno comunque alla foglia).
            if incremental_global_constraints:
                assignment[var] = value
                incrementally_ok = all(g(assignment) for g in incremental_global_constraints)
                if not incrementally_ok:
                    del assignment[var]
                    stats.backtracks += 1
                    continue
                del assignment[var]

            # Forward checking: verifica che ogni variabile non assegnata
            # mantenga almeno un valore di supporto compatibile
            consistent = True
            pruned = {}
            for other_var in domains_local:
                if other_var == var or other_var in assignment:
                    continue
                constraint = binary_constraints.get((var, other_var))
                flip = False
                if constraint is None:
                    constraint = binary_constraints.get((other_var, var))
                    flip = True
                if constraint is None:
                    continue
                remaining = [
                    ov for ov in domains_local[other_var]
                    if (constraint(value, ov) if not flip else constraint(ov, value))
                ]
                if not remaining:
                    consistent = False
                    break
                if len(remaining) < len(domains_local[other_var]):
                    pruned[other_var] = domains_local[other_var]
                    domains_local[other_var] = remaining

            if consistent:
                assignment[var] = value
                backtrack(assignment, domains_local, partial_cost + value_cost)
                del assignment[var]
            else:
                stats.backtracks += 1

            for other_var, old_domain in pruned.items():
                domains_local[other_var] = old_domain

    domains_ac3, is_consistent = arc_consistency_3(domains, binary_constraints)
    if not is_consistent:
        stats.elapsed_ms = (time.time() - start) * 1000
        return None, stats

    backtrack({}, {v: list(vals) for v, vals in domains_ac3.items()}, 0.0)
    stats.elapsed_ms = (time.time() - start) * 1000
    return best_solution["assignment"], stats


def solve_with_python_constraint(domains: dict, unary_constraints: dict,
                                  binary_constraints: dict):
    """
    Integrazione di validazione con la libreria python-constraint (Sezione
    5.4), da usare su istanze piccole per confermare che le soluzioni del
    backtracking custom siano effettivamente feasible.
    """
    from constraint import Problem

    problem = Problem()
    for var, domain in domains.items():
        problem.addVariable(var, domain)
    for var, cf in unary_constraints.items():
        problem.addConstraint(cf, (var,))
    for (v1, v2), cf in binary_constraints.items():
        problem.addConstraint(cf, (v1, v2))

    return problem.getSolutions()


# --------------------------------------------------------------------- #
#  Costruzione dell'istanza CSP a partire dagli esami filtrati dalla ML #
# --------------------------------------------------------------------- #

@dataclass
class ExamVar:
    name: str
    is_intensive: bool
    cohort: int              # anno_corso prevalente tra gli iscritti
    n_iscritti: int
    avg_risk: float          # R_ML medio = 1 - P(success) medio


def build_exam_variables(filtered_df, prerequisites: dict) -> list[ExamVar]:
    """Aggrega gli studenti/esami filtrati dalla Fase 3 (ML) in variabili
    CSP a livello di singolo esame (analogo a Drug_A/Drug_B/Drug_C nella
    documentazione originale)."""
    exam_vars = []
    for exam_name, group in filtered_df.groupby("esame_scelto"):
        exam_vars.append(ExamVar(
            name=exam_name,
            is_intensive=bool(group["is_intensive_flag"].iloc[0]),
            cohort=int(group["anno_corso"].mode().iloc[0]),
            n_iscritti=len(group),
            avg_risk=float(1.0 - group["p_success"].mean()),
        ))
    return exam_vars


def build_csp_instance(exam_vars: list[ExamVar], room_capacity_per_slot: int = 3,
                        lambda_risk: float = 5.0, lambda_evening: float = 2.0):
    """
    Costruisce (X, D, C) per il problema di scheduling (Sezione 5.1):
      - X: un esame per variabile
      - D: coppie (giorno, ora) ammissibili
      - C_H: propedeuticita' (ordine temporale), non-sovrapposizione tra
             esami della stessa coorte, capienza aula per slot
      - Costo soft: L(v) = lambda_risk * R_ML(v) + lambda_evening * penalita' serale
    """
    variables = [ev.name for ev in exam_vars]
    by_name = {ev.name: ev for ev in exam_vars}

    all_slots = [(d, h) for d in DAYS for h in HOURS]
    domains = {name: list(all_slots) for name in variables}

    # --- Vincoli unari: esami intensivi evitano le fasce serali (hard) ---
    unary_constraints = {}
    for ev in exam_vars:
        if ev.is_intensive:
            unary_constraints[ev.name] = (lambda slot: slot[1] not in EVENING_HOURS)

    # --- Vincoli binari ---
    binary_constraints = {}
    constraints_for_var = {name: [] for name in variables}

    def add_binary(v1, v2, fn):
        binary_constraints[(v1, v2)] = fn
        constraints_for_var.setdefault(v1, []).append((v2, fn))
        constraints_for_var.setdefault(v2, []).append((v1, lambda a, b: fn(b, a)))

    for a, b in itertools.combinations(variables, 2):
        ea, eb = by_name[a], by_name[b]

        # stessa coorte -> niente stesso slot, e se entrambi intensivi
        # richiede almeno MIN_GAP_DAYS_SAME_COHORT giorni di distanza
        if ea.cohort == eb.cohort:
            if ea.is_intensive and eb.is_intensive:
                add_binary(a, b, lambda s1, s2: abs(s1[0] - s2[0]) >= MIN_GAP_DAYS_SAME_COHORT)
            else:
                add_binary(a, b, lambda s1, s2: s1 != s2)

        # propedeuticita': se b richiede a, allora giorno(a) < giorno(b)
        if PREREQ_MAP.get(b) == a:
            add_binary(a, b, lambda s1, s2: s1[0] < s2[0])
        if PREREQ_MAP.get(a) == b:
            add_binary(b, a, lambda s1, s2: s1[0] < s2[0])

    # --- Vincolo globale (n-ario): capienza aula per slot ---
    # Versione "finale" (su assegnamento completo) e versione incrementale
    # (valutabile anche su assegnamenti parziali, monotona: se viola la
    # capienza con k variabili assegnate, la violera' anche a fine ricerca)
    def room_capacity_constraint(assignment):
        counts = {}
        for var, slot in assignment.items():
            counts[slot] = counts.get(slot, 0) + 1
        return all(c <= room_capacity_per_slot for c in counts.values())

    global_constraints = [room_capacity_constraint]
    incremental_global_constraints = [room_capacity_constraint]

    # --- Funzione di costo soft L(v) (Sezione 5.3) ---
    def cost_fn(var, slot):
        ev = by_name[var]
        evening_penalty = lambda_evening if slot[1] in EVENING_HOURS else 0.0
        return lambda_risk * ev.avg_risk + evening_penalty

    return {
        "variables": variables,
        "domains": domains,
        "unary_constraints": unary_constraints,
        "binary_constraints": binary_constraints,
        "constraints_for_var": constraints_for_var,
        "global_constraints": global_constraints,
        "incremental_global_constraints": incremental_global_constraints,
        "cost_fn": cost_fn,
        "by_name": by_name,
    }


# Mappa nome_esame -> nome_esame_propedeutico (coerente con Sezione 3.3/Cap.
# generate_dataset.py); e' un modulo-level default sovrascrivibile da main.py
PREREQ_MAP = {
    "AnalisiMatematica2": "AnalisiMatematica1",
    "Fisica2": "Fisica1",
    "ProgrammazioneII": "ProgrammazioneI",
    "Reti di Calcolatori": "ProgrammazioneII",
}


def format_schedule(assignment: dict, by_name: dict) -> str:
    if assignment is None:
        return "Nessuna soluzione trovata entro il tempo limite."
    day_names = ["Lunedì", "Martedì", "Mercoledì", "Giovedì", "Venerdì"]
    lines = []
    for exam, (day, hour) in sorted(assignment.items(), key=lambda kv: kv[1]):
        ev = by_name[exam]
        flag = " [INTENSIVO]" if ev.is_intensive else ""
        lines.append(f"  {day_names[day]:10s} {hour:02d}:00  —  {exam}{flag}  "
                      f"(iscritti: {ev.n_iscritti}, rischio medio: {ev.avg_risk:.2f})")
    return "\n".join(lines)


if __name__ == "__main__":
    # Esempio concreto analogo alla Sezione 5.4.1 della documentazione,
    # usato come test di validazione rapida del solver.
    variables = ["Esame_A", "Esame_B", "Esame_C"]
    domains = {
        "Esame_A": [8, 11, 14],
        "Esame_B": [8, 11, 14, 17],
        "Esame_C": [8, 11, 14],
    }
    unary_constraints = {"Esame_A": lambda x: x != 8}
    binary_constraints = {
        ("Esame_A", "Esame_B"): lambda a, b: abs(a - b) >= 3,
        ("Esame_B", "Esame_C"): lambda b, c: abs(b - c) >= 3,
    }
    constraints_for_var = {
        "Esame_A": [("Esame_B", binary_constraints[("Esame_A", "Esame_B")])],
        "Esame_B": [
            ("Esame_A", lambda b, a: abs(a - b) >= 3),
            ("Esame_C", binary_constraints[("Esame_B", "Esame_C")]),
        ],
        "Esame_C": [("Esame_B", lambda c, b: abs(b - c) >= 3)],
    }

    print("=== AC-3 Preprocessing ===")
    reduced, ok = arc_consistency_3(domains, binary_constraints)
    print(reduced, "consistente:", ok)

    print("\n=== Backtracking Search (MRV + LCV + FC) ===")
    solution, stats = backtracking_search(
        variables, domains, unary_constraints, binary_constraints, constraints_for_var
    )
    print("Soluzione:", solution)
    print("Stats:", stats)

    print("\n=== Validazione incrociata con python-constraint ===")
    solutions = solve_with_python_constraint(domains, unary_constraints, binary_constraints)
    print(f"{len(solutions)} soluzioni trovate; la prima e':", solutions[0] if solutions else None)
    assert solution in solutions, "La soluzione del backtracking custom deve essere fra quelle valide!"
    print("OK: la soluzione custom e' presente tra quelle di python-constraint.")
