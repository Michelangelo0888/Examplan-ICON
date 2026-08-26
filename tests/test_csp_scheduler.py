"""
test_csp_scheduler.py
-----------------------
Test automatici per il modulo csp_scheduler (Capitolo 5). Eseguibili con:
    pytest tests/test_csp_scheduler.py -v
oppure, senza pytest:
    python3 tests/test_csp_scheduler.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import csp_scheduler as csp


def test_ac3_reduces_domain_and_stays_consistent():
    domains = {"A": [8, 11, 14], "B": [8, 11, 14, 17], "C": [8, 11, 14]}
    binary = {
        ("A", "B"): lambda a, b: abs(a - b) >= 3,
        ("B", "C"): lambda b, c: abs(b - c) >= 3,
    }
    reduced, ok = csp.arc_consistency_3(domains, binary)
    assert ok
    assert all(len(v) > 0 for v in reduced.values())


def test_ac3_detects_inconsistency():
    # dominio di B forzato a un solo valore incompatibile con A e C
    domains = {"A": [10], "B": [10], "C": [10]}
    binary = {
        ("A", "B"): lambda a, b: a != b,   # A e B non possono coincidere...
        ("B", "C"): lambda b, c: b != c,   # ...ne' B e C: ma i domini sono singoletti uguali
    }
    reduced, ok = csp.arc_consistency_3(domains, binary)
    assert not ok


def test_backtracking_finds_valid_solution_matching_python_constraint():
    variables = ["Esame_A", "Esame_B", "Esame_C"]
    domains = {
        "Esame_A": [8, 11, 14],
        "Esame_B": [8, 11, 14, 17],
        "Esame_C": [8, 11, 14],
    }
    unary = {"Esame_A": lambda x: x != 8}
    binary = {
        ("Esame_A", "Esame_B"): lambda a, b: abs(a - b) >= 3,
        ("Esame_B", "Esame_C"): lambda b, c: abs(b - c) >= 3,
    }
    constraints_for_var = {
        "Esame_A": [("Esame_B", binary[("Esame_A", "Esame_B")])],
        "Esame_B": [
            ("Esame_A", lambda b, a: abs(a - b) >= 3),
            ("Esame_C", binary[("Esame_B", "Esame_C")]),
        ],
        "Esame_C": [("Esame_B", lambda c, b: abs(b - c) >= 3)],
    }

    solution, stats = csp.backtracking_search(variables, domains, unary, binary, constraints_for_var)
    assert solution is not None
    assert solution["Esame_A"] != 8  # vincolo unario rispettato

    all_solutions = csp.solve_with_python_constraint(domains, unary, binary)
    assert solution in all_solutions, "la soluzione del backtracking deve essere fra quelle valide del solver di riferimento"


def test_room_capacity_incremental_pruning_respected():
    exam_vars = [
        csp.ExamVar(name=f"Esame_{i}", is_intensive=False, cohort=1, n_iscritti=1, avg_risk=0.1)
        for i in range(6)
    ]
    instance = csp.build_csp_instance(exam_vars, room_capacity_per_slot=2)
    solution, stats = csp.backtracking_search(
        instance["variables"], instance["domains"],
        instance["unary_constraints"], instance["binary_constraints"],
        instance["constraints_for_var"], instance["global_constraints"],
        cost_fn=instance["cost_fn"], time_limit_s=5.0,
        incremental_global_constraints=instance["incremental_global_constraints"],
    )
    assert solution is not None
    counts = {}
    for slot in solution.values():
        counts[slot] = counts.get(slot, 0) + 1
    assert all(c <= 2 for c in counts.values()), "nessuno slot deve superare la capienza aula"


def test_intensive_exam_never_scheduled_in_evening():
    exam_vars = [
        csp.ExamVar(name="Intensivo1", is_intensive=True, cohort=1, n_iscritti=1, avg_risk=0.2),
        csp.ExamVar(name="Normale1", is_intensive=False, cohort=1, n_iscritti=1, avg_risk=0.2),
    ]
    instance = csp.build_csp_instance(exam_vars, room_capacity_per_slot=3)
    solution, stats = csp.backtracking_search(
        instance["variables"], instance["domains"],
        instance["unary_constraints"], instance["binary_constraints"],
        instance["constraints_for_var"], instance["global_constraints"],
        cost_fn=instance["cost_fn"], time_limit_s=5.0,
        incremental_global_constraints=instance["incremental_global_constraints"],
    )
    assert solution is not None
    assert solution["Intensivo1"][1] not in csp.EVENING_HOURS


def test_prerequisite_ordering_respected():
    exam_vars = [
        csp.ExamVar(name="AnalisiMatematica1", is_intensive=False, cohort=1, n_iscritti=1, avg_risk=0.1),
        csp.ExamVar(name="AnalisiMatematica2", is_intensive=True, cohort=1, n_iscritti=1, avg_risk=0.1),
    ]
    instance = csp.build_csp_instance(exam_vars, room_capacity_per_slot=3)
    solution, stats = csp.backtracking_search(
        instance["variables"], instance["domains"],
        instance["unary_constraints"], instance["binary_constraints"],
        instance["constraints_for_var"], instance["global_constraints"],
        cost_fn=instance["cost_fn"], time_limit_s=5.0,
        incremental_global_constraints=instance["incremental_global_constraints"],
    )
    assert solution is not None
    day_prereq = solution["AnalisiMatematica1"][0]
    day_dependent = solution["AnalisiMatematica2"][0]
    assert day_prereq < day_dependent, "AnalisiMatematica2 deve essere calendarizzata dopo AnalisiMatematica1"


if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    passed, failed = 0, 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {t.__name__}: {e}")
            failed += 1
    print(f"\n{passed} passati, {failed} falliti su {len(tests)} test")
    sys.exit(1 if failed else 0)
