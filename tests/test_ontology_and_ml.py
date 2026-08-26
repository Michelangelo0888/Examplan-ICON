"""
test_ontology_and_ml.py
-------------------------
Test automatici per ontology_manager.py (in modalita' fallback, per essere
veloci e non richiedere la JVM/HermiT in CI) e per ml_pipeline.py.

Eseguibili con:
    pytest tests/test_ontology_and_ml.py -v
oppure:
    python3 tests/test_ontology_and_ml.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import ontology_manager as om
import ml_pipeline as ml


def test_overload_rule_threshold():
    assert om._apply_overload_rule(50.0) is True
    assert om._apply_overload_rule(45.0) is False  # soglia stretta: > 45, non >=
    assert om._apply_overload_rule(10.0) is False


def test_fallback_rule_conflict_overlap():
    row = pd.Series({
        "id_studente": "T1", "esame_scelto": "Fisica2", "condizione": "OverlapCondition",
        "is_intensive_flag": True, "missing_prerequisite_flag": False, "debito_cfu": 10.0,
    })
    facts = om._apply_rules_python_fallback(row)
    assert facts.has_conflict_overlap is True
    assert facts.has_overload_risk is False
    assert facts.reasoning_active is False


def test_fallback_rule_no_conflict_when_not_intensive():
    row = pd.Series({
        "id_studente": "T2", "esame_scelto": "DirittoAmministrativo", "condizione": "OverlapCondition",
        "is_intensive_flag": False, "missing_prerequisite_flag": False, "debito_cfu": 10.0,
    })
    facts = om._apply_rules_python_fallback(row)
    assert facts.has_conflict_overlap is False


def test_enrich_dataframe_adds_expected_columns():
    df = pd.DataFrame([
        {"id_studente": "T1", "esame_scelto": "Fisica2", "condizione": "OverlapCondition",
         "is_intensive_flag": True, "missing_prerequisite_flag": False, "debito_cfu": 50.0},
        {"id_studente": "T2", "esame_scelto": "Fisica1", "condizione": "SessioneRegolare",
         "is_intensive_flag": False, "missing_prerequisite_flag": False, "debito_cfu": 5.0},
    ])
    enriched = om.enrich_dataframe(df, use_hermit=False, verbose=False)
    for col in ["has_conflict_overlap", "has_overload_risk", "has_missing_prerequisite"]:
        assert col in enriched.columns
    assert enriched.loc[0, "has_conflict_overlap"] == 1
    assert enriched.loc[0, "has_overload_risk"] == 1
    assert enriched.loc[1, "has_conflict_overlap"] == 0


def test_ml_predict_success_probability_adds_columns():
    df = pd.DataFrame({
        "anno_corso": [1, 2, 3, 4, 5] * 6,
        "cfu_acquisiti": [10, 40, 90, 140, 170] * 6,
        "debito_cfu": [5, 10, 15, 20, 25] * 6,
        "media_ponderata": [24, 25, 26, 27, 28] * 6,
        "n_esami_arretrati": [3, 2, 1, 1, 0] * 6,
        "frequenza_pct": [50, 60, 70, 80, 90] * 6,
        "engagement_score": [40, 50, 60, 70, 80] * 6,
        "has_conflict_overlap": [0, 0, 1, 0, 0] * 6,
        "has_overload_risk": [1, 0, 0, 0, 0] * 6,
        "has_missing_prerequisite": [0, 0, 0, 0, 0] * 6,
        "esito_superamento": [0, 1, 1, 1, 1] * 6,
    })
    scored, ensemble = ml.predict_success_probability(df, theta=0.5)
    assert "p_success" in scored.columns
    assert "proceeds_to_csp" in scored.columns
    assert scored["p_success"].between(0, 1).all()


def test_mcnemar_test_basic_properties():
    import numpy as np
    y_true = np.array([1, 1, 0, 0, 1, 0, 1, 0, 1, 0])
    pred_a = np.array([1, 1, 0, 0, 1, 0, 1, 0, 1, 1])  # 1 errore
    pred_b = np.array([1, 0, 0, 1, 1, 0, 0, 0, 1, 1])  # 3 errori
    result = ml.mcnemar_test(y_true, pred_a, pred_b)
    assert result["n01"] >= 0 and result["n10"] >= 0
    assert isinstance(result["significant_at_0.05"], bool)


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
        except Exception as e:
            print(f"ERROR {t.__name__}: {type(e).__name__}: {e}")
            failed += 1
    print(f"\n{passed} passati, {failed} falliti su {len(tests)} test")
    sys.exit(1 if failed else 0)
