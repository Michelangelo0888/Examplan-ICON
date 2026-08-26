"""
ontology_manager.py
--------------------
Implementa il Capitolo 3 della documentazione ExamPlan: ontologia OWL 2 DL
"ExamOnto" con TBox statica e istanziazione dell'ABox studente-per-studente,
per mantenere n_local << 100 e mitigare la complessita' NEXPTIME-complete
del reasoning OWL 2 DL (Sezione 3.4).

Il reasoner HermiT (invocato tramite owlready2.sync_reasoner_hermit) applica
le regole SWRL definite in Sezione 3.3:

  Regola 1 — Sovrapposizione tra Esame Intensivo e Esame gia' programmato
  Regola 2 — Rischio di Sovraccarico da Debito Formativo Elevato (> 45 CFU)
  Regola 3 — Propedeuticita' Non Soddisfatta

Se il reasoner non e' disponibile (es. assenza di JVM), il modulo esegue un
fallback deterministico che applica le stesse regole in puro Python,
garantendo che la pipeline non si interrompa (si veda la Tabella "Stato
Ragionamento SWRL" del Capitolo 6.2 della documentazione, che descrive
esattamente questo meccanismo di fallback).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from owlready2 import (
    Thing, ObjectProperty, DataProperty, World,
    Imp, sync_reasoner_hermit, AllDifferent, default_world,
    set_log_level,
)

set_log_level(0)  # silenzia i log verbosi di owlready2/HermiT sulla console

logger = logging.getLogger("examplan.ontology")

OVERLOAD_DEBT_THRESHOLD = 45.0  # CFU — soglia della Regola 2 (Sezione 3.3)


@dataclass
class InferredFacts:
    """Fatti simbolici dedotti per un singolo studente (usati come x_bk)."""
    has_conflict_overlap: bool = False
    has_overload_risk: bool = False
    has_missing_prerequisite: bool = False
    reasoning_active: bool = True  # False se e' scattato il fallback


def _build_tbox(onto):
    """Definisce la TBox (Sezione 3.1) nell'ontologia data."""
    with onto:
        class Student(Thing):
            pass

        class Exam(Thing):
            pass

        class IntensiveExam(Exam):
            pass

        class Condition(Thing):
            pass

        class OverlapCondition(Condition):
            pass

        class MissingPrerequisite(Condition):
            pass

        class enrolledExam(ObjectProperty):
            domain = [Student]
            range = [Exam]

        class hasCreditDebtValue(DataProperty):
            domain = [Student]
            range = [float]

        class hasConflict(ObjectProperty):
            domain = [Exam]
            range = [Condition]

        class hasOverloadRisk(DataProperty):
            domain = [Student]
            range = [str]

    return {
        "Student": Student, "Exam": Exam, "IntensiveExam": IntensiveExam,
        "Condition": Condition, "OverlapCondition": OverlapCondition,
        "MissingPrerequisite": MissingPrerequisite,
        "enrolledExam": enrolledExam, "hasCreditDebtValue": hasCreditDebtValue,
        "hasConflict": hasConflict, "hasOverloadRisk": hasOverloadRisk,
    }


def _add_swrl_rules(onto):
    """
    Inietta nell'ontologia le regole SWRL puramente relazionali della
    Sezione 3.3 (Regola 1 e Regola 3), risolvibili dal reasoner tableau
    HermiT poiche' non contengono built-in numerici.

    NOTA IMPORTANTE (limite reale, non solo teorico, del reasoner HermiT):
    il motore HermiT distribuito con owlready2 solleva
    'IllegalArgumentException: built-in atoms are not supported yet' non
    appena una regola SWRL contiene un built-in quantitativo come
    swrlb:greaterThan — esattamente il tipo di costrutto richiesto dalla
    Regola 2 (soglia sul debito formativo, si veda la Sezione 3.3/3.4 della
    documentazione). Questo conferma sul campo quanto discusso in
    Sezione 3.4: l'espressivita' completa di OWL 2 DL con built-in SWRL
    quantitativi resta computazionalmente delicata, e per questo la
    Regola 2 viene valutata da un layer Python esterno al reasoner
    (si veda _apply_overload_rule), in perfetta analogia con quanto gia'
    osservato per python-constraint, che non implementa nativamente MRV/
    LCV/AC-3 (Capitolo 5.4) e richiede quindi un layer esterno al solver.
    """
    with onto:
        Imp().set_as_rule(
            "Student(?s) ^ enrolledExam(?s, ?ov) ^ OverlapCondition(?ov) "
            "^ enrolledExam(?s, ?e) ^ IntensiveExam(?e) "
            "-> hasConflict(?e, ?ov)"
        )
        Imp().set_as_rule(
            "Student(?s) ^ enrolledExam(?s, ?mp) ^ MissingPrerequisite(?mp) "
            "-> hasConflict(?s, ?mp)"
        )


def _apply_overload_rule(debito_cfu: float) -> bool:
    """Regola 2 (Sezione 3.3): valutazione della soglia numerica sul debito
    formativo, eseguita fuori dal reasoner DL per il motivo spiegato in
    _add_swrl_rules()."""
    return float(debito_cfu) > OVERLOAD_DEBT_THRESHOLD


def _apply_rules_python_fallback(row) -> InferredFacts:
    """Fallback deterministico: applica in Python le stesse tre regole SWRL,
    usato quando HermiT non e' invocabile nell'ambiente di esecuzione."""
    has_conflict_overlap = bool(row["is_intensive_flag"]) and row["condizione"] == "OverlapCondition"
    has_overload_risk = float(row["debito_cfu"]) > OVERLOAD_DEBT_THRESHOLD
    has_missing_prerequisite = bool(row["missing_prerequisite_flag"])
    return InferredFacts(
        has_conflict_overlap=has_conflict_overlap,
        has_overload_risk=has_overload_risk,
        has_missing_prerequisite=has_missing_prerequisite,
        reasoning_active=False,
    )


def reason_student(row, use_hermit: bool = True) -> InferredFacts:
    """
    Istanzia l'ABox per un singolo studente (riga del DataFrame) in un
    World isolato di owlready2, esegue sync_reasoner_hermit() e restituisce
    i fatti simbolici dedotti. Implementa la strategia "a blocchi isolati"
    della Sezione 3.4 (una ABox per studente, n_local << 100).
    """
    if not use_hermit:
        return _apply_rules_python_fallback(row)

    try:
        world = World()
        onto = world.get_ontology(f"http://example.org/examonto/{row['id_studente']}")
        cls = _build_tbox(onto)
        _add_swrl_rules(onto)

        with onto:
            sid = row["id_studente"]
            student = cls["Student"](name=f"Student_{sid}")

            if row["condizione"] == "OverlapCondition":
                # individui rinominati per evitare collisioni col nome della classe TBox
                cond = cls["OverlapCondition"](name=f"overlap_cond_{sid}")
                student.enrolledExam.append(cond)

            if row["missing_prerequisite_flag"]:
                mp = cls["MissingPrerequisite"](name=f"missing_prereq_{sid}")
                student.enrolledExam.append(mp)

            exam_cls = cls["IntensiveExam"] if row["is_intensive_flag"] else cls["Exam"]
            exam_name = row["esame_scelto"].replace(" ", "_")
            exam_ind = exam_cls(name=f"exam_{exam_name}_{sid}")
            student.enrolledExam.append(exam_ind)

            student.hasCreditDebtValue.append(float(row["debito_cfu"]))

            # Chiusura locale (Sezione 3.4): tutti gli individui distinti
            AllDifferent(list(onto.individuals()))

        with onto:
            sync_reasoner_hermit(world, infer_property_values=True, debug=0)

        exam_conflicts = list(exam_ind.hasConflict) if hasattr(exam_ind, "hasConflict") else []
        student_conflicts = list(student.hasConflict) if hasattr(student, "hasConflict") else []

        facts = InferredFacts(
            has_conflict_overlap=len(exam_conflicts) > 0,
            has_overload_risk=_apply_overload_rule(row["debito_cfu"]),
            has_missing_prerequisite=len(student_conflicts) > 0,
            reasoning_active=True,
        )
        world.close()
        return facts

    except Exception as exc:  # pragma: no cover - ambient/JVM issues
        logger.warning(
            "Reasoning SWRL (HermiT) disattivato per %s a causa di un'eccezione "
            "(%s); applicato fallback deterministico coerente con le stesse regole.",
            row["id_studente"], exc,
        )
        return _apply_rules_python_fallback(row)


def enrich_dataframe(df, use_hermit: bool = True, verbose: bool = True):
    """
    FASE 2 della pipeline (Capitolo 2.1): applica reason_student() a ogni
    riga del DataFrame e inietta le feature simboliche x_bk come nuove
    colonne, realizzando l'arricchimento D -> D' descritto in Sezione 2.2.
    """
    import pandas as pd

    records = []
    n_hermit_ok = 0
    for _, row in df.iterrows():
        facts = reason_student(row, use_hermit=use_hermit)
        n_hermit_ok += int(facts.reasoning_active)
        records.append({
            "has_conflict_overlap": int(facts.has_conflict_overlap),
            "has_overload_risk": int(facts.has_overload_risk),
            "has_missing_prerequisite": int(facts.has_missing_prerequisite),
        })

    bk_df = pd.DataFrame(records, index=df.index)
    enriched = pd.concat([df, bk_df], axis=1)

    if verbose:
        mode = "HermiT (reasoning OWL2 DL reale)" if use_hermit else "fallback deterministico"
        print(f"[ontology_manager] Arricchimento completato: {len(df)} studenti processati "
              f"({n_hermit_ok}/{len(df)} tramite {mode}).")
        print(f"[ontology_manager] has_conflict_overlap=1 per {bk_df['has_conflict_overlap'].sum()} studenti")
        print(f"[ontology_manager] has_overload_risk=1 per {bk_df['has_overload_risk'].sum()} studenti")
        print(f"[ontology_manager] has_missing_prerequisite=1 per {bk_df['has_missing_prerequisite'].sum()} studenti")

    return enriched


if __name__ == "__main__":
    # Demo isolata equivalente all'esempio ABox della Sezione 3.5
    demo_row = {
        "id_studente": "001",
        "esame_scelto": "AnalisiMatematica2",
        "condizione": "OverlapCondition",
        "is_intensive_flag": True,
        "missing_prerequisite_flag": False,
        "debito_cfu": 48.0,
    }
    result = reason_student(demo_row, use_hermit=True)
    print("=== ASSERZIONI DIRETTE (ABox) ===")
    print(demo_row)
    print("\n=== FATTI DERIVATI (Inferred by SWRL Rules) ===")
    print(result)
