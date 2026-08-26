"""
ml_pipeline.py
---------------
Implementa il Capitolo 4 della documentazione ExamPlan: apprendimento
supervisionato sul vettore arricchito x' = [x_tab, x_bk] e integrazione
della Background Knowledge simbolica dedotta dal modulo ontologico.

Contiene:
  - le feature tabulari e simboliche usate come x'
  - l'ensemble di tre modelli (Random Forest, SVM RBF, MLP) — Sezione 4.2
  - la validazione tramite Repeated Stratified K-Fold CV — Sezione 4.3
  - il confronto RF con/senza Background Knowledge + test di McNemar — Cap. 6.1
  - il filtro sulla soglia decisionale theta — Sezione 4.4
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, brier_score_loss
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

TABULAR_FEATURES = [
    "anno_corso", "cfu_acquisiti", "debito_cfu", "media_ponderata",
    "n_esami_arretrati", "frequenza_pct", "engagement_score",
]
SYMBOLIC_FEATURES = [
    "has_conflict_overlap", "has_overload_risk", "has_missing_prerequisite",
]
TARGET = "esito_superamento"

THETA_DEFAULT = 0.7  # soglia decisionale (Sezione 4.4)


def _feature_matrix(df: pd.DataFrame, use_bk: bool = True):
    cols = TABULAR_FEATURES + (SYMBOLIC_FEATURES if use_bk else [])
    return df[cols].to_numpy(dtype=float), cols


def build_models():
    """Istanzia i tre modelli dell'ensemble con gli iperparametri motivati
    in Sezione 4.2 della documentazione."""
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)

    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", probability=True, random_state=42)),
    ])

    mlp = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=(32,), activation="relu",
                               max_iter=2000, random_state=42)),
    ])

    return {"random_forest": rf, "svm_rbf": svm, "mlp": mlp}


def build_ensemble():
    """VotingClassifier soft-voting sui tre modelli (Sezione 5.3: rete
    predittiva R_ML validata su Stratified 10-Fold)."""
    models = build_models()
    return VotingClassifier(
        estimators=[(k, v) for k, v in models.items()],
        voting="soft",
    )


def repeated_kfold_evaluation(df: pd.DataFrame, use_bk: bool = True,
                               n_splits: int = 10, n_repeats: int = 3,
                               seed: int = 42) -> dict:
    """
    Sezione 4.3: Repeated Stratified K-Fold Cross-Validation (R=3, K=10 ->
    30 run indipendenti) per ciascuno dei tre modelli dell'ensemble.
    Restituisce media e deviazione standard di Accuracy, F1-Score (weighted)
    e Brier Score su tutti i run.
    """
    X, cols = _feature_matrix(df, use_bk=use_bk)
    y = df[TARGET].to_numpy()

    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    models = build_models()

    results = {name: {"accuracy": [], "f1": [], "brier": []} for name in models}

    for train_idx, test_idx in rskf.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        for name, model in models.items():
            # cloniamo per non riutilizzare stato addestrato tra i fold
            from sklearn.base import clone
            m = clone(model)
            m.fit(X_train, y_train)
            y_pred = m.predict(X_test)
            y_proba = m.predict_proba(X_test)[:, 1]

            results[name]["accuracy"].append(accuracy_score(y_test, y_pred))
            results[name]["f1"].append(f1_score(y_test, y_pred, average="weighted", zero_division=0))
            results[name]["brier"].append(brier_score_loss(y_test, y_proba))

    summary = {}
    for name, metrics in results.items():
        summary[name] = {
            metric: (float(np.mean(vals)), float(np.std(vals)))
            for metric, vals in metrics.items()
        }
    return summary


def mcnemar_test(y_true, pred_a, pred_b) -> dict:
    """
    Test di McNemar con correzione di continuita' di Edwards (Sezione 6.1),
    per confrontare due classificatori binari sugli stessi dati (es. Random
    Forest con vs senza Background Knowledge).
    """
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)

    n01 = int(np.sum(correct_a & ~correct_b))   # A corregge errori di B
    n10 = int(np.sum(~correct_a & correct_b))   # B corregge errori di A

    denom = n01 + n10
    if denom == 0:
        chi2 = 0.0
    else:
        chi2 = (abs(n01 - n10) - 1) ** 2 / denom

    return {"n01": n01, "n10": n10, "chi2": float(chi2), "significant_at_0.05": chi2 > 3.84}


def compare_with_without_bk(df: pd.DataFrame, seed: int = 42) -> dict:
    """
    Riproduce il confronto del Capitolo 6.1: Random Forest addestrata con e
    senza Background Knowledge simbolica, valutata su uno split hold-out
    stratificato, con test di McNemar sul guadagno di accuracy.
    """
    from sklearn.model_selection import train_test_split

    idx_train, idx_test = train_test_split(
        df.index, test_size=0.3, stratify=df[TARGET], random_state=seed
    )
    train_df, test_df = df.loc[idx_train], df.loc[idx_test]

    X_train_bk, _ = _feature_matrix(train_df, use_bk=True)
    X_test_bk, _ = _feature_matrix(test_df, use_bk=True)
    X_train_nobk, _ = _feature_matrix(train_df, use_bk=False)
    X_test_nobk, _ = _feature_matrix(test_df, use_bk=False)
    y_train, y_test = train_df[TARGET].to_numpy(), test_df[TARGET].to_numpy()

    rf_bk = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=seed)
    rf_bk.fit(X_train_bk, y_train)
    pred_bk = rf_bk.predict(X_test_bk)

    rf_nobk = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=seed)
    rf_nobk.fit(X_train_nobk, y_train)
    pred_nobk = rf_nobk.predict(X_test_nobk)

    acc_bk = accuracy_score(y_test, pred_bk)
    acc_nobk = accuracy_score(y_test, pred_nobk)
    mcnemar = mcnemar_test(y_test, pred_bk, pred_nobk)

    return {
        "accuracy_with_bk": acc_bk,
        "accuracy_without_bk": acc_nobk,
        "delta_accuracy": acc_bk - acc_nobk,
        "mcnemar": mcnemar,
        "feature_importances_with_bk": dict(zip(
            TABULAR_FEATURES + SYMBOLIC_FEATURES, rf_bk.feature_importances_.round(4)
        )),
    }


def predict_success_probability(df: pd.DataFrame, theta: float = THETA_DEFAULT,
                                 seed: int = 42):
    """
    FASE 3 della pipeline (Capitolo 2.1): addestra l'ensemble (VotingClassifier
    soft-voting) sull'intero dataset arricchito e calcola P(success|x') per
    ogni studente/esame. Applica il filtro sulla soglia theta (Sezione 4.4):
    solo le righe con P(success) > theta procedono alla Fase 4 (CSP).
    """
    X, cols = _feature_matrix(df, use_bk=True)
    y = df[TARGET].to_numpy()

    ensemble = build_ensemble()
    ensemble.fit(X, y)
    proba = ensemble.predict_proba(X)[:, 1]

    out = df.copy()
    out["p_success"] = proba
    out["proceeds_to_csp"] = out["p_success"] > theta
    return out, ensemble


if __name__ == "__main__":
    import sys
    df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "data/students.csv")

    # Assumiamo che il dataset sia gia' arricchito (colonne has_* presenti);
    # se non lo e', le impostiamo a 0 per una demo rapida del solo modulo ML.
    for col in SYMBOLIC_FEATURES:
        if col not in df.columns:
            df[col] = 0

    print("=== Repeated Stratified 10-Fold CV (R=3) — con Background Knowledge ===")
    summary = repeated_kfold_evaluation(df, use_bk=True)
    for name, metrics in summary.items():
        acc_m, acc_s = metrics["accuracy"]
        f1_m, f1_s = metrics["f1"]
        br_m, br_s = metrics["brier"]
        print(f"{name:15s}  Accuracy={acc_m:.3f}±{acc_s:.3f}  "
              f"F1={f1_m:.3f}±{f1_s:.3f}  Brier={br_m:.3f}±{br_s:.3f}")

    print("\n=== Confronto con/senza Background Knowledge + McNemar ===")
    cmp = compare_with_without_bk(df)
    print(f"Accuracy con BK:    {cmp['accuracy_with_bk']:.3f}")
    print(f"Accuracy senza BK:  {cmp['accuracy_without_bk']:.3f}")
    print(f"Delta accuracy:     {cmp['delta_accuracy']:+.3f}")
    print(f"McNemar chi2:       {cmp['mcnemar']['chi2']:.2f} "
          f"(significativo: {cmp['mcnemar']['significant_at_0.05']})")
    print(f"Feature importances (RF con BK): {cmp['feature_importances_with_bk']}")
