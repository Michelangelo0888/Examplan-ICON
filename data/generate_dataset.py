"""
generate_dataset.py
--------------------
Genera un dataset sintetico ma realistico di carriere studentesche, da usare
come input per la pipeline ExamPlan (Capitolo 2 della documentazione).

Le feature tabulari generate rispecchiano il vettore di stato accademico
x_p(t) definito nella documentazione (Capitolo 1.2.3):

    x_p(t) = [cfu_acquisiti, media_ponderata, n_esami_arretrati,
              frequenza_pct, indice_regolarita, debito_cfu, engagement_score]

Alcuni studenti vengono generati con condizioni "critiche" note (debito
formativo elevato, sovrapposizione esami, propedeuticita' non soddisfatta)
in modo che le regole SWRL del Capitolo 3 abbiano casi concreti su cui
attivarsi durante la demo.
"""

import numpy as np
import pandas as pd

RNG_SEED = 42
N_STUDENTS = 200

EXAMS = [
    "AnalisiMatematica1", "AnalisiMatematica2", "Fisica1", "Fisica2",
    "ProgrammazioneI", "ProgrammazioneII", "Basi di Dati", "Reti di Calcolatori",
    "Ingegneria della Conoscenza", "Sistemi Operativi", "Economia Aziendale",
    "Diritto Amministrativo", "Statistica Medica", "Elettrotecnica",
]

# esami "intensivi" (analogo delle NSAID nel dominio originale): richiedono
# carico di studio elevato e concentrato, quindi sono piu' sensibili a
# sovrapposizioni e sovraccarico
INTENSIVE_EXAMS = {
    "AnalisiMatematica2", "Fisica2", "Ingegneria della Conoscenza",
    "Sistemi Operativi", "Reti di Calcolatori",
}

# coppie (esame, propedeutico_richiesto) — analogo delle controindicazioni
PREREQUISITES = {
    "AnalisiMatematica2": "AnalisiMatematica1",
    "Fisica2": "Fisica1",
    "ProgrammazioneII": "ProgrammazioneI",
    "Reti di Calcolatori": "ProgrammazioneII",
}


def generate_students(n=N_STUDENTS, seed=RNG_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []

    for i in range(1, n + 1):
        anno_corso = rng.integers(1, 6)  # 1..5 (include fuori corso)
        cfu_attesi = min(anno_corso, 3) * 60
        # regolarita': quanto i CFU acquisiti si avvicinano agli attesi
        indice_regolarita = np.clip(rng.normal(0.75, 0.18), 0.05, 1.2)
        cfu_acquisiti = int(np.clip(cfu_attesi * indice_regolarita, 0, 180))
        debito_cfu = max(0, cfu_attesi - cfu_acquisiti)

        media_ponderata = float(np.clip(rng.normal(25.5, 3.2), 18, 30))
        n_esami_arretrati = int(np.clip(rng.poisson(1.5 + debito_cfu / 20), 0, 12))
        frequenza_pct = float(np.clip(rng.normal(72, 15), 10, 100))
        engagement_score = float(np.clip(rng.normal(60, 20), 0, 100))

        esame_scelto = rng.choice(EXAMS)
        is_intensive = esame_scelto in INTENSIVE_EXAMS

        # sovrapposizione: ~20% degli studenti risultano gia' iscritti
        # a un altro appello nello stesso slot
        has_overlap_condition = bool(rng.random() < 0.20)

        # propedeuticita' non soddisfatta: se l'esame scelto ha un
        # prerequisito e lo studente ha ancora troppi esami arretrati,
        # assumiamo che il prerequisito non sia stato superato
        prereq = PREREQUISITES.get(esame_scelto)
        missing_prereq = bool(prereq is not None and n_esami_arretrati >= 3 and rng.random() < 0.55)

        rows.append({
            "id_studente": f"S{i:04d}",
            "esame_scelto": esame_scelto,
            "condizione": "OverlapCondition" if has_overlap_condition else "SessioneRegolare",
            "anno_corso": int(anno_corso),
            "cfu_acquisiti": cfu_acquisiti,
            "debito_cfu": debito_cfu,
            "media_ponderata": round(media_ponderata, 2),
            "n_esami_arretrati": n_esami_arretrati,
            "frequenza_pct": round(frequenza_pct, 1),
            "engagement_score": round(engagement_score, 1),
            "is_intensive_flag": bool(is_intensive),
            "missing_prerequisite_flag": bool(missing_prereq),
        })

    df = pd.DataFrame(rows)

    # target latente per la fase di training supervisionato: probabilita'
    # "vera" di superare l'esame, da cui deriviamo un'etichetta binaria
    # rumorosa (simula l'esito reale osservato in una coorte storica)
    logit = (
        0.35
        + 0.11 * (df["media_ponderata"] - 24)
        + 0.015 * (df["frequenza_pct"] - 60)
        + 0.01 * (df["engagement_score"] - 50)
        - 0.09 * df["n_esami_arretrati"]
        - 0.05 * df["debito_cfu"] / 5
        - 1.6 * df["missing_prerequisite_flag"].astype(float)
        - 0.7 * (df["is_intensive_flag"] & (df["condizione"] == "OverlapCondition")).astype(float)
    )
    prob_true = 1 / (1 + np.exp(-logit))
    noise = rng.normal(0, 0.08, size=len(df))
    df["esito_superamento"] = (rng.random(len(df)) < np.clip(prob_true + noise, 0, 1)).astype(int)

    return df


if __name__ == "__main__":
    df = generate_students()
    out_path = "students.csv"
    df.to_csv(out_path, index=False)
    print(f"Dataset generato: {out_path} ({len(df)} studenti)")
    print(df.head(8).to_string(index=False))
    print("\nDistribuzione esito_superamento:")
    print(df["esito_superamento"].value_counts())
