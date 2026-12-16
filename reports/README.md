# reports — benchmark dactylologie LSF

Rapports du benchmark de dactylologie (alphabet LSF). **Chaque chiffre cite
son bench et son split.** Aucun chiffre ici ne vaut revendication de
reconnaissance de la LSF : le périmètre est l'alphabet (dactylologie) et, si
le modèle CTC (M4) aboutit, les mots épélés.

## Contenu

| Fichier | Rôle |
|---|---|
| `synthetic_smoke.md` | Smoke run SYNTHÉTIQUE (corpus généré hors ligne par `signpy.bench.synth`) : valide le pipeline de bout en bout. **Ce ne sont pas des résultats d'évaluation.** |
| `sources.md` | Liste publique des sources YouTube + crédits, exception TDM, opt-out. |
| `validation.md` | Résultats M0-M3 sur le split validation (tuning sur validation uniquement). |
| `test.md` | Scoring unique du test pour M0-M3. |

## Régénérer

```sh
# Tuning : validation uniquement (M2/M3 ont besoin de l'extra torch)
uv run --locked --extra torch python -m signpy.bench --root data --split validation \
    --models M0 M1 M2 M3 --bench validation-run --report reports/validation.md

# Test : une seule fois par modèle final (garde-fou dans signpy/bench/run.py)
uv run --locked --extra torch python -m signpy.bench --root data --split test \
    --models M0 M1 M2 M3 --bench test-run --report reports/test.md
```

Le garde-fou `data/test_scored.json` (non committé) bloque tout second
scoring test du même modèle sur le même manifeste.

## M4 (CTC sur mots épélés)

Non livré : M4 n'est autorisé qu'après le scoring test de M0-M3. À prévoir :
CTC sur séquences de landmarks, métrique CER (`signpy.bench.metrics.cer`), même
garde-fou de test unique.
