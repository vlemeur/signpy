# sources — collecte dactylologie LSF

Liste publique des sources YouTube utilisées pour le benchmark de
dactylologie. **Exception TDM : directive UE 2019/790, art. 4** (fouille de
textes et de données à des fins de recherche). Aucune donnée faciale : seules
les landmarks de mains sont extraites (MediaPipe Hand Landmarker, Tasks API).

## Sources (à compléter lors de la collecte, AVANT le gel des splits)

| Chaîne (signeur) | URL | Vidéos retenues | Crédit |
|---|---|---|---|
| _à remplir_ | | | |

La liste des signeurs est figée avant toute collecte : le split de chaque
signeur est alors verrouillé par `sha256(nom)` (`signpy/bench/splits.py`), au
moins 12 signeurs train et 3 held-out.

## Opt-out et retrait

- Toute chaîne peut demander l'exclusion : ouvrir une issue « opt-out » ;
  la chaîne est ajoutée à `data/opt_out.txt`, exclue de toute collecte
  ultérieure, et ses vidéos/landmarks déjà collectés sont supprimés du
  cache local et du manifeste.
- Retrait sur signalement : issue « retrait » → suppression sous 72 h du
  cache, du manifeste et de la liste ci-dessus.
