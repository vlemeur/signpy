# sources — collecte dactylologie LSF

Liste publique des sources YouTube utilisées pour le benchmark de
dactylologie. **Exception TDM : directive UE 2019/790, art. 4** (fouille de
textes et de données à des fins de recherche). Aucune donnée faciale : seules
les landmarks de mains sont extraites (MediaPipe Hand Landmarker, Tasks API).

## Sources (à compléter lors de la collecte, AVANT le gel des splits)

| Chaîne (signeur) | URL | Vidéos retenues | Crédit |
|---|---|---|---|
| Signes&Vous | https://www.youtube.com/watch?v=SN6uaYn9VDA | à valider | Signes&Vous |
| AD Signes | https://www.youtube.com/@ADSignes | à valider | AD Signes (centre de formation) |
| LSF Montpellier | https://www.youtube.com/@LSFMontpellierFrance | à valider | LSF Montpellier |
| Colibri Histoire en LSF | https://www.youtube.com/@colibrihistoireenlsf2626 | à valider | Colibri Histoire en LSF |
| Chaîne « LSF » (UCk-s1AV…) | https://www.youtube.com/channel/UCk-s1AV_F3hxVjxe5ekVW5A | à valider | chaîne YouTube « LSF » |
| Chaîne « Langue des signes » (UC3rbgmQ…) | https://www.youtube.com/channel/UC3rbgmQApsfAhvQ5Oa0azsQ | à valider | chaîne YouTube « Langue des signes » |
| Aymeline LSF | https://www.youtube.com/channel/UCAbLQI8UityQJd-dbBY3Dww | à valider | Aymeline LSF |
| Surdi Info (traduction vidéo) | https://www.youtube.com/watch?v=dF2NjbdbjjE | à valider | Surdités Info Service |

Autres vidéos individuelles retenues (liste complète dans `data/urls.txt`, non committé) :
`QF-qooXEY_o`, `H_DZk-fDDV8`, `XQEFR5YmIP4`, `cgae3B7n-co`, `QWBpCGwPMXk`,
`2-n1icoDxLM`, `EJYcTmTHTZY`, `ytC9vbwFiuE`, `99ytsS9kUpc`, `b5gW0oCIFJ4`,
`4QPmDdTcX6I` (partie LSF), shorts `aqhfCZLMItE`, `yOA54WXQF64`, playlists
`PLBCVIeO_k5Qy7wQ-vIl9JbyceENGx41Ja`, `PLaxcImf_H8aD4Smvbq5mNP37dz37CsuV-`,
`PLbr8FWnN5oHw`, `PL4zQm478sc4xFrkUnI4XAhfnS6Qs2nS78`.

**Exclus : tout contenu ASL/BSL** (alphabets différents de la LSF).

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
