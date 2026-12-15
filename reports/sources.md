# sources — collecte dactylologie LSF

Liste publique des sources YouTube utilisées pour le benchmark de
dactylologie. **Exception TDM : directive UE 2019/790, art. 4** (fouille de
textes et de données à des fins de recherche). Aucune donnée faciale : seules
les landmarks de mains sont extraites (MediaPipe Hand Landmarker, Tasks API).

Statut : URLs vérifiées mécaniquement le jour de la recherche (métadonnées
YouTube : titre + chaîne). **Gel final à confirmer visuellement avant la
collecte** — toute modification après le gel doit être notée ici.

## Sources retenues (liste validée du projet étudiant CentraleSupélec `CodeEliott/lsf-alphabet`)

19 vidéos publiques, une personne signant l'alphabet LSF A→Z dans chacune
(liste et crédits d'origine : `VIDEOS.md` de leur dépôt). Licences : 18 vidéos
sous licence YouTube standard (exception TDM, directive UE 2019/790 art. 4),
1 vidéo en CC BY. **Chaque vidéo est découpée en 26 segments A→Z** (voir
`signpy/bench/segment.py`) ; échantillonner quelques segments à l'œil avant
le gel.

| # | Chaîne (signeur) | Vidéo | Licence |
|---|---|---|---|
| 1 | Je m'iniSigne | watch?v=07J8hKW8oj4 | YouTube standard |
| 2 | Clémence Chapotot | watch?v=7Q6vO50ryaU | YouTube standard |
| 3 | Silence ça Signe | watch?v=G_x6WX6kzD4 | YouTube standard |
| 4 | La Boîte à Signes | watch?v=HISRNuTnuWQ | YouTube standard |
| 5 | Aymeline LSF | watch?v=H_DZk-fDDV8 | YouTube standard |
| 6 | Jean Philippe | watch?v=LEGufnt4As8 | YouTube standard |
| 7 | Open you mind | watch?v=OvE_pPXP8Us | YouTube standard |
| 8 | Sophie Vouzelaud | watch?v=QrOdNX32HyA | YouTube standard |
| 9 | MAE Langue des Signes | watch?v=X7IwChDRG-4 | YouTube standard |
| 10 | Langue des signes | watch?v=XQEFR5YmIP4 | YouTube standard |
| 11 | Mariandy ASMR | watch?v=YKDTxvfU_6E | YouTube standard |
| 12 | ANNIE CRÉA PASSION | watch?v=Yz41S3J2MK8 | YouTube standard |
| 13 | Walter Learning | watch?v=ZJ76KuoAiKg | YouTube standard |
| 14 | Marlène Loup | watch?v=d3szrbozIXU | YouTube standard |
| 15 | Langue des Signes avec ELFS | watch?v=f4lNBEPd_gA | YouTube standard |
| 16 | CODA | watch?v=jg5zXcN2tlY | YouTube standard |
| 17 | Léa Descamps | watch?v=k9MYUafPt4s | YouTube standard |
| 18 | jauvert laura | watch?v=sK3NyDGAO48 | **CC BY** |
| 19 | Dicoplus LSF | watch?v=ytC9vbwFiuE | YouTube standard |

## Sources complémentaires trouvées (à valider)

| Chaîne (signeur) | URL vidéo / chaîne | Statut | Crédit |
|---|---|---|---|
| Signes&Vous (@signesvous2211) | watch?v=SN6uaYn9VDA | vérifié | Signes&Vous |
| AD Signes (@ADSignes) | watch?v=QF-qooXEY_o, shorts/aqhfCZLMItE | vérifié | AD Signes (centre de formation) |
| Surdités Info Service | watch?v=dF2NjbdbjjE, watch?v=2-n1icoDxLM | vérifié | Surdités Info Service |
| David Gribouille (@davidonze) | watch?v=cgae3B7n-co | vérifié | David Gribouille |
| Médiathèques de Châlons-en-Champagne | watch?v=QWBpCGwPMXk | vérifié | Médiathèques de Châlons-en-Champagne |
| La vie d'une implantée auditive | watch?v=99ytsS9kUpc | vérifié | La vie d'une implantée auditive |
| Educatos (@Educatoschaineeducative) | shorts/yOA54WXQF64 | vérifié | Educatos |
| APPRENDRE LA LSF | watch?v=EJYcTmTHTZY | vérifié | chaîne « APPRENDRE LA LANGUE DES SIGNES FRANÇAISE » |
| LSF Montpellier (@LSFMontpellierFrance) | chaîne | vérifié | LSF Montpellier |
| Colibri Histoire en LSF | @colibrihistoireenlsf2626 | vérifié | Colibri Histoire en LSF |
| Chaîne « LSF » (UCk-s1AV…) | channel/UCk-s1AV_F3hxVjxe5ekVW5A | vérifié | chaîne « LSF » |

## À confirmer visuellement avant gel (contenu mixte ou ambigu)

| URL | Pourquoi |
|---|---|
| watch?v=4QPmDdTcX6I (Seek the World) | mélange LSF **et ASL** — seule la partie LSF est utilisable, nécessite un découpage |
| watch?v=b5gW0oCIFJ4 (SGB-FSS, Suisse) | titre annonce la LSF, mais chaîne suisse : vérifier que ce n'est pas la DSGS |

## Playlists (à éclater en vidéos individuelles si retenues)

`PLBCVIeO_k5Qy7wQ-vIl9JbyceENGx41Ja` (LSF dactylologie), `PLaxcImf_H8aD4Smvbq5mNP37dz37CsuV-`,
`PLbr8FWnN5oHw`, `PL4zQm478sc4xFrkUnI4XAhfnS6Qs2nS78`.

**Exclus : tout contenu ASL/BSL** (alphabets différents de la LSF).

## Opt-out et retrait

- Toute chaîne peut demander l'exclusion : ouvrir une issue « opt-out » ;
  la chaîne est ajoutée à `data/opt_out.txt`, exclue de toute collecte
  ultérieure, et ses vidéos/landmarks déjà collectés sont supprimés du
  cache local et du manifeste.
- Retrait sur signalement : issue « retrait » → suppression sous 72 h du
  cache, du manifeste et de la liste ci-dessus.
