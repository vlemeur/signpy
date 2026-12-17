# sources — LSF fingerspelling collection

Public list of the YouTube sources used for the fingerspelling benchmark.
**TDM exception: EU directive 2019/790, art. 4** (text and data mining for
research purposes). No facial data: only hand landmarks are extracted
(MediaPipe Hand Landmarker, Tasks API).

Status: URLs mechanically checked on the day of the search (YouTube metadata:
title + channel). **Final freeze to be confirmed visually before collection** —
any change after the freeze must be noted here.

## Kept sources (validated list from the CentraleSupélec student project `CodeEliott/lsf-alphabet`)

19 public videos, one person signing the LSF alphabet A→Z in each (original
list and credits: `VIDEOS.md` in their repo). Licenses: 18 videos under the
standard YouTube license (TDM exception, EU directive 2019/790 art. 4), 1 video
CC BY. **Each video is cut into 26 segments A→Z** from the manual time
annotations (`data/annotations.csv`, see `scripts/extract_corpus.py`); eyeball a
few segments before the freeze.

| # | Channel (signer) | Video | License |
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

## Additional sources found (to validate)

| Channel (signer) | Video / channel URL | Status | Credit |
|---|---|---|---|
| Signes&Vous (@signesvous2211) | watch?v=SN6uaYn9VDA | checked | Signes&Vous |
| AD Signes (@ADSignes) | watch?v=QF-qooXEY_o, shorts/aqhfCZLMItE | checked | AD Signes (training center) |
| Surdités Info Service | watch?v=dF2NjbdbjjE, watch?v=2-n1icoDxLM | checked | Surdités Info Service |
| David Gribouille (@davidonze) | watch?v=cgae3B7n-co | checked | David Gribouille |
| Médiathèques de Châlons-en-Champagne | watch?v=QWBpCGwPMXk | checked | Médiathèques de Châlons-en-Champagne |
| La vie d'une implantée auditive | watch?v=99ytsS9kUpc | checked | La vie d'une implantée auditive |
| Educatos (@Educatoschaineeducative) | shorts/yOA54WXQF64 | checked | Educatos |
| APPRENDRE LA LSF | watch?v=EJYcTmTHTZY | checked | channel « APPRENDRE LA LANGUE DES SIGNES FRANÇAISE » |
| LSF Montpellier (@LSFMontpellierFrance) | channel | checked | LSF Montpellier |
| Colibri Histoire en LSF | @colibrihistoireenlsf2626 | checked | Colibri Histoire en LSF |
| Channel « LSF » (UCk-s1AV…) | channel/UCk-s1AV_F3hxVjxe5ekVW5A | checked | channel « LSF » |

## To confirm visually before freeze (mixed or ambiguous content)

| URL | Why |
|---|---|
| watch?v=4QPmDdTcX6I (Seek the World) | mixes LSF **and ASL** — only the LSF part is usable, needs cutting |
| watch?v=b5gW0oCIFJ4 (SGB-FSS, Switzerland) | title announces LSF, but Swiss channel: check it is not DSGS |

## Playlists (to split into individual videos if kept)

`PLBCVIeO_k5Qy7wQ-vIl9JbyceENGx41Ja` (LSF fingerspelling), `PLaxcImf_H8aD4Smvbq5mNP37dz37CsuV-`,
`PLbr8FWnN5oHw`, `PL4zQm478sc4xFrkUnI4XAhfnS6Qs2nS78`.

**Excluded: all ASL/BSL content** (different alphabets from LSF).

## Opt-out and takedown

- Any channel can request exclusion: open an « opt-out » issue; the channel is
  added to `data/opt_out.txt`, excluded from any further collection, and its
  already-collected videos/landmarks are deleted from the local cache and the
  manifest.
- Takedown on request: « takedown » issue → removal within 72 h from the cache,
  the manifest and the list above.
