#!/usr/bin/env python
"""Vérification automatique des portes du cycle data science (voir docs/PROCESSUS.md).

Contrôle, de façon reproductible, la « Definition of Done » des portes déjà
franchies — pour la partie **vérifiable sans les données réelles** (qui vivent
dans DVC/Backblaze B2) :

- Porte 1 — Récupération : données brutes versionnées par DVC, pipeline verrouillé,
  remote configuré, découpage temporel à mois disjoints et sans fuite (train < test).
- Porte 2 — Nettoyage : nettoyage ligne à ligne sans rien apprendre (négatif → NaN,
  suppression de colonnes), les autres colonnes inchangées.
- Porte 3 — Exploration : notebook entièrement exécuté, avec des observations écrites.

Exécuté en local **et dans la CI** : un rapport vert sur GitHub prouve que ces
portes tiennent toujours. Le jour où l'une casse, la CI vire au rouge.

Ce script ne remplace pas `pytest` (qui vérifie le comportement du code) ni un
`dvc repro` de bout en bout sur les vraies données (qui exige les clés B2) : il
certifie ce qui est vérifiable sans accès aux données.

Usage : python scripts/verifier_portes.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

controles: list[tuple[str, bool, str]] = []


def verifier(nom: str, ok: object, detail: str = "") -> None:
    controles.append((nom, bool(ok), detail))


# ----------------------------------------------------------------------------
# Porte 1 — Récupération
# ----------------------------------------------------------------------------
tag = ROOT / "data" / "raw" / "Base.csv.dvc"
tag_ok = tag.exists() and "md5" in tag.read_text(encoding="utf-8")
verifier("P1 - donnees brutes versionnees par DVC (Base.csv.dvc + empreinte)", tag_ok)

verifier("P1 - pipeline verrouille (dvc.lock present)", (ROOT / "dvc.lock").exists())

cfg = ROOT / ".dvc" / "config"
verifier("P1 - remote DVC configure", cfg.exists() and "url" in cfg.read_text(encoding="utf-8"))

from src.data.download_data import SPLITS  # noqa: E402

mois = [m for mois_du_jeu in SPLITS.values() for m in mois_du_jeu]
verifier("P1 - decoupage temporel a mois disjoints", len(mois) == len(set(mois)), f"mois={sorted(mois)}")
verifier(
    "P1 - train anterieur au test (aucune fuite temporelle)",
    max(SPLITS["train"]) < min(SPLITS["test"]),
    f"train<={max(SPLITS['train'])} < test>={min(SPLITS['test'])}",
)

# ----------------------------------------------------------------------------
# Porte 2 — Nettoyage
# ----------------------------------------------------------------------------
import pandas as pd  # noqa: E402

from src.data.clean import clean  # noqa: E402

df = pd.DataFrame({"a": [-1, 5], "b": [1, 2], "const": [0, 0]})
out = clean(df, ["a"], ["const"])
p2 = (
    out["a"].isna().tolist() == [True, False]  # negatif -> NaN
    and out["b"].tolist() == [1, 2]  # les autres colonnes ne bougent pas
    and "const" not in out.columns  # colonne inutile retiree
)
verifier("P2 - nettoyage ligne a ligne sans apprentissage (negatif->NaN, drop)", p2)

# ----------------------------------------------------------------------------
# Porte 3 — Exploration
# ----------------------------------------------------------------------------
nb = json.loads((ROOT / "notebooks" / "01_eda.ipynb").read_text(encoding="utf-8"))
code = [c for c in nb["cells"] if c["cell_type"] == "code"]
md = [c for c in nb["cells"] if c["cell_type"] == "markdown"]

executees = sum(1 for c in code if c.get("execution_count") is not None)
verifier(
    "P3 - notebook entierement execute (toutes les cellules de code ont tourne)",
    code and executees == len(code),
    f"{executees}/{len(code)} cellules",
)

conclusions = sum(1 for c in md if "conclusion" in "".join(c["source"]).lower())
verifier("P3 - observations ecrites (cellules de conclusion)", conclusions >= 3, f"{conclusions} conclusions")

# ----------------------------------------------------------------------------
# Rapport
# ----------------------------------------------------------------------------
largeur = max(len(nom) for nom, _, _ in controles)
echecs = 0
print("Verification des portes du cycle data science (docs/PROCESSUS.md)")
print("=" * (largeur + 12))
for nom, ok, detail in controles:
    etat = "OK   " if ok else "ECHEC"
    suffixe = f"  -> {detail}" if detail else ""
    print(f"[{etat}] {nom.ljust(largeur)}{suffixe}")
    echecs += not ok
print("-" * (largeur + 12))
if echecs:
    print(f"{echecs} verification(s) en echec.")
    sys.exit(1)
print(f"Portes 1-3 : OK (verifiable sans donnees) — {len(controles)} controles.")
