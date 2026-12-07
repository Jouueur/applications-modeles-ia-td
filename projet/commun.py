"""Constantes et utilitaires partagés par toutes les étapes du projet Usine 4.0.

Tout ce qui doit être identique d'une étape à l'autre est défini ICI et nulle part ailleurs :
chemins, graine, découpage NEU, hypothèses de coût, hyperparamètres retenus.
Un notebook d'exploration doit importer ce module plutôt que recopier ces valeurs.
"""
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

# --------------------------------------------------------------------------
# Chemins
# --------------------------------------------------------------------------
PROJET = Path(__file__).resolve().parent      # .../projet
RACINE = PROJET.parent                         # racine du dépôt
POIDS = PROJET / "poids"                       # versionné : poids des modèles retenus, résultats longs
SORTIES = PROJET / "sorties"                   # non versionné : figures, tableaux, métriques du test
POIDS.mkdir(exist_ok=True)
SORTIES.mkdir(exist_ok=True)

# Les fonctions fournies par le cours (outils/tp_utils.py) restent utilisables dans le projet.
sys.path.insert(0, str(RACINE / "outils"))
import tp_utils as tp  # noqa: E402

# --------------------------------------------------------------------------
# Reproductibilité
# --------------------------------------------------------------------------
GRAINE = 0

# --------------------------------------------------------------------------
# Découpage NEU-DET : UN SEUL pour tout le projet (classification, détection, défauts rares).
# Ces trois valeurs doivent être passées telles quelles à tp.charger_neu et tp.decoupage_neu.
# --------------------------------------------------------------------------
NEU_N_TEST = 100        # images de test par classe
NEU_N_VAL = 20          # images de validation par classe  (TODO : décider 20 ou 40, puis ne plus changer)
NEU_N_TRAIN_MAX = 10_000  # "tout ce qui reste" : charger_neu coupe à ce qui existe
CLASSES_NEU = tp.NEU_CLASSES


def charger_neu():
    """Images NEU découpées en (train, val, test), toujours avec les mêmes paramètres."""
    return tp.charger_neu(n_train_par_classe=NEU_N_TRAIN_MAX, n_test_par_classe=NEU_N_TEST,
                          n_val_par_classe=NEU_N_VAL, graine=GRAINE)


def parties_neu() -> dict:
    """{nom d'image : "train" | "val" | "test"}, à passer à tp.voc_vers_yolo(parties=...)."""
    return tp.decoupage_neu(n_test_par_classe=NEU_N_TEST, n_val_par_classe=NEU_N_VAL, graine=GRAINE)


# --------------------------------------------------------------------------
# Hypothèses de coût (à écrire et justifier dans le rapport ; les seuils en découlent)
# TODO : fixer les valeurs. Unité commune à choisir (euros, minutes d'opérateur, ...).
# --------------------------------------------------------------------------
COUTS_TOLE = {
    "defaut_manque": None,      # un défaut réel non signalé
    "fausse_alerte": None,      # une alerte sans défaut réel
    "mauvais_type": None,       # défaut signalé mais avec le mauvais type
}
COUTS_POMPE = {
    "panne_manquee": None,      # anomalie non détectée
    "fausse_alerte": None,      # intervention inutile
    "cout_par_seconde_de_retard": None,  # pénalité de détection tardive
}

# --------------------------------------------------------------------------
# Hyperparamètres retenus (choisis sur la validation, puis figés ici)
# --------------------------------------------------------------------------
HP_CLASSIF = {
    # Fine-tuning d'EfficientNet-B0 (TD 1, étape 6). Valeurs de départ = meilleure configuration du TD,
    # à revoir sur la validation NEU.
    "n_etages_degeles": 4,
    "epoques": 3,
    "lr_tete": 3e-3,
    "lr_backbone": 3e-4,
    "taille": 160,          # résolution d'entraînement (CPU)
    "pre_redim": 184,
}
HP_DETECTION = {}
HP_RARES = {"classe_reduite": None, "n_images": 15}
HP_POMPES = {}


# --------------------------------------------------------------------------
# Utilitaires
# --------------------------------------------------------------------------
def sauver_resultats(nom: str, resultats: dict) -> Path:
    """Écrit les métriques d'une étape dans sorties/<nom>.json (lisible par un humain)."""
    chemin = SORTIES / f"{nom}.json"
    chemin.write_text(json.dumps(resultats, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return chemin


@contextmanager
def chrono(etiquette: str):
    """Affiche la durée d'un bloc : sert à vérifier la contrainte des 15 minutes."""
    debut = time.perf_counter()
    yield
    print(f"[{etiquette}] {time.perf_counter() - debut:.1f} s")
