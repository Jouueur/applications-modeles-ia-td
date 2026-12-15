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
# Hypothèses de coût (écrites et justifiées dans le rapport, section 1.3 ; les seuils en découlent).
# Unité commune : 1 point ≈ 5 minutes de production perdue. Ratio de 20 dans chaque besoin, repris du TD 3
# (fausse alerte 5, panne 100). Seul le ratio à l'intérieur d'un besoin fixe le seuil.
# --------------------------------------------------------------------------
COUTS_TOLE = {
    "fausse_alerte": 1,         # ≈ 5 min : l'opérateur de contrôle vérifie la tôle pour rien
    "defaut_manque": 20,        # ≈ 1 h 40 : tôle défectueuse livrée (reprise, remplacement, client)
}
COUTS_POMPE = {
    "fausse_alerte": 5,         # ≈ 25 min : un technicien de maintenance de l'usine contrôle la pompe pour rien
    "panne_manquee": 100,       # ≈ 8 h 20 : arrêt de la ligne, réparation en urgence, redémarrage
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
HP_DETECTION = {
    # YOLOv8n (TD 2, étape 11), on passe a 05 epochs.
    "epoques": 50,
    "taille": 320,
    "batch": 16,
    # Une boîte est juste si son IoU avec un défaut annoté atteint ce seuil (fixé à l'avance, comme au TD :
    # les défauts ont des contours flous, deux annotateurs ne les placeraient pas au pixel près).
    "seuil_iou": 0.3,
    # NMS de YOLO : une boîte est supprimée si elle recouvre une boîte plus confiante au-delà de ce seuil d'IoU.
    # La valeur par défaut (0,7), pensée pour des objets bien séparés, laissait plusieurs boîtes sur un même
    # défaut. Valeur choisie sur la validation (coût minimal parmi 0,1 ; 0,15 ; 0,2 ; 0,25 ; 0,3 ; 0,4 ; 0,5 ; 0,7).
    "nms": 0.3,
    # Baseline classique : grille de réglages (flou, seuil en écarts-types, aire minimale), choisis sur la validation.
    "grille_baseline": {"sigma": (5, 10, 25), "k": (1.5, 2.0, 2.5, 3.0), "aire": (50, 150, 400)},
}
HP_RARES = {
    # inclusion : seul type sur lequel les CNN de la partie 1 se trompent déjà, la perte doit donc se voir.
    "classe_reduite": "inclusion",
    "n_images": 15,         # images de ce type gardées dans l'ENTRAÎNEMENT (validation et test intacts)
    # Localisation : chaque image rare est présente 12 fois dans l'entraînement de YOLO (15 x 12 = 180, autant
    # que les autres types). YOLO transforme chaque image à chaque époque : les copies ne sont pas vues identiques.
    "copies_yolo": 12,
}
HP_POMPES = {
    # Protocole B du TD 3 (étape 9) : les 400 premières secondes de chaque expérience sont le « normal » de la pompe
    # (aucune anomalie ne commence avant, sauf other/1, écartée). Elles servent à normaliser l'expérience.
    "n_normal": 400,
    # Fenêtres du TD 3 : 32 s, une toutes les 4 s. Taille multiple de 4 (l'autoencodeur divise deux fois par 2).
    "taille_fenetre": 32,
    "pas": 4,
    "epoques_ae": 30,       # comme au TD 3
}


# --------------------------------------------------------------------------
# Utilitaires
# --------------------------------------------------------------------------
def sauver_resultats(nom: str, resultats: dict) -> Path:
    """Écrit les métriques d'une étape dans sorties/<nom>.json (lisible par un humain)."""
    chemin = SORTIES / f"{nom}.json"
    chemin.write_text(json.dumps(resultats, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return chemin


def lire_temps_entrainement(nom: str) -> dict:
    """Durées d'entraînement (s) mesurées lors du dernier entraînement de chaque méthode d'une étape.
    Elles sont gardées à côté des poids : quand un modèle est seulement rechargé, on connaît encore son coût."""
    chemin = POIDS / f"{nom}_temps_entrainement.json"
    return json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else {}


def sauver_temps_entrainement(nom: str, temps: dict) -> None:
    (POIDS / f"{nom}_temps_entrainement.json").write_text(json.dumps(temps, indent=2), encoding="utf-8")


def mesurer_inference(predire_une_image, chemins, n_images=50, n_echauffement=5):
    """Temps médian (ms) pour traiter UNE image, du prétraitement au résultat : c'est la situation de la ligne,
    où les images arrivent une par une. Les images sont chargées en mémoire avant la mesure, pour que le disque
    ne compte pas (sinon la première méthode mesurée serait pénalisée). Même mesure pour toutes les méthodes."""
    import numpy as np
    import torch
    from PIL import Image

    images = [Image.open(c).copy() for c in chemins[:n_images]]   # .copy() force la lecture complète du fichier
    with torch.no_grad():
        for im in images[:n_echauffement]:        # échauffement : premiers appels plus lents (allocations, caches)
            predire_une_image(im)
        durees = []
        for im in images:
            debut = time.perf_counter()
            predire_une_image(im)
            durees.append((time.perf_counter() - debut) * 1000)
    return float(np.median(durees))


def afficher_tableau(lignes):
    """Affiche une liste de dictionnaires sous forme de tableau texte."""
    colonnes = list(lignes[0])
    largeurs = [max(len(str(c)), *(len(str(l[c])) for l in lignes)) for c in colonnes]
    print(" | ".join(str(c).ljust(w) for c, w in zip(colonnes, largeurs)))
    print("-+-".join("-" * w for w in largeurs))
    for l in lignes:
        print(" | ".join(str(l[c]).ljust(w) for c, w in zip(colonnes, largeurs)))


@contextmanager
def chrono(etiquette: str):
    """Affiche la durée d'un bloc : sert à vérifier la contrainte des 15 minutes."""
    debut = time.perf_counter()
    yield
    print(f"[{etiquette}] {time.perf_counter() - debut:.1f} s")
