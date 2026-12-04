"""Partie 1b : localisation des défauts sur les tôles (NEU-DET).

Référence sans deep learning : à définir (seuillage, morphologie, fenêtres glissantes + classifieur, ...).
Deep learning : détecteur YOLO, jeu construit avec tp.voc_vers_yolo(..., parties=commun.parties_neu()).
Le seuil de confiance du détecteur découle de commun.COUTS_TOLE.
"""
import commun

NOM = "tole_detection"


def lancer(reentrainer: bool = False):
    # TODO
    print(f"{NOM} : à faire")
