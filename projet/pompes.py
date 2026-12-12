"""Partie 3 : détection d'anomalies sur les pompes (SKAB), assez tôt pour intervenir.

Données : tp.charger_skab(). Découpage dans le temps (pas au hasard) ; normalisation et seuils calculés
sur l'entraînement seul. Le seuil découle de commun.COUTS_POMPE. Résultats analysés expérience par
expérience : anomalies manquées, fausses alertes, délai avant la première alerte.
"""
import commun

NOM = "pompes"


def lancer(reentrainer: bool = False, test: bool = False):
    # TODO
    print(f"{NOM} : à faire")
