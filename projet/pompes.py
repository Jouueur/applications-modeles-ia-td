"""Partie 3 : détection d'anomalies sur les pompes (SKAB), assez tôt pour intervenir.

Données : tp.charger_skab(). Découpage dans le temps (pas au hasard) ; normalisation et seuils calculés
sur l'entraînement seul. Le seuil découle de commun.COUTS_POMPE. Résultats analysés expérience par
expérience : anomalies manquées, fausses alertes, délai avant la première alerte.
"""
import commun
tp = commun.tp


NOM = "pompes"


def lancer(reentrainer: bool = False, test: bool = False):
    skab = tp.charger_skab()      # télécharge les données au premier appel, puis les relit depuis donnees/skab/
    print(f"valve1 : {len(skab['valve1'])} expériences, valve2 : {len(skab['valve2'])}, other : {len(skab['other'])}")
    print(skab["valve1"][0].head())   # aperçu de la première expérience

