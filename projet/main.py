"""Point d'entrée unique du projet Usine 4.0.

    uv run python projet/main.py                       # tout, à partir des poids sauvegardés
    uv run python projet/main.py --etape classif       # une seule étape
    uv run python projet/main.py --reentrainer         # refait les entraînements au lieu de charger les poids
    uv run python projet/main.py --test                # ajoute l'évaluation sur le test (réglages figés)

Chaque étape expose lancer(reentrainer=False, test=False) : elle charge ses poids s'ils existent dans
projet/poids/, sinon elle entraîne et les sauvegarde, puis évalue sur la validation. Le test n'est mesuré
qu'avec --test, une fois tous les réglages figés : sans cette option, on ne risque pas de le regarder pendant
les réglages. Ses résultats vont dans sorties/<étape>_test.json.
"""
import argparse

import commun
import defauts_rares
import pompes
import tole_classif
import tole_detection

# Ordre d'exécution : les défauts rares réutilisent les choix faits pour les tôles.
ETAPES = {
    "classif": tole_classif.lancer,
    "detection": tole_detection.lancer,
    "rares": defauts_rares.lancer,
    "pompes": pompes.lancer,
}


def main():
    parser = argparse.ArgumentParser(description="Pipeline du projet Usine 4.0")
    parser.add_argument("--etape", choices=[*ETAPES, "tout"], default="tout")
    parser.add_argument("--reentrainer", action="store_true",
                        help="ignorer les poids sauvegardés et refaire les entraînements")
    parser.add_argument("--test", action="store_true",
                        help="évaluer aussi sur le test, une seule fois, avec les réglages figés")
    args = parser.parse_args()

    etapes = ETAPES if args.etape == "tout" else {args.etape: ETAPES[args.etape]}
    with commun.chrono("total"):
        for nom, lancer in etapes.items():
            commun.tp.fixer_graine(commun.GRAINE)   # même graine au début de chaque étape
            print(f"=== Étape : {nom} ===")
            with commun.chrono(nom):
                lancer(reentrainer=args.reentrainer, test=args.test)


if __name__ == "__main__":
    main()
