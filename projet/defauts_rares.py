"""Partie 2 : défauts rares.

Une classe (commun.HP_RARES["classe_reduite"]) est réduite à 15 images dans l'ENTRAÎNEMENT seulement ;
validation et test gardent toutes leurs images. On mesure la perte sur cette classe, puis le regain
apporté par chaque solution, avec les mêmes données, les mêmes modèles et les mêmes réglages que la partie 1.

Configurations comparées (pour la référence HOG + LBP + SVM et pour EfficientNet-B0 fine-tuné) :
  - complet      : modèles de la partie 1 (toutes les images), rechargés depuis poids/ ;
  - reduit       : 15 images de la classe rare, rien d'autre ;
  - ponderation  : 15 images, et une erreur sur la classe rare coûte plus cher pendant l'entraînement ;
  - augmentation : les 15 images sont répétées sous 8 formes (4 rotations x symétrie), « augmentation
                   classique » à laquelle le TD 4 (étape 8) demande de comparer.
Métrique principale : rappel de la classe rare (part de ses images reconnues). Aussi : F1 macro, accuracy
(TD 1, étape 7 : l'accuracy globale cache un type mal reconnu).
"""
import time

import joblib
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import f1_score

import commun
import tole_classif as tc

tp = commun.tp
NOM = "defauts_rares"
CONFIGS = {
    "reduit": "15 images",
    "ponderation": "15 images + pondération",
    "augmentation": "15 images + augmentation",
}


# --------------------------------------------------------------------------
# Jeux d'entraînement
# --------------------------------------------------------------------------
def reduire(images_train, y_train, classe, n_images):
    """Garde n_images de la classe (tirées au hasard, graine fixe) et toutes les images des autres classes."""
    # 1. Numéros (positions dans la liste) de toutes les images de la classe rare : 180 numéros.
    numeros_classe = []
    for i in range(len(y_train)):
        if y_train[i] == classe:
            numeros_classe.append(i)

    # 2. Tirage au hasard de n_images de ces numéros, sans remise. Graine fixe : toujours les mêmes images.
    generateur = np.random.default_rng(commun.GRAINE)
    numeros_gardes = generateur.choice(numeros_classe, n_images, replace=False).tolist()

    # 3. Nouvelle liste : toutes les images des autres classes + les n_images tirées de la classe rare.
    images_reduites, y_reduits = [], []
    for i in range(len(y_train)):
        if y_train[i] != classe or i in numeros_gardes:
            images_reduites.append(images_train[i])
            y_reduits.append(y_train[i])
    return images_reduites, y_reduits


def augmenter(chemins):
    """Chaque image -> 8 images : rotations de 0, 90, 180 et 270 degrés, avec et sans symétrie."""
    images = []
    for chemin in chemins:
        image = Image.open(chemin).convert("RGB")
        for k in range(4):
            tournee = image.rotate(90 * k)
            images += [tournee, ImageOps.mirror(tournee)]
    return images


def poids_equilibres(y):
    """{classe: poids} inversement proportionnel au nombre d'images (formule de class_weight='balanced')."""
    classes, nombres = np.unique(y, return_counts=True)
    return {int(c): len(y) / (len(classes) * n) for c, n in zip(classes, nombres)}


def jeu_entrainement(config, images_red, y_red, classe):
    """Renvoie (images, étiquettes, poids des classes ou None) pour une configuration."""
    if config == "reduit":
        return images_red, y_red, None
    if config == "ponderation":
        return images_red, y_red, poids_equilibres(y_red)
    # augmentation : les 15 images de la classe rare sont remplacées par leurs 8 versions
    autres = [(im, y) for im, y in zip(images_red, y_red) if y != classe]
    rares = augmenter([im for im, y in zip(images_red, y_red) if y == classe])
    return [im for im, _ in autres] + rares, [y for _, y in autres] + [classe] * len(rares), None


# --------------------------------------------------------------------------
# Modèles : entraînés avec les fonctions de la partie 1, sauvegardés dans poids/
# --------------------------------------------------------------------------
def descripteurs_liste(images):
    """Descripteurs HOG + LBP d'une liste mêlant chemins et images PIL (les images augmentées)."""
    return np.stack([tc.descripteurs(im if isinstance(im, Image.Image) else Image.open(im)) for im in images])


def charger_finetune(fichier, n_classes):
    sauvegarde = torch.load(fichier, map_location="cpu")
    modele = tc.construire_modele(n_classes)
    modele.load_state_dict(sauvegarde["etat"])
    return modele


def obtenir_modeles(config, images_red, y_red, classe, images_val, y_val, f_va, noms, reentrainer, temps):
    """(svm, CNN fine-tuné) d'une configuration : rechargés si déjà sauvegardés, sinon entraînés."""
    f_svm = commun.POIDS / f"{NOM}_{config}_baseline.joblib"
    f_ft = commun.POIDS / f"{NOM}_{config}_finetune.pt"
    images, y, poids = jeu_entrainement(config, images_red, y_red, classe)

    if f_svm.exists() and not reentrainer:
        svm = joblib.load(f_svm)
    else:
        debut = time.perf_counter()
        svm, C, _ = tc.entrainer_baseline(descripteurs_liste(images), y, f_va, y_val, poids)
        temps[f"{config}_baseline"] = round(time.perf_counter() - debut, 1)
        joblib.dump(svm, f_svm)
        print(f"{CONFIGS[config]} : SVM (C, gamma) = {C} (choisi sur la validation)")

    if f_ft.exists() and not reentrainer:
        modele = charger_finetune(f_ft, len(noms))
    else:
        print(f"{CONFIGS[config]} : fine-tuning ({len(images)} images d'entraînement)")
        modele, historique = tc.entrainer_finetune(images, y, images_val, y_val, len(noms), commun.HP_CLASSIF, poids)
        temps[f"{config}_finetune"] = historique["duree_s"]
        etat = {k: v.detach().cpu() for k, v in modele.state_dict().items()}
        torch.save({"etat": etat, "historique": historique}, f_ft)
    return svm, modele


# --------------------------------------------------------------------------
# Évaluation
# --------------------------------------------------------------------------
def evaluer(y_vrai, pred, classe):
    """Rappel de la classe rare, images de cette classe manquées, F1 macro et accuracy."""
    y_vrai, pred = np.asarray(y_vrai), np.asarray(pred)
    rares = y_vrai == classe
    return {
        "rappel classe rare": float(np.mean(pred[rares] == classe)),
        "manquées": f"{int(np.sum(pred[rares] != classe))} / {int(rares.sum())}",
        "F1 macro": float(f1_score(y_vrai, pred, average="macro")),
        "accuracy": float(np.mean(pred == y_vrai)),
    }


def tableau(predictions, y_vrai, classe, noms):
    """predictions : {(config, méthode): prédictions}. Affiche le tableau, renvoie ses lignes."""
    lignes = []
    for (config, methode), pred in predictions.items():
        r = evaluer(y_vrai, pred, classe)
        matrice = np.zeros((len(noms), len(noms)), dtype=int)
        np.add.at(matrice, (np.asarray(y_vrai), np.asarray(pred)), 1)
        confondues = [p for p in tc.paires_les_plus_confondues(matrice, noms, k=30) if p[0] == noms[classe]]
        lignes.append({"configuration": "toutes les images" if config == "complet" else CONFIGS[config],
                       "méthode": methode,
                       f"rappel {noms[classe]}": f"{r['rappel classe rare']:.1%}",
                       "manquées": r["manquées"],
                       "F1 macro": f"{r['F1 macro']:.3f}",
                       "accuracy": f"{r['accuracy']:.1%}",
                       "prises pour": ", ".join(f"{p[1]} {p[2]}" for p in confondues) or "-"})
    commun.afficher_tableau(lignes)
    return lignes


def predire_tout(modeles, images, y, hp):
    """Prédictions de tous les modèles {(config, méthode): (svm ou CNN)} sur une partie des données."""
    f = descripteurs_liste(images)
    ds = tp.DatasetImages(images, y, tp.transformation(hp["taille"]), pre_redim=hp["pre_redim"])
    predictions = {}
    for (config, methode), modele in modeles.items():
        predictions[(config, methode)] = modele.predict(f) if methode == "SVM" else tp.predire(modele, ds)[0]
    return predictions


# --------------------------------------------------------------------------
# Étape du pipeline
# --------------------------------------------------------------------------
def lancer(reentrainer: bool = False, test: bool = False):
    images_train, y_train, images_val, y_val, images_test, y_test, noms = commun.charger_neu()
    hp, hp_r = commun.HP_CLASSIF, commun.HP_RARES
    classe = noms.index(hp_r["classe_reduite"])
    images_red, y_red = reduire(images_train, y_train, classe, hp_r["n_images"])
    print(f"Classe rare : {noms[classe]}, {y_red.count(classe)} images d'entraînement au lieu de "
          f"{y_train.count(classe)} (validation : {y_val.count(classe)}, test : {y_test.count(classe)}, inchangés)")

    # Référence « toutes les images » : les modèles de la partie 1, sans les réentraîner.
    if not (tc.FICHIER_BASELINE.exists() and tc.FICHIER_FT.exists()):
        raise SystemExit("Lancer d'abord l'étape classif (modèles de la partie 1).")
    modeles = {("complet", "SVM"): joblib.load(tc.FICHIER_BASELINE),
               ("complet", "CNN"): charger_finetune(tc.FICHIER_FT, len(noms))}

    temps = commun.lire_temps_entrainement(NOM)
    f_va = descripteurs_liste(images_val)
    for config in CONFIGS:
        svm, cnn = obtenir_modeles(config, images_red, y_red, classe, images_val, y_val, f_va, noms,
                                   reentrainer, temps)
        modeles[(config, "SVM")], modeles[(config, "CNN")] = svm, cnn
    commun.sauver_temps_entrainement(NOM, temps)

    # Validation : mesure de la perte et du regain, choix de la solution.
    print(f"\nVALIDATION ({len(y_val)} images, dont {y_val.count(classe)} {noms[classe]}) :")
    pred_val = predire_tout(modeles, images_val, y_val, hp)
    lignes = tableau(pred_val, y_val, classe, noms)
    retenues = {}
    for methode in ("SVM", "CNN"):     # meilleure solution : rappel de la classe rare, puis F1 macro
        scores = {c: evaluer(y_val, pred_val[(c, methode)], classe) for c in ("ponderation", "augmentation")}
        retenues[methode] = max(scores, key=lambda c: (scores[c]["rappel classe rare"], scores[c]["F1 macro"]))
        print(f"{methode} : solution retenue sur la validation : {CONFIGS[retenues[methode]]}")
    resultats = {"classe_reduite": noms[classe], "validation": lignes, "solutions_retenues": retenues,
                 "temps_entrainement_s": temps}

    # Test (option --test) : une seule fois, modèles et choix figés.
    if test:
        print(f"\nTEST ({len(y_test)} images, dont {y_test.count(classe)} {noms[classe]}, mesuré une seule fois) :")
        resultats["test"] = tableau(predire_tout(modeles, images_test, y_test, hp), y_test, classe, noms)
        commun.sauver_resultats(f"{NOM}_test", {"test": resultats["test"], "solutions_retenues": retenues})

    commun.sauver_resultats(NOM, resultats)
