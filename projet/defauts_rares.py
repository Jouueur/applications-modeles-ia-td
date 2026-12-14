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
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import f1_score

import commun
import tole_classif as tc
import tole_detection as td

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
# Localisation : YOLO réentraîné avec les mêmes 15 images de la classe rare
# --------------------------------------------------------------------------
CONFIGS_YOLO = {
    "reference": "référence sans DL (sans entraînement)",
    "complet": "toutes les images",
    "reduit": "15 images",
    "surechantillonnage": "15 images x 12 (suréchantillonnage)",
}


def preparer_jeu_yolo_reduit(images_train, images_red, dossier):
    """Comme td.preparer_jeu_yolo (partie 1), sans les images d'entraînement retirées par reduire.
    tp.voc_vers_yolo ignore les images absentes du dictionnaire parties."""
    config = dossier / "config.yaml"
    if config.exists():
        return config
    gardees = [Path(chemin).stem for chemin in images_red]
    parties = commun.parties_neu()                # {nom d'image : "train" | "val" | "test"}
    for chemin in images_train:
        nom = Path(chemin).stem
        if nom not in gardees:                    # une des 165 images retirées
            del parties[nom]
    return tp.voc_vers_yolo(tp.DONNEES / "NEU", dossier, tp.NEU_CLASSES, parties=parties)


def preparer_jeu_yolo_surechantillonne(images_train, images_red, dossier, nom_classe, n_copies):
    """Jeu réduit, puis chaque image de la classe rare (et son fichier de boîtes) copiée pour être présente
    n_copies fois dans l'entraînement."""
    config = dossier / "config.yaml"
    if config.exists():
        return config
    config = preparer_jeu_yolo_reduit(images_train, images_red, dossier)
    for image in tp.lister_images(dossier, "train"):
        if image.stem.startswith(nom_classe):
            boites = dossier / "labels" / "train" / f"{image.stem}.txt"
            for k in range(1, n_copies):          # l'original + n_copies - 1 copies
                shutil.copy(image, image.with_name(f"{image.stem}_copie{k}{image.suffix}"))
                shutil.copy(boites, boites.with_name(f"{image.stem}_copie{k}.txt"))
    return config


def obtenir_yolo(config, cle, hp, reentrainer, temps):
    """YOLO d'une configuration : rechargé si déjà sauvegardé, sinon entraîné (td.entrainer_yolo, mêmes réglages
    qu'en partie 1) et copié dans poids/. Même logique que le lancer de la partie 1."""
    fichier = commun.POIDS / f"{NOM}_{cle}_yolo.pt"
    if reentrainer or not fichier.exists():
        print(f"YOLO, {CONFIGS_YOLO[cle]} : entraînement ({hp['epoques']} époques, {hp['taille']} px)")
        debut = time.perf_counter()
        best = td.entrainer_yolo(config, hp, nom=f"{NOM}_{cle}")
        temps[f"{cle}_yolo"] = round(time.perf_counter() - debut, 1)
        shutil.copy(best, fichier)
    return tp.charger_yolo(str(fichier))


def evaluer_yolo(images, gardees, seuil, hp, nom_classe):
    """gardees : boîtes retenues pour chaque image (liste de (boîte, score)). Comptage de la partie 1
    (td.compter), sur toutes les images et sur celles de la classe rare seulement (dans NEU, une image ne
    contient qu'un type de défaut)."""
    c_tout = td.compter(images, gardees, hp["seuil_iou"])
    rares = [i for i, chemin in enumerate(images) if chemin.stem.startswith(nom_classe)]
    c_rare = td.compter([images[i] for i in rares], [gardees[i] for i in rares], hp["seuil_iou"])
    return {"seuil": seuil,
            "rappel": c_rare[0] / (c_rare[0] + c_rare[2]),
            "manques": f"{c_rare[2]} / {c_rare[0] + c_rare[2]}",
            "toles_ratees": f"{c_rare[3]} / {len(rares)}",
            "fausses_alertes": c_tout[1],
            "cout": td.cout_total(c_tout, commun.COUTS_TOLE)}


def tableau_yolo(resultats, nom_classe):
    lignes = [{"configuration": CONFIGS_YOLO[cle], "seuil de confiance": r["seuil"],
               f"rappel {nom_classe}": f"{r['rappel']:.1%}", "défauts manqués": r["manques"],
               "tôles ratées": r["toles_ratees"], "fausses alertes (toutes)": r["fausses_alertes"],
               "coût total": r["cout"]} for cle, r in resultats.items()]
    commun.afficher_tableau(lignes)
    return lignes


def lancer_localisation(images_train, images_red, nom_classe, reentrainer, test):
    hp, hp_r = commun.HP_DETECTION, commun.HP_RARES
    td.preparer_jeu_yolo()                        # jeu de la partie 1 : mêmes images de validation et de test
    images_val = tp.lister_images(td.DOSSIER_YOLO, "val")
    images_test = tp.lister_images(td.DOSSIER_YOLO, "test")
    if not td.FICHIER_YOLO.exists():
        raise SystemExit("Lancer d'abord l'étape detection (YOLO de la partie 1).")

    base = commun.RACINE / "cache" / f"neu_yolo_rares_{nom_classe}{hp_r['n_images']}_graine{commun.GRAINE}"
    configs = {
        "reduit": preparer_jeu_yolo_reduit(images_train, images_red, base),
        "surechantillonnage": preparer_jeu_yolo_surechantillonne(
            images_train, images_red, base.with_name(f"{base.name}_x{hp_r['copies_yolo']}"), nom_classe,
            hp_r["copies_yolo"]),
    }
    temps = commun.lire_temps_entrainement(NOM)
    modeles = {"complet": tp.charger_yolo(str(td.FICHIER_YOLO))}
    for cle, config in configs.items():
        modeles[cle] = obtenir_yolo(config, cle, hp, reentrainer, temps)
    commun.sauver_temps_entrainement(NOM, temps)

    # Validation : seuil de confiance au coût minimal pour chaque modèle (comme en partie 1), puis comptage.
    # Référence sans DL (écart au fond local) : elle ne s'entraîne pas, donc ne dépend pas du nombre d'images ;
    # même réglage qu'en partie 1 (coût minimal sur la validation).
    reglage = td.regler_baseline(td.compter_grille_baseline(images_val, hp), commun.COUTS_TOLE)
    res_val = {"reference": evaluer_yolo(images_val, td.baseline_sur_images(images_val, *reglage), "-", hp,
                                         nom_classe)}
    seuils = {}
    for cle, modele in modeles.items():
        brutes = tp.predictions_yolo(modele, images_val, conf=0.01, iou=hp["nms"], taille=hp["taille"],
                                     agnostique=True)
        seuils[cle] = td.regler_seuil_yolo(images_val, brutes, hp, commun.COUTS_TOLE)
        res_val[cle] = evaluer_yolo(images_val, td.garder(brutes, seuils[cle]), seuils[cle], hp, nom_classe)
    print(f"\nLOCALISATION, VALIDATION ({len(images_val)} images ; IoU ≥ {hp['seuil_iou']}, NMS {hp['nms']}) :")
    sortie = {"validation": tableau_yolo(res_val, nom_classe)}
    # Garder la solution seulement si elle fait mieux que les 15 images seules : rappel de la classe rare, puis coût.
    meilleure = max(("reduit", "surechantillonnage"), key=lambda c: (res_val[c]["rappel"], -res_val[c]["cout"]))
    sortie["retenue"] = meilleure
    print(f"YOLO : configuration retenue sur la validation : {CONFIGS_YOLO[meilleure]}")

    # Test (option --test) : une seule fois, avec les seuils choisis sur la validation.
    if test:
        res_test = {"reference": evaluer_yolo(images_test, td.baseline_sur_images(images_test, *reglage), "-", hp,
                                              nom_classe)}
        for cle, modele in modeles.items():
            brutes = tp.predictions_yolo(modele, images_test, conf=0.01, iou=hp["nms"], taille=hp["taille"],
                                         agnostique=True)
            res_test[cle] = evaluer_yolo(images_test, td.garder(brutes, seuils[cle]), seuils[cle], hp, nom_classe)
        print(f"\nLOCALISATION, TEST ({len(images_test)} images, mesuré une seule fois) :")
        sortie["test"] = tableau_yolo(res_test, nom_classe)
    return sortie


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

    # Localisation : YOLO avec les mêmes 15 images.
    resultats["localisation"] = lancer_localisation(images_train, images_red, noms[classe], reentrainer, test)

    if test:
        commun.sauver_resultats(f"{NOM}_test", {"classification": resultats["test"], "solutions_retenues": retenues,
                                                "localisation": resultats["localisation"].get("test")})
    commun.sauver_resultats(NOM, resultats)
