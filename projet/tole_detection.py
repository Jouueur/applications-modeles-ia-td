"""Partie 1b : localisation des défauts sur les tôles (NEU-DET).

Repris du TD 2, étape 11 (« Brique 2 du projet : localiser les défauts d'acier ») :
  - référence sans deep learning : écart au fond local de la tôle (image très floutée), seuil, fermeture
    morphologique, une boîte par composante connexe ;
  - deep learning : YOLOv8n pré-entraîné (COCO), fine-tuné sur NEU ;
  - évaluation commune aux deux méthodes : précision et rappel, une boîte étant juste si son IoU avec un défaut
    annoté atteint commun.HP_DETECTION["seuil_iou"], sans tenir compte du type (la baseline ne sait pas le nommer) ;
  - réglages choisis sur la validation (seuil de confiance de YOLO ; flou, seuil et aire de la baseline).
Fonctions iou, boites_depuis_masque et evaluer_detections : TODO 1, 3 et 4 du TD 2.

Différences avec le TD : le jeu YOLO suit le découpage commun (commun.parties_neu()), comme la classification ;
le test n'est pas utilisé ici ; les poids retenus sont copiés dans projet/poids/.
"""
import itertools
import json
import shutil
import time

import cv2
import numpy as np

import commun

tp = commun.tp
NOM = "tole_detection"
FICHIER_YOLO = commun.POIDS / "tole_detection_yolo.pt"
# Jeu YOLO construit avec le découpage commun : le nom du dossier dépend du découpage, pour qu'un changement de
# découpage ne réutilise jamais un ancien jeu (le TD 2 en créait un autre, au hasard, dans donnees/neu-yolo).
DOSSIER_YOLO = (commun.RACINE / "cache" /
                f"neu_yolo_val{commun.NEU_N_VAL}_test{commun.NEU_N_TEST}_graine{commun.GRAINE}")


# --------------------------------------------------------------------------
# Outils d'évaluation (TD 2, TODO 1, 3 et 4)
# --------------------------------------------------------------------------
def iou(boite_a, boite_b):
    """IoU entre deux boîtes [x1, y1, x2, y2]. Renvoie un float dans [0, 1]."""
    # Coins de l'intersection
    x1 = max(boite_a[0], boite_b[0])  # le moins à gauche
    y1 = max(boite_a[1], boite_b[1])  # le moins haut
    x2 = min(boite_a[2], boite_b[2])  # le moins à droite
    y2 = min(boite_a[3], boite_b[3])  # le moins bas
    # Aire de l'intersection (max pour éviter les valeurs négatives quand les boîtes ne se touchent pas)
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    # Aires des deux boîtes : largeur x hauteur
    aire_a = (boite_a[2] - boite_a[0]) * (boite_a[3] - boite_a[1])
    aire_b = (boite_b[2] - boite_b[0]) * (boite_b[3] - boite_b[1])
    # Union : on ne compte pas deux fois la partie commune
    union = aire_a + aire_b - intersection
    return float(intersection / union) if union > 0 else 0.0


def boites_depuis_masque(masque, aire_min):
    """Une boîte [x1, y1, x2, y2] par composante connexe d'au moins aire_min pixels."""
    n, _etiquettes, stats, _centres = cv2.connectedComponentsWithStats(masque.astype(np.uint8))
    boites = []
    for i in range(1, n):                         # la composante 0 est le fond
        x, y, largeur, hauteur, aire = stats[i]
        if aire >= aire_min:                      # on ignore les zones trop petites (bruit)
            boites.append([x, y, x + largeur, y + hauteur])
    return boites


def evaluer_detections(predictions, verites, seuil_iou=0.5):
    """predictions : liste de (boite, score) ; verites : liste de boîtes. Renvoie tp, fp, fn, precision, rappel."""
    preds = sorted(predictions, key=lambda ps: -ps[1])   # par score décroissant
    libres = list(verites)
    tp_, fp = 0, 0                                # vrais positifs, fausses alertes
    for boite, _ in preds:
        meilleur_j, meilleur_iou = -1, -1         # la vérité encore libre la plus proche
        for j in range(len(libres) - 1, -1, -1):
            i = iou(boite, libres[j])
            if i > meilleur_iou:
                meilleur_iou, meilleur_j = i, j
        if meilleur_iou >= seuil_iou:
            tp_ += 1
            del libres[meilleur_j]                # une vérité ne peut être trouvée qu'une fois
        else:
            fp += 1
    fn = len(libres)                              # les vérités restantes ont été oubliées
    precision = tp_ / (tp_ + fp) if (tp_ + fp) else 0
    rappel = tp_ / (tp_ + fn) if (tp_ + fn) else 0
    return {"tp": tp_, "fp": fp, "fn": fn, "precision": precision, "rappel": rappel}


def compter(images, predictions, seuil_iou):
    """Additionne, sur une liste d'images, [vrais positifs, boîtes fausses, défauts manqués] comme au TD 2
    (étape 11), plus c[3] = tôles ratées : tôles sur lesquelles aucun défaut n'est trouvé."""
    total = [0, 0, 0, 0]
    for chemin, boites_scores in zip(images, predictions):
        verites = list(tp.lire_annotations(chemin)[0])
        res = evaluer_detections(boites_scores, verites, seuil_iou=seuil_iou)
        for k, cle in enumerate(("tp", "fp", "fn")):
            total[k] += res[cle]
        total[3] += int(res["tp"] == 0 and len(verites) > 0)
    return total


def f1(c):
    return 2 * c[0] / max(1, 2 * c[0] + c[1] + c[2])


def precision_rappel(c):
    return c[0] / max(1, c[0] + c[1]), c[0] / max(1, c[0] + c[2])


# --------------------------------------------------------------------------
# Référence sans deep learning (TD 2, étape 11)
# --------------------------------------------------------------------------
def localiser_baseline(gris, sigma, k, aire):
    """Écart au fond local (flou gaussien d'écart-type sigma, en pixels), seuil à moyenne + k écarts-types,
    fermeture (dilatation puis érosion : bouche les petits trous, relie les morceaux proches), composantes.
    gris : image en niveaux de gris (numpy). Renvoie une liste de (boîte, score = 1)."""
    gris = gris.astype(np.float32)
    ecart = np.abs(gris - cv2.GaussianBlur(gris, (0, 0), sigma))
    masque = (ecart > ecart.mean() + k * ecart.std()).astype(np.uint8)
    masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return [(b, 1.0) for b in boites_depuis_masque(masque, aire)]


def baseline_sur_images(images, sigma, k, aire):
    sorties = []
    for chemin in images:
        gris = cv2.cvtColor(tp.lire_image_rgb(chemin), cv2.COLOR_RGB2GRAY)
        sorties.append(localiser_baseline(gris, sigma, k, aire))
    return sorties


def compter_grille_baseline(images_val, hp):
    """Comptage {réglage (sigma, k, aire) : [tp, fp, fn]} sur la validation, pour toute la grille de hp.
    Calculé une fois, il sert à choisir le réglage pour plusieurs hypothèses de coût."""
    g = hp["grille_baseline"]
    return {r: compter(images_val, baseline_sur_images(images_val, *r), hp["seuil_iou"])
            for r in itertools.product(g["sigma"], g["k"], g["aire"])}


def regler_baseline(comptages, couts):
    """Réglage qui minimise le coût total sur la validation. Même critère que pour le seuil de YOLO : les deux
    méthodes sont réglées de la même façon (le TD 2 prenait le meilleur F1)."""
    return min(comptages, key=lambda r: cout_total(comptages[r], couts))


# --------------------------------------------------------------------------
# Deep learning : YOLOv8n (TD 2, étape 11)
# --------------------------------------------------------------------------
def preparer_jeu_yolo():
    """Convertit les annotations NEU (Pascal VOC) au format YOLO, avec le découpage commun du projet."""
    config = DOSSIER_YOLO / "config.yaml"
    if config.exists():
        return config
    return tp.voc_vers_yolo(tp.DONNEES / "NEU", DOSSIER_YOLO, tp.NEU_CLASSES, parties=commun.parties_neu())


def entrainer_yolo(config, hp, nom="neu"):
    """Fine-tuning de YOLOv8n (pré-entraîné sur COCO). Renvoie le chemin des meilleurs poids (best.pt).
    Chaque configuration a son propre dossier dans cache/yolo_runs/ (poids, courbe par époque results.csv) :
    un nouvel essai n'écrase pas les précédents. nom : début du nom de ce dossier (autre valeur en partie 2)."""
    modele = tp.charger_yolo("yolov8n.pt")
    modele.train(data=str(config), epochs=hp["epoques"], imgsz=hp["taille"], batch=hp["batch"], workers=0,
                 plots=False, amp=False, seed=commun.GRAINE, project=str(commun.RACINE / "cache" / "yolo_runs"),
                 name=f"{nom}_e{hp['epoques']}_{hp['taille']}px", exist_ok=True, verbose=False)
    return modele.trainer.best


# Journal des essais d'entraînement (un par --reentrainer), versionné avec les poids : il permet de comparer les
# configurations essayées sans garder tous leurs poids. Toutes les mesures sont faites sur la validation.
FICHIER_ESSAIS = commun.POIDS / "tole_detection_essais.json"


def lire_essais():
    return json.loads(FICHIER_ESSAIS.read_text(encoding="utf-8")) if FICHIER_ESSAIS.exists() else []


def ajouter_essai(essai):
    essais = lire_essais() + [essai]
    FICHIER_ESSAIS.write_text(json.dumps(essais, indent=2, ensure_ascii=False), encoding="utf-8")
    return essais


def nom_appareil():
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"


def garder(brutes, seuil):
    """Ne garde que les boîtes de YOLO dont le score atteint le seuil de confiance."""
    return [[(b, s) for b, s in zip(bx, sc) if s >= seuil] for bx, sc, _ in brutes]


def cout_total(c, couts):
    """Coût des erreurs pour un comptage c de compter() (méthode du TD 3, étape 6) : défauts manqués et boîtes
    fausses. Choix prudent : TOUTE boîte fausse compte comme une fausse alerte, doublons compris. Ne compter que
    les boîtes sur une zone sans défaut poussait le seuil au minimum (environ 7 boîtes par tôle, inutilisable),
    car NEU ne contient aucune tôle saine pour pénaliser les alertes en trop. Le coût réel est donc plutôt
    surestimé. Le TD 2 le rappelait : le seuil qui maximise le F1 n'est pas forcément le bon."""
    return couts["fausse_alerte"] * c[1] + couts["defaut_manque"] * c[2]


SEUILS_CONFIANCE = [0.01, 0.02, 0.03] + [round(0.05 * k, 2) for k in range(1, 20)]


def regler_seuil_yolo(images_val, brutes_val, hp, couts):
    """Seuil de confiance qui minimise le coût total sur la validation."""
    return min(SEUILS_CONFIANCE,
               key=lambda s: cout_total(compter(images_val, garder(brutes_val, s), hp["seuil_iou"]), couts))


def figure_erreurs(images, predictions, seuil_iou, n=8):
    """Les n images où YOLO manque le plus de défauts. Vert : défauts annotés ; rouge : boîtes de YOLO.
    Dessin avec tp.dessiner_boites (TD 2) et tp.grille (TD 1)."""
    import matplotlib.pyplot as plt
    verites = [list(tp.lire_annotations(c)[0]) for c in images]
    manques = [evaluer_detections(p, v, seuil_iou=seuil_iou)["fn"] for p, v in zip(predictions, verites)]
    pires = np.argsort(manques, kind="stable")[::-1][:n]
    vignettes, titres = [], []
    for i in pires:
        img = tp.dessiner_boites(tp.lire_image_rgb(images[i]), verites[i], classes=[1] * len(verites[i]), epaisseur=2)
        boites = [b for b, _ in predictions[i]]
        vignettes.append(tp.dessiner_boites(img, boites, classes=[0] * len(boites), epaisseur=1))
        titres.append(f"{images[i].stem}\n{manques[i]} manqué(s) sur {len(verites[i])}, {len(boites)} boîte(s)")
    fig = tp.grille(vignettes, titres, n_col=4)
    chemin = commun.SORTIES / "tole_detection_erreurs_test.png"
    fig.savefig(chemin, dpi=120)
    plt.close(fig)
    return chemin


# --------------------------------------------------------------------------
# Étape du pipeline
# --------------------------------------------------------------------------
def lancer(reentrainer: bool = False, test: bool = False):
    hp = commun.HP_DETECTION
    temps = commun.lire_temps_entrainement(NOM)
    config = preparer_jeu_yolo()
    images_val = tp.lister_images(DOSSIER_YOLO, "val")

    # YOLO : chargé si sauvegardé, sinon entraîné puis copié dans projet/poids/.
    vient_d_etre_entraine = not FICHIER_YOLO.exists() or reentrainer
    if vient_d_etre_entraine:
        print(f"Entraînement de YOLOv8n : {hp['epoques']} époques, {hp['taille']} px")
        debut = time.perf_counter()
        best = entrainer_yolo(config, hp)
        temps["yolo"] = round(time.perf_counter() - debut, 1)
        shutil.copy(best, FICHIER_YOLO)
    modele = tp.charger_yolo(str(FICHIER_YOLO))

    # mAP@0.5 sur la validation (tient compte du type de défaut et du classement par confiance), par classe aussi.
    r = modele.val(data=str(config), split="val", imgsz=hp["taille"], workers=0, plots=False, verbose=False)
    map_par_classe = {tp.NEU_CLASSES[i]: round(float(ap), 3) for i, ap in zip(r.box.ap_class_index, r.box.ap50)}

    # Réglages sur la validation. La NMS est agnostique (toutes les boîtes comparées entre elles) : le comptage
    # ignore le type, deux boîtes de types différents sur le même défaut compteraient sinon comme une fausse alerte.
    # Les deux méthodes sont réglées au coût minimal, avec les coûts de commun.COUTS_TOLE.
    couts = commun.COUTS_TOLE
    nms = hp["nms"]
    brutes_val = tp.predictions_yolo(modele, images_val, conf=0.01, iou=nms, taille=hp["taille"], agnostique=True)
    seuil = regler_seuil_yolo(images_val, brutes_val, hp, couts)
    debut = time.perf_counter()
    comptages_baseline = compter_grille_baseline(images_val, hp)
    reglage = regler_baseline(comptages_baseline, couts)
    temps["baseline"] = round(time.perf_counter() - debut, 1)   # la baseline ne s'entraîne pas : on la règle
    commun.sauver_temps_entrainement(NOM, temps)

    c_yolo = compter(images_val, garder(brutes_val, seuil), hp["seuil_iou"])
    c_base = comptages_baseline[reglage]

    # Tableau comparatif : même validation, même métrique, temps mesurés de la même façon.
    predicteurs = {
        "baseline": lambda im: localiser_baseline(np.asarray(im.convert("L")), *reglage),
        "yolo": lambda im: modele.predict(im.convert("RGB"), conf=seuil, iou=nms, imgsz=hp["taille"],
                                          agnostic_nms=True, verbose=False),
    }
    infos = {
        "baseline": (f"Écart au fond local (flou {reglage[0]}, seuil {reglage[1]} σ, aire {reglage[2]} px)", c_base),
        "yolo": (f"YOLOv8n ({hp['epoques']} époques, {hp['taille']} px, NMS {nms}, confiance ≥ {seuil:.2f})", c_yolo),
    }
    lignes = []
    for cle, (nom, c) in infos.items():
        p, rap = precision_rappel(c)
        lignes.append({
            "méthode": nom,
            "rappel": f"{rap:.1%}",
            "défauts manqués": f"{c[2]} / {c[0] + c[2]}",
            "tôles ratées": f"{c[3]} / {len(images_val)}",
            "fausses alertes": c[1],
            "coût total": cout_total(c, couts),
            # La baseline ne s'entraîne pas : son coût de mise au point est le temps de sa grille de réglage.
            "entraînement / réglage (s)": temps.get(cle, "?"),
            "inférence (ms/image)": round(commun.mesurer_inference(predicteurs[cle], images_val), 1),
        })
    print(f"Validation : {len(images_val)} images, une boîte est juste si IoU ≥ {hp['seuil_iou']} (type ignoré) ; "
          f"réglages au coût minimal (fausse alerte = {couts['fausse_alerte']}, "
          f"défaut manqué = {couts['defaut_manque']})")
    commun.afficher_tableau(lignes)
    print(f"YOLO, mAP@0.5 de validation : {r.box.map50:.3f} ; par classe : {map_par_classe}")

    # Journal des essais : une ligne de plus à chaque entraînement, puis le tableau de tous les essais.
    if vient_d_etre_entraine:
        p, rap = precision_rappel(c_yolo)
        ajouter_essai({"date": time.strftime("%Y-%m-%d %H:%M"), "époques": hp["epoques"], "taille (px)": hp["taille"],
                       "appareil": nom_appareil(), "entraînement (s)": temps["yolo"],
                       "mAP@0.5": round(float(r.box.map50), 3), "seuil de confiance": seuil,
                       "précision": round(p, 3), "rappel": round(rap, 3), "F1": round(f1(c_yolo), 3),
                       "défauts manqués": c_yolo[2], "fausses alertes": c_yolo[1]})
    essais = lire_essais()
    if essais:
        print("\nEssais d'entraînement de YOLO (validation) :")
        commun.afficher_tableau(essais)

    # Évaluation sur le test (option --test) : une seule fois, avec les réglages choisis sur la validation.
    if test:
        images_test = tp.lister_images(DOSSIER_YOLO, "test")
        r_test = modele.val(data=str(config), split="test", imgsz=hp["taille"], workers=0, plots=False, verbose=False)
        brutes_test = tp.predictions_yolo(modele, images_test, conf=0.01, iou=nms, taille=hp["taille"],
                                          agnostique=True)
        comptages_test = {"baseline": compter(images_test, baseline_sur_images(images_test, *reglage), hp["seuil_iou"]),
                          "yolo": compter(images_test, garder(brutes_test, seuil), hp["seuil_iou"])}
        lignes_test = []
        for cle, c in comptages_test.items():
            p, rap = precision_rappel(c)
            lignes_test.append({"méthode": infos[cle][0], "rappel": f"{rap:.1%}",
                                "défauts manqués": f"{c[2]} / {c[0] + c[2]}",
                                "tôles ratées": f"{c[3]} / {len(images_test)}",
                                "fausses alertes": c[1], "coût total": cout_total(c, couts)})
        print(f"\nTEST ({len(images_test)} images, mesuré une seule fois) :")
        commun.afficher_tableau(lignes_test)
        print(f"YOLO, mAP@0.5 de test : {r_test.box.map50:.3f}")
        print(f"Exemples d'erreurs : {figure_erreurs(images_test, garder(brutes_test, seuil), hp['seuil_iou'])}")
        commun.sauver_resultats(f"{NOM}_test", {"comparaison_test": lignes_test, "map50_test": float(r_test.box.map50),
                                                "seuil_confiance_yolo": seuil, "nms_yolo": nms,
                                                "reglage_baseline": dict(zip(("sigma", "k", "aire"), reglage))})

    commun.sauver_resultats(NOM, {"comparaison_validation": lignes,
                                  "couts": couts, "map50_val": float(r.box.map50),
                                  "map50_val_par_classe": map_par_classe, "seuil_confiance_yolo": seuil,
                                  "nms_yolo": nms,
                                  "reglage_baseline": dict(zip(("sigma", "k", "aire"), reglage))})
