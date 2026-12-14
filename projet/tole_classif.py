"""Partie 1a : classification du type de défaut des tôles (NEU-DET, 6 classes).

Référence sans deep learning : descripteurs faits main (HOG + histogramme LBP), normalisés, puis un SVM.
Deep learning : EfficientNet-B0 pré-entraîné sur ImageNet, de deux façons (TD 1, étapes 4 et 6) :
  - feature extraction : backbone figé, régression logistique sur ses vecteurs de sortie ;
  - fine-tuning : les derniers étages du backbone et une nouvelle tête sont réentraînés.

Code repris de l'ancien notebook projet/brique1_classification.py (supprimé) et du TD 1
(boucle de réglage du SVM : étape 5 ; feature extraction : étape 4 ; fine-tuning : étape 6).
"""
import time

import joblib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from skimage.feature import hog, local_binary_pattern
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import commun

tp = commun.tp
NOM = "tole_classif"
FICHIER_BASELINE = commun.POIDS / "tole_classif_baseline.joblib"
FICHIER_FE = commun.POIDS / "tole_classif_feature_extraction.joblib"
FICHIER_FT = commun.POIDS / "tole_classif_finetune.pt"


# --------------------------------------------------------------------------
# Référence sans deep learning
# --------------------------------------------------------------------------
def descripteurs(image):
    """image : PIL.Image -> vecteur numpy : HOG puis histogramme LBP."""
    # Redimensionnez l'image en 128 x 128.
    image = image.convert("L").resize((128, 128))
    gris_entier = np.array(image)      # valeurs de 0 à 255 : LBP travaille sur des entiers

    # HOG (histogram of oriented gradients) sur l'image en niveaux de gris
    gris = gris_entier / 255.0
    vecteur_hog = hog(gris, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))

    # LBP (Local Binary Patterns) compare chaque pixel à ses P voisins sur un cercle de rayon R et donne un code de motif.
    # L'histogramme de ces codes décrit la texture : utile pour crazing, pitted_surface, rolled-in_scale.
    P, R = 8, 1
    carte_lbp = local_binary_pattern(gris_entier, P=P, R=R, method="uniform")
    histogramme_lbp, _bords = np.histogram(carte_lbp, bins=P + 2, range=(0, P + 2))
    histogramme_lbp = histogramme_lbp / histogramme_lbp.sum()   # proportions : somme égale à 1

    return np.concatenate([vecteur_hog, histogramme_lbp])


def calculer_descripteurs(chemins):
    """Liste de chemins d'images -> (matrice N x D des descripteurs, temps moyen en ms par image)."""
    debut = time.perf_counter()
    X = np.stack([descripteurs(Image.open(c)) for c in chemins])
    ms_par_image = (time.perf_counter() - debut) / len(chemins) * 1000
    return X, ms_par_image


def entrainer_baseline(f_tr, y_train, f_va, y_val, poids_classes=None):
    """SVM RBF ; C et gamma choisis sur la validation. Renvoie (svm, (C, gamma) retenus, accuracy de validation).
    poids_classes ({classe: poids}, partie 2) : une erreur sur une classe pondérée coûte plus cher à l'entraînement."""
    meilleur = None
    for C, gamma in [(C, g) for C in (1, 10, 100) for g in ("scale", 1e-4, 1e-3, 1e-2)]:
        svm = make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma, kernel="rbf", class_weight=poids_classes))
        svm.fit(f_tr, y_train)
        acc = float(np.mean(svm.predict(f_va) == np.asarray(y_val)))
        if meilleur is None or acc > meilleur[0]:
            meilleur = (acc, (C, gamma), svm)
    acc_va, C, svm = meilleur
    return svm, C, acc_va


# --------------------------------------------------------------------------
# Deep learning 1 : feature extraction (TD 1, étape 4)
# --------------------------------------------------------------------------
def retirer_tete(modele):
    """Remplace la couche de classification par nn.Identity() et renvoie le modèle.
    Le modèle ne sort plus 1000 scores ImageNet mais son vecteur de features (1280 valeurs pour EfficientNet-B0)."""
    modele.fc = torch.nn.Identity()           # nom de la tête dans ResNet (torchvision)
    modele.classifier = torch.nn.Identity()   # ... dans EfficientNet (torchvision)
    modele.head = torch.nn.Identity()         # ... dans DeiT (timm)
    return modele


def calculer_embeddings(chemins, etiquettes):
    """Vecteurs de features EfficientNet-B0 (backbone figé, 224 px). Renvoie (matrice N x 1280, ms par image)."""
    modele = retirer_tete(tp.charger_modele("efficientnet_b0"))
    ds = tp.DatasetImages(chemins, etiquettes, tp.transformation(224))
    debut = time.perf_counter()
    E = tp.extraire_embeddings(modele, ds)
    return E, (time.perf_counter() - debut) / len(chemins) * 1000


def entrainer_feature_extraction(e_tr, y_train, e_va, y_val):
    """Régression logistique sur les embeddings standardisés. Le TD fixait C = 0,5 ; ici C est choisi sur la
    validation, comme celui du SVM, pour que la comparaison avec la baseline soit équitable."""
    meilleur = None
    for C in (0.1, 0.5, 2):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=C)).fit(e_tr, y_train)
        acc = float(np.mean(clf.predict(e_va) == np.asarray(y_val)))
        if meilleur is None or acc > meilleur[0]:
            meilleur = (acc, C, clf)
    acc_va, C, clf = meilleur
    return clf, C, acc_va


# --------------------------------------------------------------------------
# Deep learning 2 : fine-tuning (TD 1, étape 6)
# --------------------------------------------------------------------------
def construire_modele(n_classes):
    """EfficientNet-B0 pré-entraîné, avec une tête neuve à n_classes sorties."""
    modele = tp.charger_modele("efficientnet_b0")
    modele.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, n_classes))
    return modele


def geler_backbone(modele, n_etages_degeles):
    """Gèle tout sauf les n derniers étages de modele.features et modele.classifier. Renvoie le modèle."""
    for p in modele.parameters():                 # feature extraction : tout gelé...
        p.requires_grad = False
    if n_etages_degeles > 0:                      # ... puis on dégèle les n derniers étages
        for p in modele.features[-n_etages_degeles:].parameters():   # ([-0:] renverrait tout : cas traité à part)
            p.requires_grad = True
    for p in modele.classifier.parameters():      # ... et la nouvelle tête
        p.requires_grad = True
    return modele


def creer_optimiseur(modele, lr_tete, lr_backbone):
    """AdamW avec un learning rate pour la tête (apprise de zéro) et un plus faible pour le backbone dégelé."""
    groupes = [{"params": list(modele.classifier.parameters()), "lr": lr_tete}]
    backbone = [p for p in modele.features.parameters() if p.requires_grad]
    if backbone:                                  # pas de groupe vide si le backbone est entièrement gelé
        groupes.append({"params": backbone, "lr": lr_backbone})
    return torch.optim.AdamW(groupes, weight_decay=1e-4)


def entrainer_une_epoque(modele, chargeur, optimiseur, critere, appareil):
    """Entraîne le modèle sur un passage complet du chargeur. Renvoie la perte moyenne (float)."""
    pertes = 0
    modele.train()                                # BatchNorm, dropout : mode entraînement
    for x, y in chargeur:
        # Correction par rapport à la version du TD : les données doivent aller sur le même appareil que le
        # modèle (sans effet sur CPU, mais plantage sur GPU).
        x, y = x.to(appareil), y.to(appareil)
        optimiseur.zero_grad()
        perte = critere(modele(x), y)
        perte.backward()
        optimiseur.step()
        pertes += perte.item() * len(x)           # pondéré par la taille du lot (le dernier peut être plus petit)
    return pertes / len(chargeur.dataset)


def entrainer_finetune(images_train, y_train, images_val, y_val, n_classes, hp, poids_classes=None):
    """Fine-tuning avec les réglages hp (commun.HP_CLASSIF). Suit l'accuracy de validation à chaque époque.
    poids_classes ({classe: poids}, partie 2) : pondération de la perte. Renvoie (modèle, historique)."""
    tp.fixer_graine(commun.GRAINE)
    dev = tp.appareil()
    ds_tr = tp.DatasetImages(images_train, y_train, tp.transformation(hp["taille"], augmentation=True),
                             pre_redim=hp["pre_redim"])
    ds_va = tp.DatasetImages(images_val, y_val, tp.transformation(hp["taille"]), pre_redim=hp["pre_redim"])
    chargeur = torch.utils.data.DataLoader(ds_tr, batch_size=32, shuffle=True, num_workers=0)
    modele = geler_backbone(construire_modele(n_classes), hp["n_etages_degeles"]).to(dev)
    optimiseur = creer_optimiseur(modele, hp["lr_tete"], hp["lr_backbone"])
    poids = None
    if poids_classes:
        poids = torch.tensor([poids_classes[c] for c in range(n_classes)], dtype=torch.float32).to(dev)
    critere = nn.CrossEntropyLoss(weight=poids, label_smoothing=0.1)   # limite l'excès de confiance (comme au TD)
    historique = {"perte": [], "accuracy_val": [], "config": dict(hp)}
    debut = time.perf_counter()
    for epoque in range(hp["epoques"]):
        historique["perte"].append(entrainer_une_epoque(modele, chargeur, optimiseur, critere, dev))
        pred, _ = tp.predire(modele, ds_va)       # suivi sur la validation : le test reste intact
        historique["accuracy_val"].append(float(np.mean(pred == np.asarray(y_val))))
        print(f"  époque {epoque + 1} : perte {historique['perte'][-1]:.3f}, "
              f"accuracy de validation {historique['accuracy_val'][-1]:.1%}")
    historique["duree_s"] = round(time.perf_counter() - debut)
    return modele, historique


# --------------------------------------------------------------------------
# Résultats par classe (TD 1, étape 7)
# --------------------------------------------------------------------------
def paires_les_plus_confondues(matrice, noms, k=5):
    """matrice[i, j] = nombre d'images de classe i prédites j. Renvoie [(nom_i, nom_j, nombre), ...].
    TD1 TODO 6"""
    paires = []
    for i in range(len(noms)):
        for j in range(len(noms)):
            if i != j and matrice[i, j] > 0:
                paires.append((noms[i], noms[j], int(matrice[i, j])))
    paires.sort(key=lambda paire: paire[2], reverse=True)
    return paires[:k]


def resultats_par_classe(y_vrai, predictions, noms, titres, partie):
    """Pour chaque méthode : matrice de confusion (tp.matrice_confusion, TD 1 étape 7) enregistrée dans sorties/,
    avec le nombre d'images dans chaque case, et les paires les plus confondues. partie : "validation" ou "test"."""
    import matplotlib.pyplot as plt
    confusions = {}
    for cle, pred in predictions.items():
        matrice, fig = tp.matrice_confusion(y_vrai, pred, noms, taille=5)
        ax = fig.axes[0]
        for i in range(len(noms)):
            for j in range(len(noms)):
                ax.text(j, i, int(matrice[i, j]), ha="center", va="center", fontsize=9,
                        color="white" if matrice[i, j] > matrice.max() / 2 else "black")
        ax.set_title(f"{titres[cle]} ({partie})", fontsize=8)
        fig.tight_layout()
        suffixe = "" if partie == "validation" else f"_{partie}"
        fig.savefig(commun.SORTIES / f"tole_classif_confusion_{cle}{suffixe}.png", dpi=120)
        plt.close(fig)
        confusions[cle] = paires_les_plus_confondues(matrice, noms)
        print(f"{titres[cle]} : confusions (réel -> prédit, nombre) : {confusions[cle] or 'aucune'}")
    return confusions


def figure_erreurs(images, y_vrai, predictions, noms):
    """Images de test mal classées par le modèle retenu (EfficientNet-B0 fine-tuné), affichées avec tp.grille (TD 1)."""
    import matplotlib.pyplot as plt
    y_vrai, pred = np.asarray(y_vrai), np.asarray(predictions["finetune"])
    erreurs = np.flatnonzero(pred != y_vrai)
    fig = tp.grille([tp.lire_image_rgb(images[i]) for i in erreurs],
                    [f"réel : {noms[y_vrai[i]]}\nprédit : {noms[pred[i]]}" for i in erreurs],
                    n_col=max(1, len(erreurs)), taille=3)
    chemin = commun.SORTIES / "tole_classif_erreurs_test.png"
    fig.savefig(chemin, dpi=120)
    plt.close(fig)
    return chemin


# --------------------------------------------------------------------------
# Comparaison des temps
# --------------------------------------------------------------------------
# Mesure des temps d'inférence et affichage du tableau : fonctions partagées, dans commun.py.


# --------------------------------------------------------------------------
# Étape du pipeline
# --------------------------------------------------------------------------
def lancer(reentrainer: bool = False, test: bool = False):
    images_train, y_train, images_val, y_val, images_test, y_test, noms = commun.charger_neu()
    temps = commun.lire_temps_entrainement(NOM)
    hp = commun.HP_CLASSIF

    # Référence : chargée si déjà sauvegardée, sinon entraînée puis sauvegardée.
    f_va, _ = calculer_descripteurs(images_val)
    if FICHIER_BASELINE.exists() and not reentrainer:
        svm_baseline = joblib.load(FICHIER_BASELINE)
    else:
        debut = time.perf_counter()               # entraînement = descripteurs de l'entraînement + grille sur C
        f_tr, _ = calculer_descripteurs(images_train)
        svm_baseline, C, _ = entrainer_baseline(f_tr, y_train, f_va, y_val)
        temps["baseline"] = round(time.perf_counter() - debut, 1)
        joblib.dump(svm_baseline, FICHIER_BASELINE)
        print(f"Baseline : C = {C} (choisi sur la validation)")
    acc_va = float(np.mean(svm_baseline.predict(f_va) == np.asarray(y_val)))

    # Feature extraction : même logique (charger si sauvegardé, sinon entraîner puis sauvegarder).
    e_va, _ = calculer_embeddings(images_val, y_val)
    if FICHIER_FE.exists() and not reentrainer:
        clf_fe = joblib.load(FICHIER_FE)
    else:
        debut = time.perf_counter()               # entraînement = embeddings de l'entraînement + grille sur C
        e_tr, _ = calculer_embeddings(images_train, y_train)
        clf_fe, C, _ = entrainer_feature_extraction(e_tr, y_train, e_va, y_val)
        temps["feature_extraction"] = round(time.perf_counter() - debut, 1)
        joblib.dump(clf_fe, FICHIER_FE)
        print(f"Feature extraction : C = {C} (choisi sur la validation)")
    acc_fe = float(np.mean(clf_fe.predict(e_va) == np.asarray(y_val)))

    # Fine-tuning : réglages lus dans commun.HP_CLASSIF.
    if FICHIER_FT.exists() and not reentrainer:
        sauvegarde = torch.load(FICHIER_FT, map_location="cpu")
        modele_ft = construire_modele(len(noms))
        modele_ft.load_state_dict(sauvegarde["etat"])
        historique = sauvegarde["historique"]
    else:
        print(f"Fine-tuning : {hp}")
        modele_ft, historique = entrainer_finetune(images_train, y_train, images_val, y_val, len(noms), hp)
        etat = {k: v.detach().cpu() for k, v in modele_ft.state_dict().items()}
        torch.save({"etat": etat, "historique": historique}, FICHIER_FT)
    temps["finetune"] = historique.get("duree_s")
    ds_va = tp.DatasetImages(images_val, y_val, tp.transformation(hp["taille"]), pre_redim=hp["pre_redim"])
    pred_ft, _ = tp.predire(modele_ft, ds_va)
    acc_ft = float(np.mean(pred_ft == np.asarray(y_val)))
    commun.sauver_temps_entrainement(NOM, temps)

    # Tableau comparatif : même validation, même métrique, temps mesurés de la même façon.
    modele_fe = retirer_tete(tp.charger_modele("efficientnet_b0")).eval()
    t_fe, t_ft = tp.transformation(224), tp.transformation(hp["taille"])
    modele_ft.cpu().eval()      # tp.predire l'a mis sur le GPU : les deux CNN sont mesurés sur CPU, comme modele_fe
    predicteurs = {
        "baseline": lambda im: svm_baseline.predict(descripteurs(im)[None])[0],
        "feature_extraction": lambda im: clf_fe.predict(modele_fe(t_fe(im.convert("RGB"))[None]).numpy())[0],
        "finetune": lambda im: int(modele_ft(t_ft(im.convert("RGB"))[None]).argmax(1)[0]),
    }
    infos = {
        "baseline": ("HOG + LBP + SVM", acc_va),
        "feature_extraction": ("EfficientNet-B0 figé + régression logistique", acc_fe),
        "finetune": (f"EfficientNet-B0 fine-tuné ({historique['config']['n_etages_degeles']} étages)", acc_ft),
    }
    lignes = []
    for cle, (nom, acc) in infos.items():
        lignes.append({
            "méthode": nom,
            "accuracy val": f"{acc:.1%}",
            "erreurs": f"{round((1 - acc) * len(y_val))} / {len(y_val)}",
            "entraînement (s)": temps.get(cle, "?"),
            "inférence (ms/image)": round(commun.mesurer_inference(predicteurs[cle], images_val), 1),
        })
    commun.afficher_tableau(lignes)

    # Résultats par classe sur la validation (TD 1, étape 7) : matrice de confusion et paires les plus confondues.
    titres = {cle: nom for cle, (nom, _) in infos.items()}
    predictions_val = {"baseline": svm_baseline.predict(f_va), "feature_extraction": clf_fe.predict(e_va),
                       "finetune": pred_ft}
    confusions = resultats_par_classe(y_val, predictions_val, noms, titres, "validation")

    # Évaluation sur le test (option --test) : une seule fois, avec les modèles et réglages figés ci-dessus.
    if test:
        f_te, _ = calculer_descripteurs(images_test)
        e_te, _ = calculer_embeddings(images_test, y_test)
        ds_te = tp.DatasetImages(images_test, y_test, tp.transformation(hp["taille"]), pre_redim=hp["pre_redim"])
        predictions_test = {"baseline": svm_baseline.predict(f_te), "feature_extraction": clf_fe.predict(e_te),
                            "finetune": tp.predire(modele_ft, ds_te)[0]}
        lignes_test = []
        for cle, pred in predictions_test.items():
            n_err = int(np.sum(np.asarray(pred) != np.asarray(y_test)))
            lignes_test.append({"méthode": titres[cle], "accuracy test": f"{1 - n_err / len(y_test):.1%}",
                                "erreurs": f"{n_err} / {len(y_test)}"})
        print(f"\nTEST ({len(y_test)} images, mesuré une seule fois) :")
        commun.afficher_tableau(lignes_test)
        confusions_test = resultats_par_classe(y_test, predictions_test, noms, titres, "test")
        print(f"Exemples d'erreurs : {figure_erreurs(images_test, y_test, predictions_test, noms)}")
        commun.sauver_resultats(f"{NOM}_test", {"comparaison_test": lignes_test, "confusions_test": confusions_test})

    commun.sauver_resultats(NOM, {"comparaison_validation": lignes, "confusions_validation": confusions,
                                  "historique_finetune": historique,
                                  "machine": f"{tp.appareil()}, {torch.get_num_threads()} threads"})
