"""Partie 1a : classification du type de défaut des tôles (NEU-DET, 6 classes).

Référence sans deep learning : descripteurs faits main (HOG + histogramme LBP), normalisés, puis un SVM.
Deep learning : EfficientNet-B0 pré-entraîné sur ImageNet, de deux façons (TD 1, étapes 4 et 6) :
  - feature extraction : backbone figé, régression logistique sur ses vecteurs de sortie ;
  - fine-tuning : les derniers étages du backbone et une nouvelle tête sont réentraînés.

Code repris de l'ancien notebook projet/brique1_classification.py (supprimé) et du TD 1
(boucle de réglage du SVM : étape 5 ; feature extraction : étape 4 ; fine-tuning : étape 6).
"""
import json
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


def entrainer_baseline(f_tr, y_train, f_va, y_val):
    """SVM RBF ; C choisi sur la validation parmi 1, 10 et 100. Renvoie (svm, C retenu, accuracy de validation)."""
    meilleur = None
    for C in (1, 10, 100):
        svm = make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf")).fit(f_tr, y_train)
        acc = float(np.mean(svm.predict(f_va) == np.asarray(y_val)))
        if meilleur is None or acc > meilleur[0]:
            meilleur = (acc, C, svm)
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


def entrainer_finetune(images_train, y_train, images_val, y_val, n_classes, hp):
    """Fine-tuning avec les réglages hp (commun.HP_CLASSIF). Suit l'accuracy de validation à chaque époque.
    Renvoie (modèle, historique)."""
    tp.fixer_graine(commun.GRAINE)
    dev = tp.appareil()
    ds_tr = tp.DatasetImages(images_train, y_train, tp.transformation(hp["taille"], augmentation=True),
                             pre_redim=hp["pre_redim"])
    ds_va = tp.DatasetImages(images_val, y_val, tp.transformation(hp["taille"]), pre_redim=hp["pre_redim"])
    chargeur = torch.utils.data.DataLoader(ds_tr, batch_size=32, shuffle=True, num_workers=0)
    modele = geler_backbone(construire_modele(n_classes), hp["n_etages_degeles"]).to(dev)
    optimiseur = creer_optimiseur(modele, hp["lr_tete"], hp["lr_backbone"])
    critere = nn.CrossEntropyLoss(label_smoothing=0.1)   # limite l'excès de confiance (comme au TD)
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
# Comparaison des temps
# --------------------------------------------------------------------------
FICHIER_TEMPS = commun.POIDS / "tole_classif_temps_entrainement.json"


def lire_temps_entrainement():
    """Durées d'entraînement mesurées lors du dernier entraînement de chaque méthode (en secondes).
    Elles sont gardées à côté des poids : quand un modèle est seulement rechargé, on connaît encore son coût."""
    if FICHIER_TEMPS.exists():
        return json.loads(FICHIER_TEMPS.read_text(encoding="utf-8"))
    return {}


def sauver_temps_entrainement(temps):
    FICHIER_TEMPS.write_text(json.dumps(temps, indent=2), encoding="utf-8")


@torch.no_grad()
def mesurer_inference(predire_une_image, chemins, n_images=50, n_echauffement=5):
    """Temps médian (ms) pour classer UNE image, du prétraitement à la classe prédite : c'est la situation de la
    ligne, où les images arrivent une par une. Les images sont chargées en mémoire avant la mesure, pour que le
    disque ne compte pas (sinon la première méthode mesurée serait pénalisée). Mesure identique pour toutes."""
    images = [Image.open(c).copy() for c in chemins[:n_images]]   # .copy() force la lecture complète du fichier
    for im in images[:n_echauffement]:            # échauffement : premiers appels plus lents (allocations, caches)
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


# --------------------------------------------------------------------------
# Étape du pipeline
# --------------------------------------------------------------------------
def lancer(reentrainer: bool = False):
    images_train, y_train, images_val, y_val, images_test, y_test, noms = commun.charger_neu()
    temps = lire_temps_entrainement()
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
    sauver_temps_entrainement(temps)

    # Tableau comparatif : même validation, même métrique, temps mesurés de la même façon.
    modele_fe = retirer_tete(tp.charger_modele("efficientnet_b0")).eval()
    t_fe, t_ft = tp.transformation(224), tp.transformation(hp["taille"])
    modele_ft.eval()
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
            "inférence (ms/image)": round(mesurer_inference(predicteurs[cle], images_val), 1),
        })
    afficher_tableau(lignes)

    # TODO : résultats par classe (matrice de confusion), puis évaluation unique sur le test.
    commun.sauver_resultats(NOM, {"comparaison_validation": lignes, "historique_finetune": historique,
                                  "machine": f"{tp.appareil()}, {torch.get_num_threads()} threads"})
