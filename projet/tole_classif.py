"""Partie 1a : classification du type de défaut des tôles (NEU-DET, 6 classes).

Référence sans deep learning : descripteurs faits main (HOG + histogramme LBP), normalisés, puis un SVM.
Deep learning : à définir (CNN pré-entraîné, feature extraction ou fine-tuning).

Code repris de l'ancien notebook projet/brique1_classification.py (supprimé).
"""
import time

import joblib
import numpy as np
from PIL import Image
from skimage.feature import hog, local_binary_pattern
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import commun

NOM = "tole_classif"
FICHIER_BASELINE = commun.POIDS / "tole_classif_baseline.joblib"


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
# Étape du pipeline
# --------------------------------------------------------------------------
def lancer(reentrainer: bool = False):
    images_train, y_train, images_val, y_val, images_test, y_test, noms = commun.charger_neu()

    # Référence : chargée si déjà sauvegardée, sinon entraînée puis sauvegardée.
    f_va, ms_par_image = calculer_descripteurs(images_val)
    if FICHIER_BASELINE.exists() and not reentrainer:
        svm_baseline = joblib.load(FICHIER_BASELINE)
    else:
        f_tr, _ = calculer_descripteurs(images_train)
        svm_baseline, C, _ = entrainer_baseline(f_tr, y_train, f_va, y_val)
        joblib.dump(svm_baseline, FICHIER_BASELINE)
        print(f"Baseline : C = {C} (choisi sur la validation)")
    acc_va = float(np.mean(svm_baseline.predict(f_va) == np.asarray(y_val)))
    print(f"Baseline classique : accuracy de validation = {acc_va:.1%}, descripteurs : {ms_par_image:.1f} ms/image")

    # TODO : modèle de deep learning, résultats par classe, évaluation unique sur le test.
    commun.sauver_resultats(NOM, {"baseline": {"accuracy_val": acc_va, "ms_par_image": ms_par_image}})
