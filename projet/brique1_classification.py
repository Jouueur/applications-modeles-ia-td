import marimo

__generated_with = "0.25.1"
app = marimo.App(
    width="medium",
    app_title="Usine 4.0 - Brique à nommer",
    auto_download=["html"],
)


@app.cell(hide_code=True)
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    # Le dossier outils/ est à la racine du dépôt, un niveau au-dessus de projet/.
    sys.path.insert(0, str(Path(mo.notebook_dir()).parent / "outils"))
    import tp_utils as tp

    plt.rcParams["figure.dpi"] = 90
    return mo, np, tp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Projet Usine 4.0 — Brique ... : titre de la brique

    **Groupe :** ... · **Membres :** BROSSET Marius, TATAR Efe

    **Mode d'emploi de ce modèle**

    - Copiez ce fichier dans `projet/` (par exemple sous le nom indiqué à la fin du TD,
      `brique1_classification.py` ; le sujet est dans `projet/SUJET.md`),
      puis ouvrez la copie : `marimo edit projet/brique1_classification.py`.
    - Les fonctions fournies restent accessibles par `tp.` (chargement des données, affichage, cache).
      Les fonctions que vous avez écrites dans un TD ne s'importent pas d'un notebook à l'autre : copiez dans
      une cellule de cette brique celles dont vous avez besoin.
    - Dans une cellule, une variable dont le nom commence par un tiret bas reste locale à la cellule.
    - Fixez les graines (`tp.fixer_graine(0)`) et gardez les résultats des calculs longs
      (`tp.sauver_cache`, `tp.charger_cache`) pour ne pas les relancer à chaque ouverture.
    - Ne réglez rien sur le jeu de test : gardez une partie des données pour la validation, et ne mesurez sur
      le test qu'une fois vos choix faits.
    - Remplacez les `...` par votre travail et supprimez ce mode d'emploi avant le rendu.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. La question et les données

    Quelle question métier cette brique traite-t-elle ? Quelles données, en quelle quantité, comment
    sont-elles découpées (entraînement, validation, test) ?

    ...
    """)
    return


@app.cell
def _(tp):
    # Chargement et découpage des données. Exemple pour les images NEU (voir outils/tp_utils.py) :
    (images_train, y_train, images_val, y_val, images_test, y_test,
    noms) = tp.charger_neu(n_train_par_classe=30, n_val_par_classe=20, n_test_par_classe=100)
    dossier_donnees = tp.DONNEES
    return images_train, images_val, y_train, y_val


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. La baseline classique

    Une méthode sans réseau de neurones, raisonnable pour ce problème : laquelle, pourquoi, quel score ?

    ### Quelle méthode ?
    Des descripteurs faits main (HOG + histogramme LBP), normalisés, puis un SVM

    ### Pourquoi ?


    ### Quel score ?
    Accuracy de validation = **77.5%**

    Temps de calcul des descripteurs : **25.7 ms par image**
    """)
    return


@app.cell
def _():
    from PIL import Image
    from skimage.feature import hog, local_binary_pattern


    return Image, hog, local_binary_pattern


@app.cell
def _(hog, local_binary_pattern, np):
    def descripteurs_brique(image):
        """image : PIL.Image -> vecteur numpy : HOG (puis LBP à l'étape suivante)."""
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
    
    
    
        # puis gardez son score sur le test, mesuré une seule fois.
    score_baseline = None
    return descripteurs_brique, score_baseline


@app.cell
def _(Image, descripteurs_brique, images_train):
    descripteurs_brique(Image.open(images_train[0])).shape
    return


@app.cell
def _(
    descripteurs_brique,
    images_train,
    images_val,
    mo,
    np,
    tp,
    y_train,
    y_val,
):
    import time
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC


    # Même démarche qu'à l'étape 5 du TD 1 : transform=lambda x: x garde l'image brute (PIL),
    # image_brute(i) ouvre le fichier, et descripteurs_brique en tire le vecteur HOG + LBP.

    # Aller chercher les images du dataset
    _ds_tr = tp.DatasetImages(images_train, y_train, transform=lambda x: x)
    _ds_va = tp.DatasetImages(images_val, y_val, transform=lambda x: x)

    # Start du chronomètre
    _t = time.perf_counter()

    # Calculs des descripteurs
    _f_tr = np.stack([descripteurs_brique(_ds_tr.image_brute(i))
                        for i in mo.status.progress_bar(range(len(_ds_tr)), title="Descripteurs (entraînement)")])
    _f_va = np.stack([descripteurs_brique(_ds_va.image_brute(i)) for i in range(len(_ds_va))])

    # Calcul du temps de la baseline
    ms_par_image_baseline = (time.perf_counter() - _t) / (len(_f_tr) + len(_f_va)) * 1000

    # 
    _meilleur = None
    for _C in (1, 10, 100):
        _svm = make_pipeline(StandardScaler(), SVC(C=_C, kernel="rbf")).fit(_f_tr, y_train)
        _acc = float(np.mean(_svm.predict(_f_va) == np.asarray(y_val)))
        if _meilleur is None or _acc > _meilleur[0]:
            _meilleur = (_acc, _C, _svm)
    _acc_va, _C, svm_baseline = _meilleur

    mo.md(f"Baseline classique : accuracy de validation = **{_acc_va:.1%}** (C = {_C}, choisi sur la validation parmi 1, 10 et 100).")

    return (ms_par_image_baseline,)


@app.cell
def _(mo, ms_par_image_baseline):
    mo.md(f"temps de calcul des descripteurs : **{ms_par_image_baseline:.1f} ms par image**.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. L'approche par deep learning

    Quel modèle, quelle stratégie d'adaptation, quels réglages essayés (comparés sur la validation) ?

    ### Quel modèle ?

    | | Feature extraction | Fine-tuning |
    |---|---|---|
    | Ce qu'on entraîne | uniquement la nouvelle tête | la tête et tout ou partie du réseau (dans ce TD : les derniers étages) |
    | Coût | très faible (on calcule les features une fois) | plus élevé (passes avant et arrière) |
    | Quand l'utiliser | peu de données, domaine proche d'ImageNet | <mark>plus de données ; d'autant plus d'étages dégelés que le domaine est éloigné</mark> |
    | Risque | plafonne si le domaine est très différent | surapprentissage, oubli des features utiles |

    ### Quelle stratégie d'adaptation ?


    ### Quels réglages essayer ?
    """)
    return


@app.cell
def _():
    # Votre modèle : remplacez cette ligne par votre code ; réglez-le sur la validation,
    # puis gardez son score sur le test, mesuré une seule fois.
    score_modele = None
    return (score_modele,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Résultats et analyse

    Tableau comparatif (mêmes données, même métrique pour toutes les méthodes), cas d'échec, seuil ou réglage
    retenu et sa justification en termes de coût métier.

    ...
    """)
    return


@app.cell
def _(mo, score_baseline, score_modele, tp):
    # Une ligne par méthode, la même métrique pour toutes ; ajoutez ensuite vos figures et vos cas d'échec.
    tableau_final = [
        {"méthode": "baseline classique", "score sur le test": score_baseline},
        {"méthode": "deep learning", "score sur le test": score_modele},
    ]
    tp.tableau(tableau_final, mo)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Fiche de décision

    | Rubrique | Votre réponse |
    |---|---|
    | Problème métier | ... |
    | Baseline classique et son score | ... |
    | Modèle retenu et pourquoi | ... |
    | Métrique principale et score obtenu | ... |
    | Seuil ou réglage retenu, justification métier | ... |
    | Coût (annotation, entraînement, inférence, matériel) | ... |
    | Principaux cas d'échec | ... |
    | Le deep learning est-il justifié ici ? | ... |
    | Déployable en l'état ? Sinon, que manque-t-il ? | ... |
    """)
    return


if __name__ == "__main__":
    app.run()
