"""Partie 3 : détection d'anomalies sur les pompes (SKAB), assez tôt pour intervenir.

Données : tp.charger_skab(). Protocole B du TD 3 : les 400 premières secondes de chaque expérience sont le
fonctionnement normal de la pompe ; elles servent à normaliser l'expérience (moyenne et écart-type de ces 400 s).
Les expériences sont réparties, dans l'ordre chronologique, entre validation (première moitié de chaque groupe)
et test (seconde moitié). Les modèles apprennent sur les 400 premières secondes des expériences de VALIDATION
seulement : le test ne sert jamais à l'apprentissage. Le seuil de chaque détecteur est choisi au coût minimal
(commun.COUTS_POMPE) sur la suite des expériences de validation, puis appliqué tel quel au test.
Résultats expérience par expérience : anomalie détectée ou non, fausses alertes, délai avant la première alerte.
"""
import time

import numpy as np
import torch
from torch import nn

import commun

tp = commun.tp

NOM = "pompes"
FICHIER_AE = commun.POIDS / "pompes_autoencodeur.pt"


# --------------------------------------------------------------------------
# Données
# --------------------------------------------------------------------------
def decouper_experiences(skab, n_normal):
    """Répartit les expériences entre validation et test, dans l'ordre chronologique à l'intérieur de chaque groupe
    (valve1, valve2, other) : la première moitié en validation, la seconde en test.
    Une expérience dont l'anomalie commence avant n_normal secondes est écartée (other/1) : ses premières secondes
    ne sont pas un fonctionnement normal."""
    validation, test = [], []
    for groupe in ["valve1", "valve2", "other"]:
        # 1. Garder les expériences utilisables
        gardees = []
        for numero, df in enumerate(skab[groupe]):
            debut_anomalie = int(df["anomaly"].to_numpy().argmax())
            if debut_anomalie < n_normal:
                print(f"  {groupe}/{numero} écartée : l'anomalie commence à {debut_anomalie} s")
                continue
            gardees.append((f"{groupe}/{numero}", df))

        # 2. Les trier par date de début (other/0-3 datent du 1er mars, other/4-13 du 8 février)
        gardees.sort(key=lambda experience: experience[1]["datetime"].iloc[0])

        # 3. Première moitié (arrondie au-dessus) en validation, le reste en test
        n_val = (len(gardees) + 1) // 2
        validation += gardees[:n_val]
        test += gardees[n_val:]
    return validation, test


def decouper_et_normaliser(valeurs, n_train, n_val, n_test):
    """Découpage chronologique puis normalisation avec les statistiques de l'entraînement.
    Reprise du TD 3 (TODO 1) ; seul ajout : + 1e-8 pour ne jamais diviser par zéro (comme à l'étape 9 du TD)."""
    train = valeurs[:n_train]
    val = valeurs[n_train:n_train + n_val]
    test = valeurs[n_train + n_val:n_train + n_val + n_test]
    moyenne = train.mean(axis=0)
    ecart_type = train.std(axis=0) + 1e-8
    train = (train - moyenne) / ecart_type
    val = (val - moyenne) / ecart_type
    test = (test - moyenne) / ecart_type
    return train, val, test, moyenne, ecart_type


def fenetres(valeurs, debut, taille, pas):
    """Fenêtres glissantes d'une partie d'expérience qui commence à la seconde `debut`.
    Renvoie les fenêtres (N, taille, capteurs) et, pour chacune, la seconde où elle se termine : c'est le moment
    où l'alerte peut être levée, puisqu'il faut attendre la fin de la fenêtre pour la juger."""
    X = tp.fenetres_glissantes(valeurs, taille, pas)
    fins = []
    for i in range(len(X)):
        fins.append(debut + i * pas + taille)
    return X, np.array(fins)


def preparer(experiences, hp):
    """Pour chaque expérience : fenêtres de la partie normale (n_normal premières secondes), fenêtres de la suite,
    fin de chaque fenêtre de la suite, début et fin de l'anomalie (en secondes depuis le début de l'expérience)."""
    preparees = []
    for nom, df in experiences:
        valeurs = df[tp.SKAB_CAPTEURS].to_numpy(dtype=np.float32)
        n_suite = len(valeurs) - hp["n_normal"]
        normal, suite, _, _, _ = decouper_et_normaliser(valeurs, hp["n_normal"], n_suite, 0)
        X_normal, _ = fenetres(normal, 0, hp["taille_fenetre"], hp["pas"])
        X_suite, fins = fenetres(suite, hp["n_normal"], hp["taille_fenetre"], hp["pas"])

        anomalie = df["anomaly"].to_numpy()
        secondes_en_anomalie = np.where(anomalie == 1)[0]
        preparees.append({
            "nom": nom,
            "X_normal": X_normal,
            "X_suite": X_suite,
            "fins": fins,
            "debut_anomalie": int(secondes_en_anomalie[0]),
            "fin_anomalie": int(secondes_en_anomalie[-1]),
        })
    return preparees


# --------------------------------------------------------------------------
# Détecteurs
# --------------------------------------------------------------------------
class AutoencodeurConv(nn.Module):
    """Autoencodeur convolutif du TD 3 (étape 5), repris sans changement."""

    def __init__(self, canaux):
        super().__init__()
        self.encodeur = nn.Sequential(
            nn.Conv1d(canaux, 16, 5, stride=2, padding=2), nn.ReLU(),   # longueur divisée par 2
            nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(),       # encore divisée par 2
            nn.Conv1d(32, 8, 3, padding=1))                             # le code : 8 canaux
        self.decodeur = nn.Sequential(
            nn.ConvTranspose1d(8, 32, 4, stride=2, padding=1), nn.ReLU(),   # longueur multipliée par 2
            nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(16, canaux, 3, padding=1))

    def forward(self, x):                   # x : (lot, temps, canaux)
        code = self.encodeur(x.transpose(1, 2))
        return self.decodeur(code).transpose(1, 2)


def obtenir_autoencodeur(X_train, hp, reentrainer, temps):
    """Charge l'autoencodeur depuis poids/ s'il existe, sinon l'entraîne et le sauvegarde (TD 3, étape 5)."""
    tp.fixer_graine(commun.GRAINE)   # avant la création du modèle : ses poids initiaux en dépendent
    autoencodeur = AutoencodeurConv(X_train.shape[2])
    if reentrainer or not FICHIER_AE.exists():
        debut = time.perf_counter()
        autoencodeur, pertes = tp.entrainer_autoencodeur(autoencodeur, X_train, epoques=hp["epoques_ae"])
        temps["autoencodeur"] = round(time.perf_counter() - debut, 1)
        torch.save({"etat": autoencodeur.state_dict(), "pertes": pertes}, FICHIER_AE)
    else:
        sauvegarde = torch.load(FICHIER_AE, map_location="cpu")
        autoencodeur.load_state_dict(sauvegarde["etat"])
    return autoencodeur.to(tp.appareil()).eval()


def erreur_reconstruction(modele, X):
    """Une erreur quadratique moyenne par fenêtre : tableau numpy de forme (N,). TD 3, TODO 7."""
    x = torch.as_tensor(X, dtype=torch.float32).to(tp.appareil())
    with torch.no_grad():
        reconstruction = modele(x)
    return ((reconstruction - x) ** 2).mean(dim=(1, 2)).cpu().numpy()


def calculer_scores(X_train, experiences, autoencodeur):
    """Score d'anomalie de chaque fenêtre de la suite de chaque expérience, pour les trois détecteurs du TD 3
    (étape 9) : autoencodeur, PCA et Isolation Forest.
    Renvoie {détecteur : [scores de l'expérience 1, scores de l'expérience 2, ...]}."""
    # Toutes les fenêtres à la suite, pour appeler chaque détecteur une seule fois
    X_suite = np.concatenate([exp["X_suite"] for exp in experiences])
    tous = {
        "Autoencodeur (deep learning)": erreur_reconstruction(autoencodeur, X_suite),
        **tp.scores_classiques(X_train, X_suite, graine=commun.GRAINE),   # PCA et Isolation Forest, TD 3
    }
    # Puis on redécoupe expérience par expérience
    scores = {}
    for detecteur, s in tous.items():
        scores[detecteur] = []
        debut = 0
        for exp in experiences:
            n = len(exp["X_suite"])
            scores[detecteur].append(s[debut:debut + n])
            debut += n
    return scores


# --------------------------------------------------------------------------
# Évaluation expérience par expérience
# --------------------------------------------------------------------------
def analyser_experience(scores, exp, seuil):
    """Ce que verrait le technicien sur une expérience, avec un seuil donné.

    - fausses alertes : alertes levées AVANT le début de l'anomalie. Plusieurs fenêtres d'affilée au-dessus du
      seuil ne font qu'une alerte (l'alarme reste allumée, on ne se déplace qu'une fois) ;
    - détectée : au moins une alerte entre le début et la fin de l'anomalie ;
    - délai : secondes entre le début de l'anomalie et la première alerte (None si non détectée).
    Après la fin de l'anomalie, on ne compte plus rien : la pompe a été arrêtée (ou la panne est arrivée)."""
    alertes = scores > seuil
    fausses_alertes = 0
    precedente_en_alerte = False
    delai = None
    for alerte, fin in zip(alertes, exp["fins"]):
        # fin est exclusive : la dernière seconde de la fenêtre est fin - 1
        if fin <= exp["debut_anomalie"]:                      # fenêtre entièrement avant l'anomalie
            if alerte and not precedente_en_alerte:
                fausses_alertes += 1
            precedente_en_alerte = alerte
        elif fin <= exp["fin_anomalie"] and alerte:          # première alerte pendant l'anomalie
            delai = int(fin - exp["debut_anomalie"])
            break
    return {"détectée": delai is not None, "fausses alertes": fausses_alertes, "délai (s)": delai}


def cout_total(scores_par_exp, experiences, seuil):
    """Coût total sur un ensemble d'expériences (commun.COUTS_POMPE), et le détail de chaque expérience."""
    details, cout = [], 0
    for scores, exp in zip(scores_par_exp, experiences):
        r = analyser_experience(scores, exp, seuil)
        cout += commun.COUTS_POMPE["fausse_alerte"] * r["fausses alertes"]
        if not r["détectée"]:
            cout += commun.COUTS_POMPE["panne_manquee"]
        details.append(r)
    return cout, details


def regler_seuil(scores_par_exp, experiences):
    """Seuil au coût minimal sur la validation. Candidats : les centiles 0 ; 0,5 ; ... ; 100 des scores de
    validation (même idée qu'au TD 3, étape 6, sur une grille plus fine). À coût égal, le plus bas l'emporte :
    il donne l'alerte plus tôt."""
    tous = np.concatenate(scores_par_exp)
    candidats = np.percentile(tous, np.arange(0, 100.5, 0.5))
    couts = []
    for seuil in candidats:
        cout, _ = cout_total(scores_par_exp, experiences, seuil)
        couts.append(cout)
    return float(candidats[int(np.argmin(couts))])     # argmin garde le premier : le seuil le plus bas


def resumer(details, cout, seuil):
    """Une ligne de tableau pour un détecteur : bilan sur toutes les expériences."""
    delais = [r["délai (s)"] for r in details if r["détectée"]]
    return {
        "seuil": round(seuil, 4),
        "détectées": f"{len(delais)}/{len(details)}",
        "fausses alertes": sum(r["fausses alertes"] for r in details),
        "délai médian (s)": int(np.median(delais)) if delais else None,
        "délai max (s)": max(delais) if delais else None,
        "coût": cout,
    }


def tableau_experiences(experiences, details):
    """Détail expérience par expérience pour un détecteur."""
    lignes = []
    for exp, r in zip(experiences, details):
        lignes.append({"expérience": exp["nom"], "début anomalie (s)": exp["debut_anomalie"], **r})
    commun.afficher_tableau(lignes)
    return lignes


# --------------------------------------------------------------------------
# Étape complète
# --------------------------------------------------------------------------
def lancer(reentrainer: bool = False, test: bool = False):
    hp = commun.HP_POMPES
    skab = tp.charger_skab()      # télécharge les données au premier appel, puis les relit depuis donnees/skab/
    validation, essai = decouper_experiences(skab, hp["n_normal"])
    print(f"{len(validation)} expériences de validation, {len(essai)} de test")
    validation = preparer(validation, hp)
    essai = preparer(essai, hp)

    # Apprentissage : les 400 premières secondes des expériences de validation (fonctionnement normal)
    X_train = np.concatenate([exp["X_normal"] for exp in validation])
    print(f"Entraînement : {len(X_train)} fenêtres normales de {hp['taille_fenetre']} s")
    temps = commun.lire_temps_entrainement(NOM)
    autoencodeur = obtenir_autoencodeur(X_train, hp, reentrainer, temps)
    commun.sauver_temps_entrainement(NOM, temps)

    # Validation : un seuil par détecteur, au coût minimal
    scores_val = calculer_scores(X_train, validation, autoencodeur)
    resultats = {"validation": {}, "temps_entrainement_s": temps}
    seuils, details_val = {}, {}
    for detecteur, scores in scores_val.items():
        seuils[detecteur] = regler_seuil(scores, validation)
        cout, details_val[detecteur] = cout_total(scores, validation, seuils[detecteur])
        resultats["validation"][detecteur] = resumer(details_val[detecteur], cout, seuils[detecteur])
    print("\nValidation (seuil au coût minimal) :")
    commun.afficher_tableau([{"détecteur": d, **r} for d, r in resultats["validation"].items()])

    # Détecteur retenu : coût le plus bas, puis délai médian le plus court
    def critere(detecteur):
        ligne = resultats["validation"][detecteur]
        delai = ligne["délai médian (s)"]
        if delai is None:              # aucune anomalie détectée : délai infini
            delai = float("inf")
        return ligne["coût"], delai
    retenu = min(resultats["validation"], key=critere)
    resultats["retenu"] = retenu
    print(f"\nRetenu : {retenu}. Détail par expérience de validation :")
    resultats["validation_par_experience"] = tableau_experiences(validation, details_val[retenu])
    commun.sauver_resultats(NOM, resultats)

    if test:
        # Test : mêmes modèles, mêmes seuils
        scores_test = calculer_scores(X_train, essai, autoencodeur)
        resultats_test = {"test": {}, "seuils": seuils, "retenu": retenu}
        details_test = {}
        for detecteur, scores in scores_test.items():
            cout, details_test[detecteur] = cout_total(scores, essai, seuils[detecteur])
            resultats_test["test"][detecteur] = resumer(details_test[detecteur], cout, seuils[detecteur])
        print("\nTest (seuils fixés sur la validation) :")
        commun.afficher_tableau([{"détecteur": d, **r} for d, r in resultats_test["test"].items()])
        print(f"\nDétail par expérience de test ({retenu}) :")
        resultats_test["test_par_experience"] = tableau_experiences(essai, details_test[retenu])
        commun.sauver_resultats(f"{NOM}_test", resultats_test)
    return resultats
