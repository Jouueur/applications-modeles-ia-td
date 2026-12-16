# Projet Usine 4.0

Membres du groupe : Marius Brosset, Efe Tatar.

## Données
Télécharger NEU-DET sur Kaggle (une version avec les images **et** les annotations `.xml`) et le décompresser dans `donnees/NEU/`. SKAB se télécharge automatiquement.

https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database


## Lancer

```bash
uv sync
uv run python projet/main.py --test
```

Temps de run: environ 2mn

Options : `--etape classif|detection|rares|pompes` pour une seule partie, `--reentrainer` pour refaire les entraînements.

Résultats : projet/sorties/