# Industrial Defect Inspection

Projet Deep Learning 2 : classification de défauts industriels sur images de pièces.

Le projet suit la chaîne demandée : dataset public au format ImageFolder, Transfer Learning avec ResNet-18, API FastAPI, interface React et Docker. Sur l'entraînement réalisé avec NEU-DET, le meilleur F1 macro de validation est de **0,724** après trois époques.

## Structure du dataset

Placez les images dans `data/industrial/` avec une classe par dossier :

```text
data/industrial/
  train/good/*.jpg
  train/scratch/*.jpg
  train/crack/*.jpg
  val/good/*.jpg
  val/scratch/*.jpg
  val/crack/*.jpg
```

Le projet utilise le dataset public NEU Surface Defect Database (NEU-CLS/NEU-DET), composé de six défauts de bandes d'acier. Téléchargez-le depuis la source publique indiquée dans le rapport, puis utilisez `scripts/prepare_dataset.py`. Les noms de classes sont lus automatiquement depuis les dossiers.

## Installation et lancement

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
\.venv\Scripts\python scripts/download_dataset.py
\.venv\Scripts\python scripts/prepare_dataset.py --source data/raw/NEU-DET/train/images --output data/industrial
\.venv\Scripts\python scripts/train.py --data data/industrial --output models/defect_resnet18.pt
```

Puis lancer l'API :

```powershell
\.venv\Scripts\uvicorn api.main:app --reload
```

L'interface React se trouve dans `frontend/`. Elle envoie une image à `POST /predict` et affiche la classe, le score et l'image annotée.

Le rapport technique complet se trouve dans `RAPPORT_TECHNIQUE.md`.

## Évaluation

Le script calcule accuracy, précision, rappel et F1 macro. Le meilleur modèle est sélectionné sur la validation, puis évalué sur le test.

## Limite importante

Le modèle doit être entraîné avec le dataset industriel avant la démonstration. Les métriques ne sont jamais inventées : elles sont produites par `scripts/evaluate.py`.
