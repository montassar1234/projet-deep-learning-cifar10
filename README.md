# Classification et localisation de défauts industriels

Projet individuel de Deep Learning 2 : détecter les zones défectueuses d'une surface d'acier, identifier leur catégorie et afficher leurs coordonnées dans une interface React. Le détecteur **YOLOv8n est entraîné sur les images et les boîtes annotées de NEU-DET**. L'API ne recherche pas une annotation par nom de fichier : elle prédit directement les boîtes de l'image importée.

Les poids industriels, six exemples, les résultats et l'interface précompilée sont inclus. Le lancement ne nécessite pas de réentraînement ni de compte Kaggle. Les métriques mesurées figurent dans [le rapport technique](RAPPORT_TECHNIQUE.md) et [results/metrics.json](results/metrics.json).

## Installer et lancer en trois commandes

Depuis le dossier extrait, sous Windows PowerShell, avec **Python 3.12** installé :

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python run.py
```

Ouvrir **http://127.0.0.1:8000** pour React et **http://127.0.0.1:8000/docs** pour Swagger. Importer une image ou choisir un exemple, puis cliquer sur « Analyser l'image ». Les cadres indiquent les zones prédites, avec leur classe et leur confiance. On peut masquer les cadres, changer le seuil et télécharger les coordonnées en JSON. Arrêter avec `Ctrl+C`.

Si le port est occupé, utiliser `python run.py --port 8002` avec le Python de l'environnement. Sous Linux/macOS, remplacer `.\.venv\Scripts\python` par `.venv/bin/python`.

## Docker

```powershell
docker compose up --build -d
```

La même adresse sert l'API **et** React. Docker reconstruit React depuis les sources dans une étape Node, puis le serveur FastAPI sert le build : il n'y a pas de serveur frontend supplémentaire à configurer. Vérifier `docker compose ps`, arrêter avec `docker compose down`. Pour un autre port, définir `$env:APP_PORT='8002'` avant le lancement.

## API

- `GET /health` : état du modèle et classes ; HTTP 503 si les poids manquent.
- `POST /predict?confidence=0.25` : champ multipart `file`, réponse JSON validée par Pydantic.
- `POST /annotated?confidence=0.25` : même image et même modèle, réponse PNG avec les boîtes prédites.
- `GET /docs` : documentation interactive.

Chaque détection contient `class_id`, `class_name`, `confidence` et `bbox=[x1,y1,x2,y2]` en pixels dans l'image orientée. Les fichiers vides/corrompus, formats non supportés et images trop grandes reçoivent des réponses 400, 415 ou 413. Limites : 8 Mo, 12 millions de pixels.

## Reproduire les données, l'entraînement et l'évaluation

Utiliser le Python de l'environnement et lancer, depuis la racine :

```powershell
.\.venv\Scripts\python scripts/download_dataset.py
.\.venv\Scripts\python scripts/train.py --epochs 25 --name reproduction
.\.venv\Scripts\python scripts/evaluate.py
.\.venv\Scripts\python scripts/export_model.py
.\.venv\Scripts\python scripts/report.py
```

Le téléchargement utilise la **version 1** du [dataset Kaggle NEU](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database). La préparation associe les images et XML par leur nom, convertit les coordonnées VOC, retire un doublon exact et produit un manifeste SHA-256. Les images du dossier officiel `validation` constituent le **test indépendant de 360 images**. Les autres images uniques sont séparées de façon stratifiée avec `random_state=42` : **1 151 apprentissage / 288 validation**. Aucun contenu identique ne traverse ces trois ensembles.

Une deuxième préparation identique est autorisée ; un dossier contenant un autre découpage est refusé pour éviter de mélanger les jeux de données. Le manifeste ne contient pas de chemin personnel. Les données restent dans `data/`, exclu de Git et du ZIP. L'évaluation du test intervient après le choix des poids sur validation. Ne pas utiliser le test pour ajuster les hyperparamètres.

L'entraînement utilise les graines Python, NumPy et PyTorch à 42 et le mode déterministe. Des différences numériques restent possibles selon le matériel et les versions. Les graines, versions et hyperparamètres sont conservés dans `results/training.json`, `results/args.yaml` et `results/results.csv`. Une nouvelle exécution remplace les poids et résultats de même nom : conserver le ZIP livré comme référence.

## Développer et tester

Le lancement du livrable utilise le frontend précompilé. Pour modifier React, installer **Node.js 24**, puis dans `frontend/` :

```powershell
npm ci
npm run build
```

`npm run dev` lance Vite sur le port 5173, avec un proxy vers FastAPI sur le port 8000. L'API autorise aussi explicitement cette origine locale par CORS.

Tests Python depuis la racine : `.\.venv\Scripts\python -m pytest -q`. Ils utilisent les poids fournis et les exemples, sans télécharger le dataset complet.

Tests navigateur, avec l'application démarrée sur le port 8000, depuis `frontend/` :

```powershell
npx playwright install chromium
npm run test:e2e
```

Pour un autre port : définir `$env:E2E_BASE_URL='http://127.0.0.1:8002'`. Les tests importent une vraie image, comparent les cadres SVG aux coordonnées de l'API, vérifient le masquage, les erreurs, une nouvelle tentative et le format mobile.

## Organisation

```text
api/           API FastAPI et schémas de réponses
src/           détecteur, dessin des annotations et constantes
scripts/       téléchargement, préparation, entraînement, évaluation, export, rapport, ZIP
frontend/      sources React, lockfile, build et tests navigateur
models/        poids industriels et export TorchScript
examples/      six images fixes provenant du test NEU-DET
results/       métriques, manifeste, courbes, prédictions et preuves QA
tests/         tests API et découpage des données
```

## Limites et sources

Les six classes sont `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale` et `scratches`. NEU-DET ne fournit aucune classe saine dans cette version : l'absence de détection ne prouve pas qu'une pièce est conforme. Le système est un prototype pédagogique, évalué sur des images d'acier de 200 × 200 pixels ; les autres matériaux et conditions d'éclairage peuvent dégrader les résultats.

Sources : [NEU Surface Defect Database](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database), [Ultralytics YOLO](https://docs.ultralytics.com/models/yolov8/), [entraînement](https://docs.ultralytics.com/modes/train/), [évaluation](https://docs.ultralytics.com/modes/val/). Voir [NOTICE.md](NOTICE.md) pour l'attribution et les licences des composants.
