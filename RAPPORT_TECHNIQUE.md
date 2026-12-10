# Rapport technique — Classification et détection de défauts industriels

## 1. Objectif et conformité au sujet

L'application reçoit une image de surface d'acier, localise les défauts et leur attribue une catégorie. Elle combine un détecteur YOLOv8n en Transfer Learning, une API FastAPI avec schémas Pydantic et une interface React avec overlay SVG. Les boîtes sont apprises à partir des annotations XML NEU-DET et prédites au moment de l'inférence. Docker et des tests complètent le livrable.

| Attendu du sujet 1 | Réalisation |
|---|---|
| Dataset public de défauts industriels | NEU-DET, version 1 distribuée sur Kaggle |
| Classification et localisation | YOLOv8n : coordonnées et classe de chaque boîte |
| Augmentation et entraînement | Retournements, luminosité, translations, échelle et mosaïque |
| Métriques adaptées | mAP@50, mAP@50–95, précision, rappel et F1 de détection |
| FastAPI, Pydantic, Uvicorn | Upload multipart, JSON typé, PNG annoté, Swagger, gestion des erreurs |
| React + Fetch et overlay | Import, exemples, cadres SVG, confiance, erreurs et téléchargement JSON |
| Rapport et démonstration | Ce rapport, résultats mesurés et application exécutable avec poids inclus |
| Docker valorisé | Image multiétape Node/Python servant React et l'API ensemble |

## 2. Données et prévention des fuites

Source : [NEU Surface Defect Database, Kaggle](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database), version 1. Le téléchargement contient 1 800 images en niveaux de gris de 200 × 200 pixels. Chaque image correspond à une catégorie parmi six et peut comporter plusieurs boîtes.

Les XML sont associés aux images par leur nom : certaines annotations sont rangées dans le sous-dossier opposé dans la distribution Kaggle. Les coordonnées VOC sont converties vers YOLO (centre et taille normalisés), avec vérification des limites. Le contrôle SHA-256 a identifié un doublon exact, `patches_105.jpg`, exclu avant le découpage. Quelques annotations de boîte identiques sont dédupliquées par le chargeur Ultralytics.

| Ensemble | Images | Utilisation |
|---|---:|---|
| Apprentissage | 1151 | Mise à jour des poids |
| Validation | 288 | Sélection du meilleur checkpoint |
| Test indépendant | 360 | Mesure finale, après sélection |

Le test reprend les images du dossier officiel `validation`. Les autres images uniques sont divisées de façon stratifiée 80/20, avec `random_state=42`. Les ensembles sont disjoints par contenu SHA-256. Le détail par image est fourni dans `results/dataset_manifest.json` ; sa reconstruction est contrôlée par les tests.

Le nombre d'images par catégorie est presque équilibré (un seul doublon retiré). Il n'est donc pas nécessaire de sur-échantillonner une classe. Les augmentations augmentent la diversité des positions et de l'éclairage tout en transformant aussi les coordonnées des boîtes. Le nombre de boîtes varie par classe ; les métriques par classe rendent cette différence visible.

## 3. Modèle et entraînement

YOLOv8n a été choisi car sa petite taille permet un entraînement et une inférence sur CPU, adaptés à un projet étudiant. Les poids préentraînés sur COCO fournissent des filtres visuels initiaux ; la tête de sortie est adaptée aux six classes industrielles. Tous les blocs entraînables sont ajustés.

Le backbone convolutif extrait les motifs visuels ; le neck combine plusieurs échelles pour reconnaître des zones de tailles différentes ; la tête prédit les coordonnées et les classes. La perte combine les erreurs de localisation et de classement. Après l'inférence, la suppression des boîtes redondantes (NMS) élimine les doublons en privilégiant la boîte la plus confiante parmi celles de même classe qui se recouvrent fortement.

- Entrée : images mises à l'échelle avec conservation du ratio et letterbox de taille 320.
- Optimiseur : AdamW, taux initial 0,001, batch 16 ; warm-up puis décroissance du taux.
- Budget : 25 époques demandées, 25 terminées ; arrêt anticipé possible après huit époques sans amélioration.
- Augmentations : retournements horizontal/vertical 0,5, luminosité 0,2, translations 0,1, échelle 0,3, mosaïque 0,3 désactivée sur les cinq dernières époques.
- Graines Python, NumPy et PyTorch : 42 ; mode déterministe activé.
- Environnement d'entraînement : PyTorch 2.15.0+cpu, Ultralytics 8.4.232, appareil cpu.

Le checkpoint livré est le meilleur sur validation selon la fitness Ultralytics. Le meilleur mAP@50–95 de l'historique est 0.3988, à l'époque 25. La sélection n'utilise aucune mesure de test. L'historique, les paramètres et versions sont disponibles dans `results/results.csv`, `results/args.yaml` et `results/training.json`. Les graines limitent la variabilité mais ne garantissent pas des nombres identiques sur tous les matériels.

![Courbes d'entraînement et de validation](results/results.png)

## 4. Évaluation de la localisation sur le test indépendant

La mAP@50 mesure l'aire sous la courbe précision-rappel avec un IoU minimum de 0,50. La mAP@50–95 moyenne cette mesure pour des exigences de recouvrement allant de 0,50 à 0,95. Un seuil de score de 0,001 est utilisé pour construire ces courbes ; il ne s'agit pas du seuil de l'interface.

| Mesure | Résultat test |
|---|---:|
| mAP@50 | 0.7565 |
| mAP@50–95 | 0.3670 |
| Précision macro, seuil 0,25 | 0.7426 |
| Rappel macro, seuil 0,25 | 0.6685 |
| F1 macro, seuil 0,25 | 0.6814 |
| Inférence moyenne du modèle par image (batch d'évaluation) | 742.43 ms |

Pour précision/rappel/F1, chaque boîte prédite au seuil 0,25 est associée au plus à une annotation de même classe avec IoU ≥ 0,50. Les prédictions sont traitées par confiance décroissante. Une annotation non associée est un faux négatif ; une prédiction non associée est un faux positif. Le seuil 0,25 a été fixé avant l'évaluation du test. La NMS utilise IoU 0,50.

| Classe | TP | FP | FN | Précision | Rappel | F1 |
|---|---:|---:|---:|---:|---:|---:|
| crazing | 38 | 14 | 124 | 0.731 | 0.235 | 0.355 |
| inclusion | 125 | 53 | 34 | 0.702 | 0.786 | 0.742 |
| patches | 173 | 31 | 20 | 0.848 | 0.896 | 0.872 |
| pitted_surface | 62 | 10 | 25 | 0.861 | 0.713 | 0.780 |
| rolled-in_scale | 70 | 48 | 62 | 0.593 | 0.530 | 0.560 |
| scratches | 103 | 40 | 18 | 0.720 | 0.851 | 0.780 |

La catégorie la plus difficile selon le F1 mesuré est **crazing** ; la mieux reconnue est **patches**. Les textures peuvent se ressembler et les annotations regroupent parfois une zone étendue de défauts fins. L'écart entre mAP@50 et mAP@50–95 quantifie la difficulté à positionner précisément les limites des boîtes. Les prédictions individuelles sont conservées dans `results/test_predictions.json`.

![Matrice de confusion de détection](results/test/confusion_matrix.png)

![Courbe précision-rappel](results/test/BoxPR_curve.png)

## 5. Application et API

Le frontend utilise des composants React, des hooks d'état et Fetch. Il envoie le champ `file` à `/predict`, puis dessine les boîtes JSON dans un SVG dont le `viewBox` correspond à la résolution de l'image. Le cadre suit donc la même mise à l'échelle que la photo. Un bouton masque les boîtes ; le seuil est réglable. Les états de chargement et les erreurs réseau sont traités avec `try/catch/finally`.

FastAPI fournit un JSON typé avec identifiant de classe, libellé, confiance et coordonnées en pixels. `/annotated` utilise le même détecteur pour produire un PNG ; aucun cadre global arbitraire n'est ajouté. Les types et limites d'images sont vérifiés. Les erreurs 400/413/415/422/503 sont explicites. Un verrou évite deux appels simultanés au prédicteur interne.

React précompilé est servi par FastAPI : un seul port suffit. Pour le développement, Vite utilise un proxy et l'origine locale est autorisée par CORS. Les poids PyTorch et l'export TorchScript sont fournis, avec version du modèle et empreinte SHA-256 dans les résultats.

## 6. Vérification du livrable

Les tests Python contrôlent l'inférence réelle, les coordonnées, le modèle absent, les limites d'images, les erreurs, les schémas OpenAPI, CORS et la préparation stable des données. Les tests Chromium importent un exemple réel et vérifient que chaque rectangle SVG correspond exactement à la réponse API ; ils couvrent aussi le masquage, une panne réseau, une nouvelle tentative et l'écran mobile. Les résultats du contrôle final figurent dans `QA_FINAL.md`.

![Interface avec coordonnées prédites](results/interface_detection.png)

## 7. Limites et améliorations

Ce prototype couvre les défauts de NEU-DET sur acier, avec une petite résolution. Il ne dispose pas d'une classe saine : aucune détection ne constitue pas un certificat de conformité. Les scores ne sont pas des probabilités calibrées. Le test public est limité et des images proches d'une même acquisition peuvent exister malgré l'absence de doublons exacts. Une validation par lot industriel et sur d'autres matériaux serait nécessaire avant un usage réel.

Les pistes d'amélioration sont davantage de données annotées, un contrôle des lots d'acquisition, une entrée de plus haute résolution pour les fissures fines et une calibration du seuil sur validation. La latence affichée par l'application inclut des coûts différents de l'inférence en batch ; elle ne doit pas être assimilée à la capacité d'une ligne de production.

## Références

- K. Song, Y. Yan, Applied Surface Science, 2013, DOI 10.1016/j.apsusc.2013.05.009 ; distribution [NEU-DET Kaggle](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database).
- [YOLOv8](https://docs.ultralytics.com/models/yolov8/), [entraînement](https://docs.ultralytics.com/modes/train/) et [validation](https://docs.ultralytics.com/modes/val/) Ultralytics.
- Attribution et licences : `NOTICE.md`.
