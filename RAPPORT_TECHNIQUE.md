# Rapport technique - Industrial Defect Inspection

## Problématique

Le système doit reconnaître automatiquement le type de défaut visible sur une surface métallique : rayure, fissure, inclusion ou défaut de surface.

## Données

Le projet est prévu pour le dataset public NEU Surface Defect Database (NEU-CLS/NEU-DET), qui contient six classes de défauts sur des bandes d'acier. Les images ne sont pas incluses dans Git pour respecter la taille du dépôt.

## Modèle

Un ResNet-18 pré-entraîné sur ImageNet est utilisé en Transfer Learning. La dernière couche est remplacée par une couche contenant le nombre de classes du dataset. Les images sont redimensionnées en 224x224 et normalisées avec les statistiques ImageNet. Une augmentation horizontale est appliquée pendant l'entraînement.

## Évaluation

Le meilleur poids est sélectionné avec le F1 macro de validation. Le script calcule aussi accuracy, précision et rappel. Les métriques finales doivent être générées après téléchargement du dataset et entraînement ; aucune valeur n'est écrite manuellement.

## Mise en production

FastAPI fournit `/health`, `/predict` et `/annotated`. React envoie l'image et affiche la classe ainsi que la confiance. Docker permet de lancer l'API avec le même environnement sur une autre machine.

## Limites

La classification indique le type global du défaut. Pour localiser plusieurs défauts dans une même image, la prochaine amélioration serait d'entraîner YOLO sur les annotations NEU-DET et de dessiner les bounding boxes.
