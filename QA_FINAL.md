# Contrôle QA final du livrable industriel

Verdict automatisé : **VALIDÉ**.

| Contrôle | Résultat |
|---|---|
| python_tests | PASS |
| browser_tests | PASS |
| checkpoint_matches_metrics | PASS |
| independent_test | PASS |
| torchscript_export | PASS |
| docker_application | PASS |
| clean_installation | PASS |
| screenshot | PASS |

Tests Python : 17, échecs 0, erreurs 0, ignorés 0.
Tests Chromium : 5 réussis, 0 échoués, 0 ignorés.

Les tests navigateur importent une vraie image dans React et comparent les cadres SVG aux boîtes JSON. Ils couvrent les erreurs d'import, une panne réseau et une nouvelle tentative, le masquage de l'overlay et le format mobile. L'API est testée avec ses poids réels, y compris les fichiers invalides et le modèle absent.

Le détecteur est évalué sur **360 images de test indépendantes** : mAP@50 = **0.7565**, mAP@50–95 = **0.3670**. Les boîtes sont prédites, avec vérification de leur géométrie. Le cadre global artificiel de la première version a été supprimé.

Les réponses CORS et les schémas OpenAPI sont testés. La préparation utilise un découpage enregistré, sans doublons de contenu entre ensembles. Le README donne trois commandes de lancement utilisant l'interface précompilée ; le build React dispose d'un lockfile.

L'installation dans un environnement Python vierge, le lancement Docker (API et interface servies ensemble) et le chargement de l'export TorchScript ont été contrôlés. Les preuves sont conservées dans `results/installation_qa.json`, `results/docker_qa.json`, `results/export_qa.json`, `results/pytest.xml` et `results/browser_tests.json`.

Le modèle reste un prototype académique : six types de défauts d'acier, sans classe saine, et des erreurs de détection mesurées dans le rapport. Ce contrôle valide le fonctionnement et la conformité des livrables, sans garantir une performance industrielle hors du dataset.

Le ZIP est ensuite construit par `scripts/package_delivery.py`, avec un manifeste SHA-256 de chaque fichier et une vérification d'intégrité de l'archive.
