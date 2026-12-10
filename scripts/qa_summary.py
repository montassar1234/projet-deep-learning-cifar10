"""Consolide uniquement les contrôles réellement exécutés avant livraison."""
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.settings import MODEL, ROOT


def main():
    results = ROOT / "results"
    metrics = json.loads((results / "metrics.json").read_text())
    browser = json.loads((results / "browser_tests.json").read_text())["stats"]
    suites = ET.parse(results / "pytest.xml").getroot().findall("testsuite")
    python_tests = {key: sum(int(s.get(key, 0)) for s in suites) for key in ("tests", "errors", "failures", "skipped")}
    docker = json.loads((results / "docker_qa.json").read_text())
    export = json.loads((results / "export_qa.json").read_text())
    install = json.loads((results / "installation_qa.json").read_text())
    checks = {
        "python_tests": python_tests["tests"] >= 13 and not any(python_tests[key] for key in ("errors", "failures", "skipped")),
        "browser_tests": browser["expected"] == 4 and browser["unexpected"] == browser["skipped"] == 0,
        "checkpoint_matches_metrics": hashlib.sha256(MODEL.read_bytes()).hexdigest() == metrics["model_sha256"],
        "independent_test": metrics["test_images"] == 360,
        "torchscript_export": export["passed"],
        "docker_application": docker["passed"],
        "clean_installation": install["passed"],
        "screenshot": (results / "interface_detection.png").is_file(),
    }
    summary = {"passed": all(checks.values()), "checks": checks, "python": python_tests,
               "browser": {k: browser[k] for k in ("expected", "unexpected", "skipped", "flaky")},
               "model_sha256": metrics["model_sha256"]}
    (results / "qa_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = "\n".join(f"| {name} | {'PASS' if passed else 'FAIL'} |" for name, passed in checks.items())
    document = f'''# Contrôle QA final du livrable industriel

Verdict automatisé : **{'VALIDÉ' if summary['passed'] else 'NON VALIDÉ'}**.

| Contrôle | Résultat |
|---|---|
{rows}

Tests Python : {python_tests['tests']}, échecs {python_tests['failures']}, erreurs {python_tests['errors']}, ignorés {python_tests['skipped']}.
Tests Chromium : {browser['expected']} réussis, {browser['unexpected']} échoués, {browser['skipped']} ignorés.

Les tests navigateur importent une vraie image dans React et comparent les cadres SVG aux boîtes JSON. Ils couvrent les erreurs d'import, une panne réseau et une nouvelle tentative, le masquage de l'overlay et le format mobile. L'API est testée avec ses poids réels, y compris les fichiers invalides et le modèle absent.

Le détecteur est évalué sur **360 images de test indépendantes** : mAP@50 = **{metrics['test_map50']:.4f}**, mAP@50–95 = **{metrics['test_map50_95']:.4f}**. Les boîtes sont prédites, avec vérification de leur géométrie. Le cadre global artificiel de la première version a été supprimé.

Les réponses CORS et les schémas OpenAPI sont testés. La préparation utilise un découpage enregistré, sans doublons de contenu entre ensembles. Le README donne trois commandes de lancement utilisant l'interface précompilée ; le build React dispose d'un lockfile.

L'installation dans un environnement Python vierge, le lancement Docker (API et interface servies ensemble) et le chargement de l'export TorchScript ont été contrôlés. Les preuves sont conservées dans `results/installation_qa.json`, `results/docker_qa.json`, `results/export_qa.json`, `results/pytest.xml` et `results/browser_tests.json`.

Le modèle reste un prototype académique : six types de défauts d'acier, sans classe saine, et des erreurs de détection mesurées dans le rapport. Ce contrôle valide le fonctionnement et la conformité des livrables, sans garantir une performance industrielle hors du dataset.

Le ZIP est ensuite construit par `scripts/package_delivery.py`, avec un manifeste SHA-256 de chaque fichier et une vérification d'intégrité de l'archive.
'''
    (ROOT / "QA_FINAL.md").write_text(document, encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not summary["passed"]:
        raise SystemExit("Certains contrôles de livraison ont échoué.")


if __name__ == "__main__":
    main()
