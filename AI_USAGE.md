# Utilisation de l'IA générative

Ce document précise la contribution de l'IA générative et celle de l'équipe, comme demandé dans le sujet.
Il est mis à jour au fil du projet. Chaque membre doit pouvoir comprendre, expliquer et justifier
l'intégralité du travail.

## Outils utilisés

* Claude (Anthropic) : aide à la réflexion, génération de squelettes de code, relecture.

## Répartition

| Élément | Contribution de l'IA | Contribution de l'équipe |
|---|---|---|
| Choix du sujet et du jeu de données | Propositions et comparaison des options | Choix final, validation avec l'enseignant |
| Structure du dépôt, CI, script de découpage des données | Génération du squelette initial (commits signés au nom de MBIDA3 au début du projet) | Relecture, adaptation, tests, exécution |
| Mise en place de DVC (branche `feat/dvc`) | Initialisation, pipeline `split`, adaptation de la CI | Versionnement des vraies données (`dvc add`), exécution, revue de la PR |
| Analyse exploratoire (EDA) | Code du notebook `01_eda.ipynb` (graphiques et tableaux) | Exécution sur les vraies données, rédaction des observations et des décisions |
| Nettoyage, prétraitement et modèles de référence (branche `feat/baseline`) | Code des étapes `clean` et `train`, métriques, suivi MLflow | Exécution sur les vraies données, analyse des résultats, choix du critère d'acceptation |
| Alignement sur le cours et la présentation (branche `feat/alignement-cours`) | Ajout de LightGBM, KNN et Isolation Forest, seuils de décision à trois niveaux, étape `diagnostics` (courbes du cours), mise à jour du protocole | Validation des choix, exécution sur les vraies données, lecture des courbes et des résultats |
| Modèles avancés et optimisation | _à compléter_ | _à compléter_ |
| Pipeline MLOps (DVC, MLflow, CI/CD) | _à compléter_ | _à compléter_ |
| API et monitoring | _à compléter_ | _à compléter_ |
| Documentation | _à compléter_ | _à compléter_ |

## Règles de l'équipe

- À partir de la branche `feat/eda`, les commits écrits par l'IA ont pour auteur **« Claude (IA) »**,
  pour que l'historique Git distingue clairement sa contribution.

- Tout code généré par l'IA est relu, compris et testé avant d'être commité.
- Aucune donnée sensible ni identifiant n'est envoyé à un outil d'IA.
