# Symbolic Representation Learning — Résolution neuro-symbolique de puzzles I-RAVEN

## Présentation du projet

Ce projet étudie la résolution de **matrices de Raven** à partir d'images, en combinant un réseau de neurones convolutionnel (CNN) pour la perception et un **solveur symbolique explicite** pour le raisonnement.

Dans chaque puzzle I-RAVEN, huit images fournissent le contexte d'une matrice 3 × 3 dont la dernière case est manquante. Le programme doit choisir cette case parmi **huit candidats**.

L'approche comporte deux étapes :

```text
Images I-RAVEN (8 cases de contexte + 8 candidats)
                        |
                        v
           CNN de reconnaissance visuelle
                        |
                        v
    Attributs symboliques : présence, forme,
          taille, couleur, position
                        |
                        v
         Inférence de règles symboliques
                        |
                        v
      Sélection d'un candidat ou abstention
```

L'objectif est de séparer **ce que voit le modèle** (perception) de **la façon dont il raisonne** (règles explicites). Le CNN ne prédit donc pas directement l'indice de la réponse.

## Évolution du travail

Le projet a été développé progressivement :

1. **`center_single`** : classification de la forme d'un objet unique, puis prédiction de plusieurs attributs (`Type`, `Size`, `Color`). Comparaison de différentes architectures CNN et premières expériences de raisonnement symbolique.
2. **`distribute_four`** : extension à des cases contenant de un à quatre objets, avec reconnaissance de leurs attributs dans quatre emplacements spatiaux.
3. **Système neuro-symbolique complet** : remplacement des attributs XML parfaits par les prédictions du CNN avant l'application des règles logiques.

Les expériences `center_single` restent dans `student_solutions/` ; la version principale présentée ici est `distribute_four`.

## Données

Les puzzles proviennent du **générateur I-RAVEN** inclus dans `I-RAVEN/`. Chaque puzzle contient :

- Un fichier `.npz` avec 16 images en niveaux de gris de **160 × 160 pixels** et l'indice `target` de la bonne réponse (0 à 7).
- Un fichier `.xml` avec les objets, leurs attributs et les règles génératrices. Les XML servent à construire les labels d'entraînement et à évaluer séparément le solveur avec des attributs parfaits.

Pour l'expérience multi-objets actuelle, **300 puzzles `distribute_four`** ont été générés, puis répartis ainsi :

| Ensemble | Puzzles | Images individuelles |
|---|---:|---:|
| Entraînement | 180 | 2 880 |
| Validation | 60 | 960 |
| Test | 60 | 960 |
| **Total** | **300** | **4 800** |

Chaque image peut contenir des objets répartis sur quatre emplacements : haut gauche, haut droit, bas gauche et bas droit. Le mapping entre positions XML et emplacements du modèle est défini dans `student_solutions/utils/multiobject_dataset.py`.

## Perception : CNN multi-objets

Le modèle `MultiObjectCNN` est défini dans `student_solutions/models/multiobject_cnn.py`.

Il comporte :

- Un extracteur convolutionnel avec **ReLU** et **MaxPooling**.
- Une représentation spatiale **4 × 4**, divisée en quatre régions correspondant aux emplacements des objets.
- Une couche partagée pour traiter les caractéristiques de chaque emplacement.
- Quatre têtes de classification, qui prédisent pour chaque emplacement :

| Sortie | Nombre de classes | Signification |
|---|---:|---|
| `presence` | 2 | Emplacement vide ou occupé |
| `type` | 5 | Forme de l'objet |
| `size` | 6 | Taille |
| `color` | 10 | Couleur / niveau de gris catégoriel |

L'entraînement utilise **PyTorch**, une somme de pertes **CrossEntropyLoss** (attributs des emplacements vides ignorés), l'optimiseur **Adam** avec un taux d'apprentissage de `0.001`, et le meilleur checkpoint sélectionné selon la perte sur la validation.

Le checkpoint utilisé pour les résultats ci-dessous est :

`outputs/multiobject_cnn_aligned_300_best.pt`

## Raisonnement symbolique

Le solveur `student_solutions/evaluate_multiobject_symbolic.py` traite les attributs suivants :

- `Number` : nombre d'objets.
- `Position` : ensemble des emplacements occupés.
- `Type`, `Size`, `Color` : valeurs lorsqu'elles sont communes à tous les objets d'une case.
- `Type_signature`, `Size_signature`, `Color_signature` : collections triées préservant les répétitions lorsque plusieurs objets ont des attributs différents.

Il recherche plusieurs familles de régularités :

- **Constant** : une valeur (ou une collection d'attributs) se conserve sur une ligne.
- **Progression** : évolution régulière de valeurs ou, pour certaines configurations, décalage circulaire des positions.
- **Distribute_Three** : répartition des trois valeurs ou configurations sur une ligne.
- **Arithmetic** : addition ou soustraction d'attributs numériques ; union ou différence pour certains ensembles de positions.

Les règles sont inférées à partir des **huit cases du contexte**. Les huit candidats sont ensuite comparés aux contraintes obtenues. En présence de plusieurs solutions compatibles, d'une contradiction ou d'aucune solution, le solveur peut **s'abstenir** au lieu de choisir arbitrairement.

Il s'agit d'un raisonneur **programmé explicitement**, et non d'un réseau apprenant directement les règles de manière différentiable.

## Résultats expérimentaux

Les résultats suivants concernent la configuration **`distribute_four`**, sur le **split test** généré de 60 puzzles :

| Évaluation | Résultat test | Interprétation |
|---|---:|---|
| CNN : exactitude par image complète | **935 / 960 = 97,40 %** | Tous les emplacements et attributs d'une image sont correctement reconnus |
| Solveur symbolique avec attributs XML | **60 / 60 = 100 %** | Raisonnement évalué avec la perception parfaite (borne de référence) |
| **CNN + solveur symbolique** | **53 / 60 = 88,33 %** | Résolution complète à partir des images |

Pour le système complet sur le test :

- **53** réponses correctes.
- **0** réponse incorrecte parmi les réponses données.
- **7** abstentions : **5 ambiguïtés** et **2 cas sans correspondance**.
- **Couverture : 88,33 %** ; précision parmi les 53 réponses données : **100 %** sur cet échantillon.

Sur le split **validation**, le système CNN + solveur obtient **54/60 = 90,00 %**. Le solveur avec XML obtient **59/60 = 98,33 %**.

**Important :** les 97,40 %, 100 % et 88,33 % ne mesurent pas la même tâche. Le résultat de bout en bout est **88,33 %**. Ces scores sont obtenus sur un petit ensemble de test (60 puzzles) et ne prouvent pas une généralisation à toutes les configurations d'I-RAVEN.

## Installation

Prérequis : Python 3, environnement virtuel et PyTorch compatible avec la machine.

```bash
git clone https://github.com/Bilal-Daher/Symbolic-Representation-Learning.git
cd Symbolic-Representation-Learning

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
pip install torch
```

**Remarque :** `torch` est utilisé par les scripts du CNN, mais n'est pas encore déclaré dans le `requirements.txt` actuel. Cette installation supplémentaire est donc nécessaire.

### Générer les 300 puzzles multi-objets

Depuis la racine du dépôt :

```bash
mkdir -p data
cd I-RAVEN
python main.py \
  --save-dir ../data/distribute_four_300 \
  --seed 123 \
  --num-samples 300 \
  --configurations distribute_four
cd ..
```

Les fichiers `.npz` et `.xml` seront dans `data/distribute_four_300/distribute_four/`.

### Entraîner le modèle

```bash
python student_solutions/train_multiobject_cnn.py \
  --data-dir data/distribute_four_300 \
  --epochs 30 \
  --batch-size 16
```

Le programme conserve le checkpoint présentant la meilleure perte de validation dans `outputs/multiobject_cnn_aligned_300_best.pt`.

### Évaluer le solveur avec les annotations XML

```bash
python student_solutions/evaluate_multiobject_symbolic.py \
  --data-dir data/distribute_four_300 \
  --split test
```

**Cette évaluation n'est pas une inférence à partir des images :** les attributs sont directement extraits des fichiers XML.

### Évaluer le système complet à partir des images

```bash
python student_solutions/evaluate_multiobject_neurosymbolic.py \
  --data-dir data/distribute_four_300 \
  --split test \
  --checkpoint outputs/multiobject_cnn_aligned_300_best.pt
```

Dans cette dernière commande, le CNN prédit les attributs des 16 images ; le solveur reçoit ces prédictions et ne lit pas les annotations XML pour choisir la réponse. Le champ `target` est lu seulement pour calculer les métriques.

## Principaux fichiers

```text
I-RAVEN/
  main.py                                Générateur de puzzles

student_solutions/
  models/
    multiobject_cnn.py                  Architecture CNN multi-objets
  utils/
    multiobject_dataset.py              Données et labels par emplacement
  train_multiobject_cnn.py              Entraînement du CNN
  evaluate_multiobject_symbolic.py      Solveur avec attributs XML
  evaluate_multiobject_neurosymbolic.py Pipeline complet image -> réponse

README.md                                 Documentation principale
requirements.txt                         Dépendances initiales du dépôt
```

Les fichiers historiques dédiés à `center_single` sont conservés dans le même dépôt.

Les dossiers `data/` et `outputs/` sont ignorés par Git : les données générées et checkpoints entraînés **ne sont pas inclus dans le dépôt**. Pour reproduire les résultats, il faut générer les données et entraîner un modèle (ou disposer du checkpoint sauvegardé localement).

## Limites et perspectives

- L'expérience actuelle est limitée à **300 puzzles**, à une seule configuration spatiale et à un test de **60 puzzles**.
- Les erreurs de perception peuvent empêcher la détection des règles, même si le solveur fonctionne correctement avec les attributs XML.
- Certaines règles peuvent rester ambiguës ; le solveur préfère alors s'abstenir.
- Les règles symboliques restent partiellement spécialisées pour `distribute_four` ; les autres configurations n'ont pas encore été évaluées dans ce pipeline.

Les perspectives les plus utiles sont : **augmenter le nombre de puzzles sur une expérience indépendante**, comparer plusieurs graines de génération, utiliser les probabilités des attributs du CNN pour un raisonnement plus tolérant aux erreurs et étendre la méthode aux autres configurations I-RAVEN.

## Références et documentation

- Générateur et documentation I-RAVEN inclus dans `I-RAVEN/` et `STUDENT_README.md`.
- Consignes du projet : `TODO.md` et `TODO_ENGL.md`.
