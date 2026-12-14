# Symbolic Representation Learning — Résolution neuro-symbolique de puzzles I-RAVEN

> **Documentation unique du projet — du premier CNN `center_single` au système final à cinq convolutions.**  
> Les expériences sont présentées **dans l’ordre de leur réalisation**, afin de montrer la progression, les difficultés rencontrées et les résultats de chaque étape.

## Sommaire

1. Objectif et principe du système neuro-symbolique
2. Première étape : reconnaissance d’un seul objet (`center_single`)
3. Deuxième étape : reconnaissance et raisonnement sur quatre emplacements (`distribute_four`)
4. Troisième étape : passage aux trois configurations et à neuf emplacements
5. Architecture finale du CNN à cinq convolutions
6. Raisonnement symbolique
7. Entraînement et protocole expérimental
8. Résultats finaux des trois configurations
9. Dernière étude : influence de la quantité de données
10. Bilan chronologique des résultats
11. Installation et reproduction
12. Organisation des fichiers
13. Limites et conclusion

---

---

## 1. Objectif et principe

I-RAVEN fournit des puzzles de raisonnement visuel : une matrice **3 × 3** dont la dernière case est manquante. Les **8 cases de contexte** illustrent des régularités ; il faut choisir la neuvième parmi **8 candidats**.

Notre objectif est de transformer les images en **représentations symboliques interprétables**, puis d'appliquer des règles explicites pour résoudre le puzzle. Nous ne demandons donc pas à un seul réseau de neurones de prédire directement le numéro de la bonne réponse.

```text
Puzzle I-RAVEN : 8 cases de contexte + 8 candidats (16 images)
                            |
                            v
              CNN à 5 convolutions (entraîné)
                            |
                            v
           Présence, Type, Size et Color par emplacement
                            |
                   Softmax puis Argmax
                            |
                            v
       Représentation symbolique : Number, Position,
          Type, Size, Color et signatures d'attributs
                            |
                            v
                 Solveur de règles (non entraîné)
                            |
                            v
              Réponse unique OU abstention
```

**Pourquoi « neuro-symbolique » ?** La composante *neuronale* est le CNN qui apprend à reconnaître les objets et leurs attributs. La composante *symbolique* est un ensemble de règles Python qui infèrent des relations entre les cases. **Il n'y a pas de deuxième réseau de neurones pour apprendre les règles.**

---

## 2. Étape 1 — Premières expériences sur `center_single`

### 2.1. Point de départ : reconnaître un objet dans une image

La première phase a porté sur la configuration **`center_single`** : chaque image possède au plus **un objet central**. Nous avons commencé par un problème de perception plus simple avant de traiter des scènes multi-objets et des puzzles complets.

Un premier ensemble de **300 puzzles**, répartis en **180 pour l'entraînement, 60 pour la validation et 60 pour le test**, a servi à explorer la classification visuelle. Chaque puzzle regroupe 16 images : 8 de contexte et 8 candidats.

Nous avons comparé différentes approches pour reconnaître le **`Type` (forme)** :

- un CNN avec une représentation spatiale finale **4 × 4** ;
- un CNN avec une représentation spatiale finale **8 × 8** ;
- une extraction de caractéristiques par **MobileNetV3-small préentraîné et gelé**, associée à une tête de classification.

Ces premiers modèles obtenaient une exactitude de classification du type **proche de 100 %** sur les essais réalisés. Ils ont surtout permis de comprendre l'architecture d'un CNN, l'apprentissage supervisé, les étiquettes XML et le rôle de la validation.

### 2.2. Passage d'une prédiction à plusieurs attributs

Ensuite, nous avons entraîné un **CNN multi-tâches**, capable de prédire simultanément :

- **Type** : forme de l'objet (5 catégories) ;
- **Size** : taille (6 catégories) ;
- **Color** : couleur ou niveau de gris catégoriel (10 catégories).

Dans cette expérience à un objet, le CNN a atteint les résultats suivants sur le test de la graine **123** :

| Mesure visuelle | Résultat test |
|---|---:|
| `Type` | **99,79 %** |
| `Size` | **100,00 %** |
| `Color` | **99,69 %** |
| **Exact Match Type + Size + Color** | **99,48 %** |

L'**Exact Match** exige que les trois attributs d'une image soient corrects simultanément. Il est donc plus exigeant que l'exactitude de chaque attribut pris séparément.

### 2.3. Premiers solveurs symboliques

La reconnaissance des objets n'est **pas** encore la résolution d'un puzzle. Nous avons donc développé un solveur fondé sur les règles `Constant`, `Progression`, `Distribute_Three` et `Arithmetic`, appliquées aux représentations symboliques des cases.

Deux variantes ont été étudiées :

1. Un solveur **strict**, utilisant les attributs prédits par le CNN et cherchant un candidat unique compatible avec les règles.
2. Une variante exploratoire **Top-2 / Softmax**, qui examine aussi certaines secondes classes possibles lorsqu'une incertitude de perception empêche le solveur strict de conclure ; un seuil évite de choisir sans confiance suffisante.

Sur deux petits jeux de test supplémentaires, avec les graines **456** et **789**, le solveur hybride a obtenu **59 puzzles corrects sur 60** pour chacun. Le solveur strict obtenait respectivement **56/60** et **57/60** sur ces essais. Ces résultats exploratoires ne sont pas directement comparables à ceux des étapes suivantes : les configurations et jeux de test diffèrent.

**Ce que cette première étape nous a appris :** un CNN peut extraire efficacement des attributs, mais il faut une composante de raisonnement pour passer des images à une réponse de matrice Raven.

---

## 3. Étape 2 — Passage aux quatre emplacements : `distribute_four`

### 3.1. Pourquoi changer de configuration ?

Avec `center_single`, le réseau apprend à reconnaître **un seul objet central**. Pour `distribute_four`, une image peut contenir **jusqu'à quatre objets**, à quatre positions différentes, et ces objets peuvent présenter des attributs différents.

Un premier CNN multi-objets a donc été développé avec **quatre convolutions** et **quatre emplacements spatiaux**. Il prédit, pour chaque emplacement, la **présence**, le **type**, la **taille** et la **couleur**. Le modèle historique comportait **96 087 paramètres entraînables**.

Le dataset principal de cette étape comprend **300 puzzles** :

| Ensemble | Puzzles | Images individuelles |
|---|---:|---:|
| Entraînement | 180 | 2 880 |
| Validation | 60 | 960 |
| Test | 60 | 960 |
| **Total** | **300** | **4 800** |

### 3.2. Problème rencontré : alignement des emplacements XML

Pendant les premiers essais, les résultats paraissaient anormalement faibles : **2,08 %** d'Exact Match sur la validation d'un pilote de 30 puzzles, puis environ **22,08 %** sur un entraînement de 300 puzzles avant correction de l'alignement.

Le problème venait de la **correspondance entre les coordonnées des objets dans le XML et les positions attendues par le CNN**. Les deux positions intermédiaires avaient été inversées dans les étiquettes. Nous avons vérifié l'activité des pixels par région, corrigé le mapping dans `student_solutions/utils/multiobject_dataset.py`, puis **réentraîné le réseau depuis zéro**.

Les quatre emplacements de ce modèle historique sont indexés **0 = haut gauche, 1 = haut droit, 2 = bas gauche, 3 = bas droit**. Il ne faut pas les confondre avec l'indexation **0 à 8** du modèle final.

### 3.3. Résultats après correction

Le meilleur checkpoint du CNN historique est `outputs/multiobject_cnn_aligned_300_best.pt`, enregistré à l'**époque 29**. Les résultats après correction sont :

| Mesure | Validation | Test |
|---|---:|---:|
| **CNN — Panel Exact Match** | **98,23 %** | **97,40 %** |

Nous avons également évalué **deux variantes du raisonnement**, qu'il faut distinguer :

- **Solveur symbolique avec attributs XML parfaits** : **59/60 (98,33 %)** sur la validation, **60/60 (100 %)** sur le test. Il s'agit d'une **référence de raisonnement**, et non du système complet à partir des pixels.
- **Système neuro-symbolique complet (images → CNN → règles)** : **54/60 (90,00 %)** sur la validation, **53/60 (88,33 %)** sur le test. Sur le test, **0 réponse incorrecte** et **7 abstentions** (5 ambiguïtés et 2 cas sans correspondance).

| Évaluation — Test `distribute_four` | Résultat |
|---|---:|
| Reconnaissance visuelle (CNN) | **935/960 = 97,40 %** |
| Règles à partir des attributs XML parfaits | **60/60 = 100 %** |
| **Système complet, à partir des images** | **53/60 = 88,33 %** |

**Ce que cette étape nous a appris :** un bon modèle ne suffit pas si les positions sont mal annotées ; la cohérence entre images, XML et emplacements spatiaux est essentielle. Elle a aussi mis en évidence la différence entre un solveur avec informations parfaites et un véritable pipeline image → réponse.

---

## 4. Étape 3 — Extension aux trois configurations et à neuf emplacements

Après les expériences sur un objet puis sur quatre positions, nous avons voulu construire **un modèle unique**, capable de prendre en charge les trois configurations `center_single`, `distribute_four` et `distribute_nine`.

Nous avons alors :

- augmenté les données à **1 000 puzzles par configuration**, soit **3 000 puzzles** ;
- unifié la représentation spatiale en **9 emplacements** ;
- adopté **5 couches de convolution** et **4 têtes de classification partagées** ;
- gardé un solveur symbolique explicite pour choisir la réponse ;
- évalué séparément la reconnaissance des objets et la résolution du puzzle.

Les sections suivantes décrivent précisément ce **système final** et ses résultats.

### 4.1. Données et configurations de la version finale
Le générateur `I-RAVEN/main.py` produit un fichier `.npz` par puzzle contenant **16 images de 160 × 160 pixels** et `target` (indice de la bonne réponse entre 0 et 7). Les fichiers `.xml` apportent les attributs des objets pour construire les étiquettes supervisées. Le système neuro-symbolique, lors de sa résolution, **ne lit pas les attributs XML** pour choisir un candidat.

### 4.2. Trois configurations dans le même CNN

| Configuration | Emplacements possibles dans notre grille 3 × 3 | Nombre maximal d'objets par image |
|---|---|---:|
| `center_single` | Centre : `{4}` | 1 |
| `distribute_four` | Quatre coins : `{0, 2, 6, 8}` | 4 |
| `distribute_nine` | Tous les emplacements : `{0, 1, 2, 3, 4, 5, 6, 7, 8}` | 9 |

Nous utilisons la convention de numérotation suivante :

```text
          gauche    centre    droite
          ┌───────┬────────┬────────┐
haut      │   0   │   1    │   2    │
          ├───────┼────────┼────────┤
milieu    │   3   │   4    │   5    │
          ├───────┼────────┼────────┤
bas       │   6   │   7    │   8    │
          └───────┴────────┴────────┘
```

Un emplacement *possible* peut être vide. Le mapping des coordonnées XML vers les emplacements est défini par `SLOT_MAPS` dans `student_solutions/utils/mixed_raven_dataset.py` et tient compte de l'ordre des coordonnées fourni par le générateur.

### 4.3. Répartition train / validation / test

Nous avons généré **1 000 puzzles par configuration**, avec la même proportion **60/20/20** pour chaque configuration :

| Ensemble | `center_single` | `distribute_four` | `distribute_nine` | Total puzzles | Total images |
|---|---:|---:|---:|---:|---:|
| Entraînement | 600 | 600 | 600 | **1 800** | **28 800** |
| Validation | 200 | 200 | 200 | **600** | **9 600** |
| Test | 200 | 200 | 200 | **600** | **9 600** |
| **Total** | **1 000** | **1 000** | **1 000** | **3 000** | **48 000** |

**Important :** nous séparons les puzzles avant l'entraînement. Les 16 images d'un même puzzle restent dans le même ensemble. Le CNN apprend sur des **images individuelles** ; le solveur travaille sur les **16 images d'un puzzle complet**.

### 4.4. Préparation des étiquettes

`MixedRavenDataset` lit chaque image, normalise les pixels entre **0 et 1**, et retourne un tenseur image de forme **`[1, 160, 160]`**. Pour chaque image, il prépare quatre vecteurs de taille 9 :

- `presence` : 0 = vide, 1 = objet ;
- `type` : 5 catégories de forme (indices réseau 0 à 4 ; le XML utilise 1 à 5) ;
- `size` : 6 catégories (0 à 5) ;
- `color` : 10 catégories (0 à 9).

Pour les emplacements vides, les étiquettes `type`, `size` et `color` valent **`-100`** : `CrossEntropyLoss(ignore_index=-100)` les ignore. Les XML ne sont **pas** fournis au solveur pendant la résolution neuro-symbolique finale.

---

## 5. Architecture du CNN final à cinq convolutions

Le modèle `MixedRavenCNN` est défini dans `student_solutions/models/mixed_raven_cnn.py` et contient **258 039 paramètres entraînables**.

### Architecture exacte

```text
Entrée                                        [B,   1, 160, 160]
Conv2d(1,16)   + ReLU + MaxPool(2)           [B,  16,  80,  80]
Conv2d(16,32)  + ReLU + MaxPool(2)           [B,  32,  40,  40]
Conv2d(32,64)  + ReLU + MaxPool(2)           [B,  64,  20,  20]
Conv2d(64,96)  + ReLU + MaxPool(2)           [B,  96,  10,  10]
Conv2d(96,128) + ReLU                        [B, 128,  10,  10]
AdaptiveAvgPool2d(6,6)                       [B, 128,   6,   6]
Découpage spatial en 9 régions de 2 × 2      [B,   9, 512]
Linear(512,128) + ReLU + Dropout(0.1)        [B,   9, 128]
Quatre têtes de classification               Voir ci-dessous
```

- **Convolution** : apprend des filtres pour détecter les motifs visuels pertinents ; il y a **cinq couches `Conv2d`**, et non cinq modules `Sequential`.
- **ReLU** : introduit une non-linéarité (`max(0, x)`).
- **MaxPool** : réduit la résolution spatiale après chacune des quatre premières convolutions.
- **AdaptiveAvgPool2d(6,6)** : produit une grille de caractéristiques de taille 6 × 6, quel que soit le détail des cartes précédentes.
- **Découpage 3 × 3** : chaque emplacement récupère un bloc spatial de **2 × 2 × 128 = 512 caractéristiques**, ensuite transformé en **128 caractéristiques** par la couche partagée.

### Quatre têtes sur chacun des neuf emplacements

| Tête | Dimensions de sortie | Interprétation |
|---|---|---|
| `presence` | `[B, 9, 2]` | Objet absent / présent |
| `type` | `[B, 9, 5]` | Forme |
| `size` | `[B, 9, 6]` | Taille |
| `color` | `[B, 9, 10]` | Couleur / catégorie de gris |

Le modèle produit d'abord des **logits** (scores bruts), et non des probabilités. **Softmax est appliqué à l'inférence**, dans `predict_proba()`, pour convertir les logits en probabilités. Ensuite, **Argmax** sélectionne une classe par tête et par emplacement. Pour l'entraînement, nous passons les logits directement à `CrossEntropyLoss`, qui intègre déjà la normalisation adéquate.

### Exemple d'un batch

Avec `batch_size=32`, le réseau reçoit **`[32, 1, 160, 160]`**, soit **32 images**, pas 32 puzzles. Les quatre sorties portent sur les 9 emplacements de chaque image.

---

## 6. Raisonnement symbolique dans le système final

Une fois les quatre prédictions obtenues, `mixed_raven_rules.py` transforme les classes détectées en représentation symbolique :

- `Number` : nombre d'objets présents ;
- `Position` : ensemble des emplacements occupés ;
- `Type`, `Size`, `Color` : attribut commun si les objets d'une case partagent la même valeur ;
- `Type_signature`, `Size_signature`, `Color_signature` : listes triées d'attributs, utiles lorsque plusieurs objets ont des attributs différents.

Le solveur étudie les **huit cases de contexte** pour inférer des contraintes, puis vérifie quels candidats les satisfont. Les règles comprennent, selon la configuration et l'attribut :

- **Constant** : une valeur est conservée ;
- **Progression** : évolution régulière d'une valeur, ou déplacement cyclique d'emplacements ;
- **Distribute_Three** : répartition de trois valeurs distinctes ;
- **Arithmetic** : addition/soustraction numérique, ou union/différence d'ensembles de positions ;
- **ConstantMultiset** : conservation d'une collection d'attributs.

Le solveur de `distribute_four` **réutilise le programme historique** `student_solutions/evaluate_multiobject_symbolic.py`, après conversion des positions à quatre emplacements. Les règles pour `center_single` et `distribute_nine` sont des extensions expérimentales : elles ne prétendent pas reproduire exhaustivement toutes les règles possibles d'I-RAVEN.

Trois situations principales sont possibles :

1. **Un seul candidat est compatible** : le solveur répond (statuts tels que `unique`, `unique_number_branch`, `unique_position_branch`).
2. **Plusieurs candidats sont compatibles** : `ambiguous`, donc **abstention**.
3. **Aucun candidat ou aucune règle exploitable** : `no_match`, `no_rule` ou `structural_conflict`, donc **abstention**.

La méthode privilégie une réponse justifiable plutôt qu'un choix arbitraire. Dans la version principale à cinq convolutions, les probabilités Softmax sont calculées, mais la recherche symbolique s'appuie sur les classes choisies par **Argmax** ; le mécanisme historique *Top-2* ne fait **pas** partie de ce pipeline final.

---

## 7. Entraînement et protocole expérimental de la version finale

### Hyperparamètres de l'expérience principale

| Élément | Valeur |
|---|---|
| Modèle | `MixedRavenCNN`, 5 convolutions et 9 emplacements |
| Optimiseur | Adam, `lr=0.001` |
| Fonction de perte | Somme de 4 `CrossEntropyLoss`, avec `ignore_index=-100` |
| Batch size | **32 images** |
| Époques maximales | **50** |
| Early stopping | **7** époques consécutives sans amélioration suffisante de la perte de validation |
| `min_delta` | `0.0001` |
| Sélection du checkpoint | **Minimum de `val_loss`**, pas maximum d'accuracy |
| Entraînement principal | 600 puzzles/configuration, soit 28 800 images |
| Meilleur checkpoint principal observé | **Époque 16**, `val_loss ≈ 0.0084` |
| Fichier local | `outputs/mixed_raven_3x1000_best.pt` |

Pendant une époque, le réseau fait une prédiction, calcule les quatre pertes, effectue `loss.backward()` pour les gradients et `optimizer.step()` pour modifier ses poids. En validation, il n'y a **pas de mise à jour des poids**. Le modèle sélectionné est celui qui minimise la perte de validation parmi les époques exécutées.

**Les entraînements ont été interrompus manuellement après la sauvegarde du meilleur checkpoint observé** ; le maximum de 50 époques et le mécanisme d'early stopping ne signifient donc pas que nous avons systématiquement attendu leur déclenchement.

### Métriques, à ne pas confondre

- **Panel Exact Match** : une image est exacte seulement si toutes les présences et tous les attributs des objets présents sont corrects.
- **Résolution globale des puzzles** : nombre de puzzles correctement résolus **divisé par tous les puzzles**, y compris les abstentions.
- **Réponses incorrectes** : le système a choisi un candidat, mais pas le bon.
- **Abstentions** : le système n'a pas choisi de candidat ; elles ne sont pas comptées comme des réponses correctes.

Dans `evaluate_mixed_raven.py`, les XML servent uniquement aux **étiquettes de référence pour la métrique visuelle**. Pour résoudre le puzzle, le pipeline lit les 16 images du `.npz`, applique le CNN, puis le solveur. Le champ `target` est lu **après** la prédiction, uniquement pour mesurer la réussite.

---

## 8. Résultats de l’expérience finale à trois configurations

**CNN à 5 convolutions ; 600 puzzles d'entraînement par configuration ; même jeu de validation et de test : 200 puzzles par configuration.**

### Reconnaissance visuelle (Panel Exact Match)

| Configuration | Validation | Test |
|---|---:|---:|
| `center_single` | 99,81 % | **99,69 %** |
| `distribute_four` | 99,78 % | **99,91 %** |
| `distribute_nine` | 98,91 % | **98,38 %** |
| **Global** | **99,50 %** | **99,32 %** |

Sur le test, les exactitudes par attribut sont : **Presence 100,00 % ; Type 99,98 % ; Size 99,79 % ; Color 99,96 %**.

### Résolution neuro-symbolique complète (images → CNN → règles → réponse)

| Configuration | Validation | Test |
|---|---:|---:|
| `center_single` | 196/200 — 98,00 % | **190/200 — 95,00 %** |
| `distribute_four` | 195/200 — 97,50 % | **194/200 — 97,00 %** |
| `distribute_nine` | 188/200 — 94,00 % | **187/200 — 93,50 %** |
| **Global** | **579/600 — 96,50 %** | **571/600 — 95,17 %** |

**Bilan test : 571 réponses correctes, 0 réponse incorrecte et 29 abstentions.** Le pourcentage de 95,17 % est calculé sur **tous** les puzzles de test, pas seulement sur les cas où le solveur répond.

Répartition des abstentions sur le test : `center_single` 10 ; `distribute_four` 6 ; `distribute_nine` 13. Parmi les 29 cas non résolus : **23 `ambiguous`, 5 `no_match`, 1 `structural_conflict`**.

---

## 9. Dernière étude — Influence de la quantité de données

Pour étudier l'effet de la quantité de données, nous avons **gardé le même CNN à cinq convolutions et les mêmes jeux de validation et de test**, tout en changeant **uniquement le nombre de puzzles utilisés pour entraîner le réseau** :

- **Modèle réduit** : 180 puzzles par configuration, donc **540 puzzles / 8 640 images d'entraînement**. Sélection aléatoire reproductible de puzzles complets parmi les données d'entraînement, avec une graine fixe ; validation complète conservée.
- **Modèle principal** : 600 puzzles par configuration, donc **1 800 puzzles / 28 800 images d'entraînement**.

Les deux modèles ont été entraînés à partir de nouveaux poids. Le modèle réduit a obtenu son meilleur checkpoint observé à **l'époque 20** (`val_loss ≈ 0.0742`) ; le principal à **l'époque 16** (`val_loss ≈ 0.0084`).

### Résultats sur le même jeu de test (600 puzzles)

| Mesure | 180 puzzles/config. | 600 puzzles/config. | Différence |
|---|---:|---:|---:|
| CNN — Panel Exact Match | **96,04 %** | **99,32 %** | **+3,28 points** |
| Résolution `center_single` | 154/200 — 77,00 % | 190/200 — 95,00 % | +18,00 points |
| Résolution `distribute_four` | 188/200 — 94,00 % | 194/200 — 97,00 % | +3,00 points |
| Résolution `distribute_nine` | 135/200 — 67,50 % | 187/200 — 93,50 % | +26,00 points |
| **Résolution globale** | **477/600 — 79,50 %** | **571/600 — 95,17 %** | **+15,67 points** |
| Réponses incorrectes | 2 | 0 | −2 |
| Abstentions | 121 | 29 | −92 |

Le modèle réduit atteint sur le test **Presence 99,97 % ; Type 99,40 % ; Size 99,12 % ; Color 99,88 %**, avec un Panel Exact Match de 96,04 %.

**Interprétation :** davantage de données s'accompagne ici d'une nette amélioration, particulièrement pour `distribute_nine`. Une petite erreur de perception peut perturber le raisonnement sur un puzzle entier ; les gains de perception peuvent donc avoir un effet plus marqué sur le taux de résolution. Cette expérience indique un bénéfice des données dans les conditions testées ; elle ne permet pas à elle seule une généralisation statistique, car nous avons un seul entraînement par condition.

**Aucune étude d'ablation de profondeur n'est revendiquée dans les résultats finaux.** Nous avons choisi de conserver le CNN à 5 convolutions et d'arrêter les expérimentations supplémentaires.

---

## 10. Bilan chronologique des expériences

Ces expériences correspondent à **des étapes différentes**, et certaines utilisent des datasets et des configurations distincts. Il ne faut donc pas interpréter toutes les différences de score comme le seul effet de la profondeur du réseau.

| Étape | Configurations | Puzzles générés | Résultat principal |
|---|---|---:|---|
| 1 — CNN multi-attributs | `center_single` | 300 | **99,48 %** d'Exact Match Type/Size/Color (test) |
| 1 — Raisonnement hybride exploratoire | `center_single` | Jeux de test distincts de 60 puzzles | **59/60** corrects sur chacune des graines 456 et 789 |
| 2 — CNN + solveur | `distribute_four` | 300 | **97,40 %** Panel Exact Match ; **53/60 (88,33 %)** de puzzles résolus (test) |
| 3 — Modèle unifié à 5 convolutions | Les 3 configurations | 3 000 | **99,32 %** Panel Exact Match ; **571/600 (95,17 %)** de puzzles résolus (test) |
| 4 — Effet des données, même CNN | Les 3 configurations | Sous-ensemble de ces mêmes 3 000 puzzles | **477/600 (79,50 %)** de puzzles résolus après entraînement réduit, contre **571/600 (95,17 %)** pour le modèle principal |

L'étude des données est la **dernière expérience réalisée**. Nous **n'avons pas réalisé d'expérience comparative finale à quatre contre cinq convolutions** sur le dataset à trois configurations.

---

## 11. Installation et reproduction

Les commandes suivantes se lancent depuis un terminal Linux/WSL, à la racine du dépôt. Elles permettent de **reproduire** l'expérience ; il n'est pas nécessaire de les relancer pour consulter les résultats déjà obtenus.

### 11.1. Environnement

```bash
git clone https://github.com/Bilal-Daher/Symbolic-Representation-Learning.git
cd Symbolic-Representation-Learning

python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install torch torchvision
```

PyTorch est nécessaire pour les CNN ; selon l'environnement (CPU ou CUDA), utiliser une installation PyTorch compatible. Les jeux de données et les checkpoints entraînés sont conservés **localement** et ne sont normalement pas versionnés.

### 11.2. Reproduire l’étape historique `distribute_four` (facultatif)

Cette expérience n'est **pas** la version finale. Pour régénérer les 300 puzzles `distribute_four` et entraîner l'ancien CNN à quatre convolutions :

```bash
mkdir -p data/distribute_four_300
cd I-RAVEN
python main.py \
  --num-samples 300 \
  --configurations distribute_four \
  --save-dir ../data/distribute_four_300 \
  --seed 123 --val 2 --test 2
cd ..

python student_solutions/train_multiobject_cnn.py \
  --data-dir data/distribute_four_300 \
  --epochs 30 --batch-size 16

python student_solutions/evaluate_multiobject_neurosymbolic.py \
  --data-dir data/distribute_four_300 \
  --split test \
  --checkpoint outputs/multiobject_cnn_aligned_300_best.pt
```

On peut également tester le solveur utilisant des attributs XML de référence, **ce qui n'évalue pas la perception** :

```bash
python student_solutions/evaluate_multiobject_symbolic.py \
  --data-dir data/distribute_four_300 --split test
```

### 11.3. Génération des données finales (uniquement pour une reproduction)

```bash
mkdir -p data/iraven_3x1000
cd I-RAVEN
python main.py \
  --num-samples 1000 \
  --configurations center_single,distribute_four,distribute_nine \
  --save-dir ../data/iraven_3x1000 \
  --seed 2027 --val 2 --test 2
cd ..
```

Le générateur produit les sous-dossiers `center_single/`, `distribute_four/` et `distribute_nine/`, chacun contenant les fichiers `*_train.npz`, `*_val.npz`, `*_test.npz` et leurs XML. **Ne pas réexécuter la génération dans un dossier de données déjà utilisé sans en sauvegarder le contenu.**

### 11.4. Vérification des labels et des dimensions

```bash
python student_solutions/mixed_raven/check_mixed_raven.py \
  --data-dir data/iraven_3x1000
```

Le script vérifie les slots autorisés, les labels, les formes de tenseurs et la somme des probabilités Softmax.

### 11.5. Entraînement du CNN principal

```bash
python -u student_solutions/mixed_raven/train_mixed_raven_cnn.py \
  --data-dir data/iraven_3x1000 \
  --epochs 50 --batch-size 32 --patience 7 \
  --seed 42 \
  --checkpoint outputs/mixed_raven_3x1000_best.pt \
  --history outputs/mixed_raven_3x1000_history.csv
```

Le meilleur modèle est sauvegardé dans un fichier `.pt` au fur et à mesure des améliorations de `val_loss`. L'historique des époques est enregistré dans un fichier `.csv`.

### 11.6. Évaluation du système complet

Après l'entraînement, évaluer **d'abord la validation**, puis le test avec le checkpoint sélectionné :

```bash
python -u student_solutions/mixed_raven/evaluate_mixed_raven.py \
  --data-dir data/iraven_3x1000 \
  --split val \
  --checkpoint outputs/mixed_raven_3x1000_best.pt

python -u student_solutions/mixed_raven/evaluate_mixed_raven.py \
  --data-dir data/iraven_3x1000 \
  --split test \
  --checkpoint outputs/mixed_raven_3x1000_best.pt
```

Ces commandes affichent **deux sections distinctes** : la reconnaissance visuelle (`Panel Exact Match`) et la résolution de puzzles (`CNN → règles`). Elles utilisent donc bien **le système complet**, et pas seulement le CNN.

### 11.7. Reproduire l'étude sur la quantité de données (facultatif)

```bash
python -u student_solutions/mixed_raven/train_data_ablation.py \
  --data-dir data/iraven_3x1000 \
  --train-puzzles-per-config 180 \
  --epochs 50 --batch-size 32 --patience 7 --seed 42 \
  --checkpoint outputs/mixed_raven_5conv_180_best.pt \
  --history outputs/mixed_raven_5conv_180_history.csv

python -u student_solutions/mixed_raven/evaluate_mixed_raven.py \
  --data-dir data/iraven_3x1000 \
  --split test \
  --checkpoint outputs/mixed_raven_5conv_180_best.pt
```

Dans cette expérience, **seul le sous-ensemble d'entraînement est réduit**. La validation et le test restent complets. Attention : une nouvelle exécution peut produire des scores légèrement différents en fonction du matériel et de l'aléa.

---

## 12. Organisation du code et lecture conseillée

```text
Symbolic-Representation-Learning/
├── I-RAVEN/
│   └── main.py                         # Générateur de puzzles
├── student_solutions/
│   ├── (scripts historiques center_single : CNN et solveurs)
│   ├── models/
│   │   ├── mixed_raven_cnn.py         # CNN final à 5 convolutions
│   │   └── multiobject_cnn.py         # Ancien CNN distribute_four
│   ├── utils/
│   │   ├── mixed_raven_dataset.py     # Dataset unifié à 9 emplacements
│   │   └── multiobject_dataset.py     # Dataset historique à 4 positions
│   ├── mixed_raven/
│   │   ├── check_mixed_raven.py       # Vérification des données
│   │   ├── train_mixed_raven_cnn.py   # Entraînement du CNN final
│   │   ├── train_data_ablation.py     # Étude de l'effet des données
│   │   ├── mixed_raven_rules.py       # Représentation et règles symboliques
│   │   └── evaluate_mixed_raven.py    # Évaluation complète
│   ├── evaluate_multiobject_symbolic.py # Solveur historique réutilisé
│   └── ...                            # Autres expériences antérieures
├── requirements.txt
├── README.md                            # Documentation UNIQUE
├── data/                                # Datasets locaux, non versionnés
└── outputs/                             # Checkpoints/CSV locaux, non versionnés
```

**Ordre conseillé pour étudier le code :** `mixed_raven_dataset.py` → `mixed_raven_cnn.py` → `train_mixed_raven_cnn.py` → `train_data_ablation.py` → `mixed_raven_rules.py` → `evaluate_mixed_raven.py`.

---

## 13. Limites et conclusion

**Résultat principal :** le système combine un CNN partagé à cinq convolutions et un solveur explicite pour traiter trois configurations I-RAVEN. Il atteint **99,32 %** de Panel Exact Match et résout **571/600 puzzles (95,17 %)** sur le jeu de test, sans réponse incorrecte parmi les réponses données.

**Résultat de l'étude de données :** à architecture identique, l'entraînement sur 600 puzzles/configuration au lieu de 180 s'accompagne d'une hausse de **15,67 points** du taux de résolution sur le même jeu de test.

**Limites à connaître :**

- Le solveur peut s'abstenir si plusieurs candidats sont compatibles ou si les règles ne suffisent pas.
- Le pipeline connaît la configuration du puzzle et masque les emplacements impossibles ; ce n'est pas un classifieur de configuration autonome.
- Les règles pour `center_single` et `distribute_nine` sont expérimentales et ne couvrent pas nécessairement toutes les règles du générateur.
- Une erreur de perception peut bloquer le raisonnement logique d'un puzzle entier.
- Le seuil exploratoire Top-2 des anciens essais n'est pas utilisé dans la version finale.
- Les modèles n'ont pas tous été laissés jusqu'à l'early stopping automatique ; les meilleurs checkpoints observés ont été conservés après interruption manuelle.
- Un seul entraînement par condition ne suffit pas à estimer la variabilité statistique. Les expériences historiques ne constituent pas une étude isolée de l'effet de la profondeur.
- Les performances ont été mesurées sur ces trois configurations et sur les partitions générées pour cette étude ; elles ne démontrent pas une généralisation à toutes les variantes d'I-RAVEN.

**Conclusion :** la séparation entre perception et raisonnement rend les décisions plus interprétables, et l'amélioration de la perception visuelle grâce à davantage de données s'accompagne d'une forte amélioration du nombre de puzzles résolus. Le README présente les expériences **des premiers modèles jusqu’au système final**, leurs choix techniques, les commandes de reproduction et leurs limites, dans **un seul fichier `README.md`**.
