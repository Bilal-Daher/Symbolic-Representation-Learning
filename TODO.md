# TODO - Projet d'Apprentissage de Représentations Symboliques

## 🎯 Objectif du Projet

Développer des algorithmes d'apprentissage automatique capables d'apprendre les **représentations symboliques** à partir des **images** de matrices RAVEN-I.

Le défi : votre modèle doit découvrir automatiquement les règles abstraites (Constant, Progression, Arithmetic, Distribute_Three) et les attributs (Number, Position, Type, Size, Color) en observant uniquement les images.

---

## 📦 Données Disponibles

### Format des fichiers générés

Pour chaque problème RAVEN, vous disposez de **2 fichiers** :

#### 1. **Fichier `.npz`** (NumPy) - Données principales
```python
data = np.load('RAVEN_0_train.npz')
# Contenu :
# - data['image']           : 16 images (8 contexte + 8 candidats) - shape: (16, 160, 160)
# - data['target']          : Index de la bonne réponse (0-7)
# - data['meta_matrix']     : Règles symboliques - shape: (12, 9)
# - data['meta_target']     : Vecteur des règles - shape: (9,)
# - data['structure']       : Structure hiérarchique (liste)
# - data['meta_structure']  : Représentation binaire de la structure
# - data['meta_answer_mods']: Modifications des candidats - shape: (16, 5) ou (24, 5)
```

#### 2. **Fichier `.xml`** - Représentation symbolique détaillée
- Structure complète de chaque panneau
- Attributs de chaque entité (position, type, taille, couleur, angle)
- Règles appliquées
- Modifications pour chaque candidat

### Représentations symboliques

#### **Règles** (4 types)
- `Constant` : L'attribut reste constant
- `Progression` : L'attribut progresse de manière régulière
- `Arithmetic` : Relation arithmétique entre les éléments
- `Distribute_Three` : Distribution de 3 valeurs différentes

#### **Attributs** (5 types)
- `Number` : Nombre d'objets (0-9)
- `Position` : Position spatiale des objets
- `Type` : Forme géométrique (triangle, square, pentagon, hexagon, circle, line)
- `Size` : Taille de l'objet (6 niveaux)
- `Color` : Niveau de gris (10 niveaux)

#### **Configurations spatiales** (7 types)
- `center_single` : Un objet au centre
- `distribute_four` : 4 objets distribués
- `distribute_nine` : 9 objets en grille
- `left_center_single_right_center_single` : Objets à gauche et à droite
- `up_center_single_down_center_single` : Objets en haut et en bas
- `in_center_single_out_center_single` : Objets intérieurs et extérieurs
- `in_distribute_four_out_center_single` : Combinaison complexe

---

## 🚀 Étapes du Projet

### **Phase 1 : Génération des Données**

#### Tâche 1.1 : Installation de l'environnement
```bash
# Créer l'environnement virtuel
python3.9 -m venv venv
source venv/bin/activate  # Sur Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

#### Tâche 1.2 : Générer un petit dataset de test
```bash
cd I-RAVEN
# Générer 1000 échantillons pour tester
python main.py --save-dir ../data/test-1k --seed 42 --num-samples 1000
```

#### Tâche 1.3 : Générer le dataset complet
```bash
# Générer 10 000 échantillons (ou plus selon vos besoins)
python main.py --save-dir ../data/RAVEN-10k --seed 42 --num-samples 10000

# Pour un dataset plus large (optionnel)
python main.py --save-dir ../data/RAVEN-50k --seed 42 --num-samples 50000
```

**Résultat attendu** : Dossiers avec fichiers `.npz` et `.xml` organisés par configuration.

---

### **Phase 2 : Exploration des Données**

#### Tâche 2.1 : Charger et visualiser les données
Créez un notebook `exploration.ipynb` pour :
- Charger un fichier `.npz`
- Afficher les 8 images de contexte en grille 3×3
- Afficher les 8 candidats
- Identifier visuellement la bonne réponse
- Examiner les représentations symboliques (`meta_matrix`, `meta_target`)

#### Tâche 2.2 : Analyser les représentations symboliques
- Parser les fichiers `.xml` pour comprendre la structure
- Décoder `meta_matrix` : quelle règle s'applique à quel attribut ?
- Comprendre le format de `meta_answer_mods` : quels attributs sont modifiés dans les mauvaises réponses ?

#### Tâche 2.3 : Statistiques du dataset
- Distribution des règles
- Distribution des configurations spatiales
- Distribution des types d'objets
- Répartition train/val/test (60%/20%/20%)

---

### **Phase 3 : Développement des Modèles**

#### Approche 1 : Apprentissage End-to-End
**Objectif** : Prédire directement les règles symboliques à partir des images

**Architecture suggérée** :
- Encodeur CNN pour extraire les features de chaque panneau
- Réseau de raisonnement relationnel (Relation Network, Transformer)
- Décodeur multi-tâches pour prédire :
  - Les règles appliquées (classification 4 classes)
  - Les attributs concernés (classification multi-label 5 classes)
  - La structure spatiale (classification 7 classes)

**Métriques** :
- Précision de prédiction des règles
- Précision de prédiction des attributs
- Précision de résolution du problème (choix de la bonne réponse)

#### Approche 2 : Apprentissage en Deux Étapes
**Étape 1** : Extraction d'attributs symboliques
- Entraîner un modèle à prédire les attributs de chaque panneau (Number, Position, Type, Size, Color)
- Utiliser les annotations XML comme supervision

**Étape 2** : Inférence de règles
- À partir des attributs extraits, inférer les règles par raisonnement symbolique
- Comparer avec les règles ground-truth

#### Approche 3 : Apprentissage Auto-Supervisé
- Pré-entraînement par prédiction de panneau manquant
- Fine-tuning sur la tâche de prédiction de règles
- Évaluation de la qualité des représentations apprises

---

### **Phase 4 : Évaluation et Analyse**

#### Tâche 4.1 : Métriques de performance
- **Accuracy** : Pourcentage de règles correctement prédites
- **F1-Score** : Pour chaque type de règle et d'attribut
- **Matrice de confusion** : Identifier les erreurs systématiques

#### Tâche 4.2 : Analyse des erreurs
- Quelles règles sont les plus difficiles à apprendre ?
- Quels attributs sont les plus difficiles à extraire ?
- Y a-t-il des configurations spatiales plus difficiles ?

#### Tâche 4.3 : Généralisation
- Performance sur le test set
- Généralisation à de nouvelles configurations (optionnel : générer des datasets Attributeless-I-RAVEN)

---

## 📚 Ressources Utiles

### Code fourni
- `I-RAVEN/main.py` : Génération des datasets
- `I-RAVEN/rendering.py` : Fonctions de visualisation (`imshow`, `imsave`, `generate_matrix_answer`)
- `I-RAVEN/serialize.py` : Sérialisation des représentations symboliques
- `I-RAVEN/api.py` : Utilitaires pour manipuler les données

### Papiers de référence
- **I-RAVEN original** : Hu et al. (2021)
- **A-I-RAVEN et I-RAVEN-Mesh** : Małkiński & Mańdziuk (IJCAI 2025)
- Datasets disponibles sur [Hugging Face](https://huggingface.co/datasets/mikmal/attributeless-i-raven)

---

## ✅ Livrables Attendus

1. **Code** :
   - Scripts de génération de données
   - Notebooks d'exploration
   - Implémentation des modèles
   - Scripts d'entraînement et d'évaluation

2. **Rapport** :
   - Description des approches testées
   - Résultats quantitatifs (tableaux, graphiques)
   - Analyse des erreurs
   - Discussion sur les limites et perspectives

3. **Présentation** :
   - Slides résumant le projet
   - Démonstration du modèle sur des exemples

---

## 🎓 Conseils

- **Commencez simple** : Testez d'abord sur une seule configuration spatiale
- **Visualisez** : Affichez régulièrement les prédictions vs ground-truth
- **Itérez** : Commencez par prédire un seul attribut, puis augmentez la complexité
- **Documentez** : Gardez trace de vos expériences (hyperparamètres, résultats)
- **Collaborez** : Partagez vos découvertes avec les autres étudiants

Bon courage ! 🚀

