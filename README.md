# Intelligence Artificielle : Data Science, Machine Learning, Deep Learning & Optimisation

Ce dépôt regroupe quatre projets d'Intelligence Artificielle développés en **Python**, couvrant l'ensemble du cycle de vie d'un projet IA : préparation des données, apprentissage automatique classique, réseaux de neurones profonds et optimisation heuristique.

---

## Architecture du Dépôt

### 1. Data Engineering & Analyse Exploratoire (`1_Data_Engineering_et_EDA/`)
* **Notebook :** `01_nettoyage_et_exploration_ASRC.ipynb`
* **Données :** `data/asrc_missions_raw.csv` (6 371 missions sous-marines, 17 variables)
* **Travaux réalisés :** Audit de qualité des données, standardisation des valeurs manquantes (`NaN`), nettoyage des attributs catégoriels et ordinaux, application de règles de plausibilité physique/métier et analyse statistique univariée/multivariée.

### 2. Machine Learning Supervisé (`2_Machine_Learning_Supervise/`)
* **Notebook :** `02_prediction_missions_ML_classique.ipynb`
* **Sortie :** `outputs/predictions_missions_ASRC.csv`
* **Travaux réalisés :** Conception de pipelines hermétiques anti-fuite de données (`ColumnTransformer`, `StandardScaler`, `OneHotEncoder`), validation croisée stratifiée, optimisation d'hyperparamètres (`GridSearchCV`) et benchmark de **Régression Logistique**, **Arbre de Décision**, **k-NN** et **Forêt Aléatoire** (ROC AUC > 0.87).

### 3. Deep Learning & Réseaux de Neurones (`3_Deep_Learning_Reseaux_Neurones/`)
* **Notebook :** `03_conception_regularisation_reseaux_neurones.ipynb`
* **Travaux réalisés :** Implémentation de perceptrons multicouches sous **TensorFlow / Keras**, étude de la profondeur à capacité paramétrique constante, comparaison des activations (`ReLU` vs `tanh`), diagnostic des tailles de lots (*batch size*) et régularisation par **Early Stopping**, **L2** et **Dropout** (ROC AUC > 0.89).

### 4. Optimisation Heuristique & Algorithmes Évolutionnaires (`4_Optimisation_Heuristique_TSP/`)
* **Notebook :** `04_benchmark_recuit_simule_algorithme_genetique_TSP.ipynb`
* **Travaux réalisés :** Résolution du Problème du Voyageur de Commerce (TSP) sur instances TSPLIB (`st70`, `eil76`, `pr76`, `eil51`, `rat99`). Implémentation et comparaison entre **Plus Proche Voisin**, **Recuit Simulé** et **Algorithme Génétique**, atteignant un écart inférieur à **0,9 % de l'optimum** en moins de 5 secondes.

---

## Technologies Utilisées
* **Langage :** Python 3
* **Data & Calcul Scientifique :** Pandas, NumPy, SciPy
* **Machine Learning & Deep Learning :** Scikit-Learn, TensorFlow / Keras
* **Visualisation :** Matplotlib, Seaborn
