# ==============================================================
#  Aprendre à l'ordinateur à reconnaître des fleurs
# ==============================================================
#  on montre à l'ordinateur 120 fleurs dont on connaît le nom.
#  Il apprend. Puis on lui montre 30 fleurs qu'il n'a jamais vues
#  et on compte combien il en reconnaît.
# ==============================================================

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# ÉTAPE 1 : les données
# 150 fleurs. Pour chacune : 4 mesures (en cm) + son espèce.
fleurs = load_iris()
mesures = fleurs.data        # les 4 mesures de chaque fleur
especes = fleurs.target      # l'espèce de chaque fleur (0, 1 ou 2)
noms = fleurs.target_names   # setosa, versicolor, virginica

print("Exemple de fleur :", mesures[0], "->", noms[especes[0]])

# ÉTAPE 2 : on met 30 fleurs de côté pour l'examen final
mesures_cours, mesures_examen, especes_cours, especes_examen = train_test_split(
    mesures, especes, test_size=30, random_state=42
)

# ÉTAPE 3 : l'ordinateur apprend avec les 120 autres fleurs
# Méthode : "regarde les 5 fleurs qui ressemblent le plus"
modele = KNeighborsClassifier(n_neighbors=5)
modele.fit(mesures_cours, especes_cours)          # fit = apprendre

# ÉTAPE 4 : l'examen sur les 30 fleurs jamais vues
reponses = modele.predict(mesures_examen)         # predict = deviner
bonnes = (reponses == especes_examen).sum()
print(f"Résultat de l'examen : {bonnes} bonnes réponses sur 30")

# ÉTAPE 5 : on lui montre une toute nouvelle fleur
nouvelle_fleur = [[5.1, 3.5, 1.4, 0.2]]
print("Nouvelle fleur ->", noms[modele.predict(nouvelle_fleur)[0]])
