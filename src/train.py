
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# Charger les donnees
data = pd.read_csv("data/students.csv")


# Selectionner les variables explicatives et la variable cible
features = [
    "average_grade",
    "attendance_rate",
    "absences",
    "assignments_completed"
]

X = data[features]
y = data["success"]


# Diviser les donnees en ensembles d'entrainement et de test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)


# Creer et entrainer le modele
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)


# Effectuer les predictions
predictions = model.predict(X_test)


# Evaluer le modele
print("Accuracy :", accuracy_score(y_test, predictions))
