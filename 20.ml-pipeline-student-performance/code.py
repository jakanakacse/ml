import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

data = {
    "Hours_Studied":  [1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 2, 6, 3, 7],
    "Attendance":     [45, 50, 55, 58, None, 68, 72, 74, 78, 80, 82, 85, 88, 90, 92, 95, 52, 79, 64, 86],
    "Assignments":    [40, 45, 50, 52, 55, 65, 70, 72, 75, None, 80, 84, 86, 90, 92, 96, 48, 76, 58, 85],
    "Previous_Score": [42, 48, 50, 54, 56, 62, 66, 68, 72, 75, 77, 80, 83, 86, 89, 92, 46, 74, 55, 81],
    "Passed":         [0,  0,  0,  0,  1,  0,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  0,  1,  0,  1]
}

df = pd.DataFrame(data)
X = df.drop(columns=["Passed"])
y = df["Passed"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

models = {
    "Logistic Regression": LogisticRegression(),
    "KNN": KNeighborsClassifier(n_neighbors=3),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC()
}

for name, clf in models.items():
    pipe = Pipeline([
        ("imputer", SimpleImputer()),
        ("scaler", StandardScaler()),
        ("model", clf)
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    print(f"{name}: {accuracy_score(y_test, y_pred):.2f}")
