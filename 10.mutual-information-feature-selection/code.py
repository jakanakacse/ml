import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif

data = {
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8],
    "Attendance":  [55, 60, 65, 70, 75, 80, 85, 90],
    "Shoe_Size":   [8, 9, 7, 10, 8, 9, 7, 10],
    "Passed":      [0, 0, 0, 0, 1, 1, 1, 1]
}

df = pd.DataFrame(data)
X = df.drop(columns=["Passed"])
y = df["Passed"]

selector = SelectKBest(mutual_info_classif, k=2)
selector.fit(X, y)

for col, score in zip(X.columns, selector.scores_):
    print(f"{col}: {score:.2f}")

selected = []
for col, keep in zip(X.columns, selector.get_support()):
    if keep:
        selected.append(col)

print("Selected Features:", selected)
