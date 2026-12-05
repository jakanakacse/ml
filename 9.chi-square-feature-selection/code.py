import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2

data = {
    "Income_Level":  [1, 2, 1, 3, 2, 3, 1, 3],
    "Credit_Score":  [3, 2, 1, 3, 2, 3, 1, 2],
    "Loan_Term":     [1, 2, 1, 2, 1, 2, 1, 2],
    "Age_Group":     [2, 1, 3, 2, 1, 3, 2, 1],
    "Loan_Approved": [0, 1, 0, 1, 1, 1, 0, 1]
}

df = pd.DataFrame(data)
X = df.drop(columns=["Loan_Approved"])
y = df["Loan_Approved"]

selector = SelectKBest(chi2, k=2)
selector.fit(X, y)

for col, score in zip(X.columns, selector.scores_):
    print(f"{col}: {score:.2f}")

selected = []
for col, keep in zip(X.columns, selector.get_support()):
    if keep:
        selected.append(col)

print("Selected Features:", selected)
