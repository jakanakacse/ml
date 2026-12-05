import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = {
    "Hours_Studied": [1, 2, 2, 3, 4, 5, 6, 7, 8, 9],
    "Attendance":    [50, 55, 60, 62, 70, 75, 80, 85, 90, 95],
    "Pass":          [0,  0,  0,  0,  1,  1,  1,  1,  1,  1]
}

df = pd.DataFrame(data)
X = df.drop(columns=["Pass"])
y = df["Pass"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

new_sample = pd.DataFrame([[4.5, 74]], columns=X.columns)
pred = model.predict(new_sample)
print("Prediction (1=Pass, 0=Fail):", pred[0])
