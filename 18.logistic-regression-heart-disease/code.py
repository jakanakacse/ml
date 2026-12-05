import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = {
    "Age":          [35, 42, 50, 55, 60, 45, 38, 62, 58, 48, 65, 40],
    "Cholesterol":  [180, 210, 240, 260, 280, 200, 190, 290, 270, 230, 300, 195],
    "RestingBP":    [115, 125, 138, 145, 155, 128, 120, 160, 150, 135, 165, 122],
    "MaxHR":        [175, 165, 145, 135, 125, 160, 170, 120, 130, 150, 118, 168],
    "HeartDisease": [0,   0,   1,   1,   1,   0,   0,   1,   1,   1,   1,   0]
}

df = pd.DataFrame(data)
X = df.drop(columns=["HeartDisease"])
y = df["HeartDisease"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

new_sample = pd.DataFrame([[56, 255, 148, 132]], columns=X.columns)
pred = model.predict(new_sample)
print("Prediction (1=Disease, 0=No):", pred[0])
