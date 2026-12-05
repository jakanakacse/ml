import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

data = {
    "Hours_Studied":  [2, 3, 4, 5, 6, 7, 8, 9, 5, 7],
    "Attendance":     [60, 65, 70, 75, 80, 85, 90, 95, 72, 88],
    "Previous_Score": [50, 55, 60, 65, 70, 75, 82, 88, 63, 78],
    "Exam_Score":     [54, 59, 64, 70, 76, 82, 88, 94, 68, 84]
}

df = pd.DataFrame(data)
X = df.drop(columns=["Exam_Score"])
y = df["Exam_Score"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))

new_sample = pd.DataFrame([[6, 82, 72]], columns=X.columns)
pred = model.predict(new_sample)
print("Predicted Exam Score:", pred[0])
