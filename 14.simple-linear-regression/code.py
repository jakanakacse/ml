import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

data = {
    "Experience": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Salary":     [30000, 35000, 42000, 48000, 55000, 62000, 68000, 75000, 82000, 90000]
}

df = pd.DataFrame(data)
X = df.drop(columns=["Salary"])
y = df["Salary"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))

new_sample = pd.DataFrame([[5.5]], columns=X.columns)
pred = model.predict(new_sample)
print("Predicted Salary:", pred[0])
