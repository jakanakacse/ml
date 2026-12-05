import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

data = {
    "Area_sqft": [1000, 1200, 1500, 1800, 2000, 2200, 2500, 2800, 3000, 3200],
    "Bedrooms":  [2,    2,    3,    3,    3,    4,    4,    4,    5,    5],
    "Age_years": [15,   12,   10,   8,    6,    5,    4,    3,    2,    1],
    "Price":     [150,  175,  220,  260,  290,  330,  375,  420,  460,  495]
}

df = pd.DataFrame(data)
X = df.drop(columns=["Price"])
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))

new_sample = pd.DataFrame([[2100, 3, 5]], columns=X.columns)
pred = model.predict(new_sample)
print("Predicted Price:", pred[0])
