import pandas as pd
from sklearn.preprocessing import MinMaxScaler

data = {
    "Age": [20, 30, 40, 50, 60],
    "Salary": [25000, 40000, 60000, 80000, 120000]
}

df = pd.DataFrame(data)
print("Original:\n", df)

scaler = MinMaxScaler()
scaled = MinMaxScaler().fit_transform(df)
print("\nMin-Max Normalized:\n", scaled)
