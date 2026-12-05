import pandas as pd

data = {
    "Name": ["Alice", "Bob", "Charlie", "David", "Alice"],
    "Age": [25, None, 30, 22, 25],
    "City": ["Dhaka", "Chittagong", None, "Dhaka", "Dhaka"]
}

df = pd.DataFrame(data)
print("Original:\n", df)
print("\nMissing Values:\n", df.isnull().sum())

print("\nAfter dropna:\n", df.dropna())

df["Age"] = df["Age"].fillna(df["Age"].mean())
df["City"] = df["City"].fillna(df["City"].mode()[0])
df = df.drop_duplicates()

print("\nCleaned Data:\n", df)
