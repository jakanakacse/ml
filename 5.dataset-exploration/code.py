import pandas as pd

data = {
    "Name": ["Alice", "Bob", "Charlie", "David", "Eva"],
    "Department": ["HR", "IT", "IT", "Finance", "HR"],
    "Salary": [50000, 65000, 70000, 55000, 52000],
    "Experience": [2, 5, 7, 3, 2]
}

df = pd.DataFrame(data)

print("Head:\n", df.head(3))
print("\nShape:", df.shape)
print("\nInfo:")
df.info()
print("\nDescribe:\n", df.describe())
print("\nMissing Values:\n", df.isnull().sum())
print("\nDepartment Counts:\n", df["Department"].value_counts())
