import csv
import pandas as pd

data_csv = [
    ["Name", "Age", "City"],
    ["Alice", 24, "New York"],
    ["Bob", 27, "Los Angeles"],
    ["Charlie", 22, "Chicago"]
]

with open("data_csv_module.csv", mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerows(data_csv)

data_pandas = {
    "Name": ["Alice", "Bob", "Charlie"],
    "Age": [24, 27, 22],
    "City": ["New York", "Los Angeles", "Chicago"]
}

df = pd.DataFrame(data_pandas)
df.to_csv("data_pandas_module.csv", index=False)
print("CSV files created.")
