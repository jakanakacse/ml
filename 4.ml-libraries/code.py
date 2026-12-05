import pandas as pd
import matplotlib.pyplot as plt

data = {
    "Study_Hours": [1, 2, 3, 4, 5],
    "Score": [50, 55, 65, 70, 85]
}

df = pd.DataFrame(data)
print(df)
print("\nSummary:\n", df.describe())

plt.plot(df["Study_Hours"], df["Score"], marker="o")
plt.title("Study Hours vs Score")
plt.xlabel("Study Hours")
plt.ylabel("Score")
plt.savefig("plot.png")
print("\nPlot saved as plot.png")
