import pandas as pd

data = {
    "Hours_Studied": [1, 2, 3, 4, 5, 6, 7, 8],
    "Attendance":    [60, 65, 70, 75, 80, 85, 90, 95],
    "Shoe_Size":     [8, 9, 7, 10, 8, 9, 7, 10],
    "Exam_Score":    [52, 58, 65, 70, 78, 85, 90, 96]
}

df = pd.DataFrame(data)
corr = df.corr()["Exam_Score"].abs()
print("Correlation with Exam_Score:\n", corr)

selected = []
for col in df.columns:
    if col != "Exam_Score" and corr[col] > 0.5:
        selected.append(col)

print("\nSelected Features:", selected)
