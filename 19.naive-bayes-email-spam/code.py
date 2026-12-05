from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

texts = [
    "Win a free iPhone now click here",
    "Congratulations you won a cash prize",
    "Claim your free lottery reward today",
    "Urgent update your bank account now",
    "Exclusive deal buy one get one free",
    "Limited time offer claim your discount",
    "Hey are we still meeting for lunch today",
    "Please review the attached project report",
    "Let us schedule the project meeting tomorrow",
    "Can you send me the meeting notes",
    "Please bring the class notes to the meeting",
    "Team meeting moved to 3 pm for report review"
]
labels = ["spam"] * 6 + ["ham"] * 6

X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.25, random_state=42)

vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))

new_texts = ["Claim your free cash prize", "Send the project meeting notes"]
new_vec = vectorizer.transform(new_texts)
preds = model.predict(new_vec)
for text, pred in zip(new_texts, preds):
    print(text, "->", pred)
