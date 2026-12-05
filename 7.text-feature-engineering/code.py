from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

texts = [
    "Win a cash prize claim now",
    "Free lottery entry click here",
    "Call me when you are free",
    "Let us meet for lunch today"
]
labels = ["spam", "spam", "ham", "ham"]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

print("Vocabulary:", vectorizer.get_feature_names_out())
print("Feature Matrix:\n", X.toarray())

model = MultinomialNB()
model.fit(X, labels)

new_texts = ["Claim your lottery prize", "Call me for lunch"]
new_vec = vectorizer.transform(new_texts)
preds = model.predict(new_vec)
for text, pred in zip(new_texts, preds):
    print(text, "->", pred)
