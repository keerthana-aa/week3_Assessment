import re
import numpy as np
import pandas as pd

from itertools import product
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import Pipeline

import gensim.downloader as api

#Create Text Dataset

positive_adj = [
    "excellent", "amazing", "wonderful",
    "fantastic", "great", "pleasant"
]

negative_adj = [
    "terrible", "awful", "bad",
    "horrible", "poor", "disappointing"
]

nouns = ["movie", "product", "service", "food", "app"]

positive_endings = [
    "I really enjoyed it",
    "I highly recommend it",
    "I am very happy",
    "It was worth the money",
    "I loved the experience"
]

negative_endings = [
    "I really disliked it",
    "I do not recommend it",
    "I am very unhappy",
    "It was a waste of money",
    "I hated the experience"
]

texts = []
labels = []

for adj, noun, ending in product(
    positive_adj, nouns, positive_endings
):
    texts.append(f"The {noun} was {adj}. {ending}")
    labels.append("positive")

for adj, noun, ending in product(
    negative_adj, nouns, negative_endings
):
    texts.append(f"The {noun} was {adj}. {ending}")
    labels.append("negative")

df = pd.DataFrame({
    "text": texts,
    "label": labels
})

print("Total texts:", len(df))
print(df.head())

# Text Cleaning

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text.strip()

df["text"] = df["text"].apply(clean_text)

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# TF-IDF + Logistic Regression

tfidf = TfidfVectorizer(
    tokenizer=str.split,
    token_pattern=None,
    max_features=3000
)

model = Pipeline([
    ("tfidf", tfidf),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(y_test, predictions, average="macro")

print("\nTF-IDF Results")
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test, predictions,
    labels=["negative", "positive"]
))

# Top 10 Important Words for Each Class

vectorizer = model.named_steps["tfidf"]
classifier = model.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()
coefficients = classifier.coef_[0]

positive_words = np.argsort(coefficients)[-10:][::-1]
negative_words = np.argsort(coefficients)[:10]

print("\nTop 10 Positive Words:")
for i in positive_words:
    print(feature_names[i])

print("\nTop 10 Negative Words:")
for i in negative_words:
    print(feature_names[i])

# Load GloVe Word Embeddings

print("\nLoading GloVe Vectors...")

glove = api.load("glove-wiki-gigaword-50")

print("GloVe Loaded Successfully!")

# Find 5 Nearest Words

chosen_words = ["happy", "computer"]

for word in chosen_words:
    print(f"\n5 Nearest Words to '{word}':")

    print(glove.most_similar(word, topn=5))

# Word Analogy

print("\nWord Analogy: king - man + woman")

result = glove.most_similar(
    positive=["king", "woman"],
    negative=["man"],
    topn=1
)

print("Result:", result)


# Create Sentence Vectors using GloVe

def sentence_vector(sentence):

    words = sentence.split()

    vectors = [
        glove[word]
        for word in words
        if word in glove
    ]

    if len(vectors) == 0:
        return np.zeros(50)

    return np.mean(vectors, axis=0)


X_train_vectors = np.array([
    sentence_vector(text) for text in X_train
])

X_test_vectors = np.array([
    sentence_vector(text) for text in X_test
])

# Logistic Regression using Sentence Vectors

embedding_model = LogisticRegression(max_iter=1000)

embedding_model.fit(X_train_vectors, y_train)

embedding_predictions = embedding_model.predict(
    X_test_vectors
)

embedding_accuracy = accuracy_score(
    y_test, embedding_predictions
)

print("\nGloVe Sentence Embedding Results")
print("Accuracy:", round(embedding_accuracy, 4))

#Compare TF-IDF and GloVe

print("\nFinal Comparison")

comparison = pd.DataFrame({
    "Method": ["TF-IDF", "GloVe"],
    "Accuracy": [accuracy, embedding_accuracy]
})

print(comparison)

print("\nTask 3 Completed Successfully!")
