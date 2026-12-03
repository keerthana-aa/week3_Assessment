import time
import torch
import numpy as np
import pandas as pd

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    pipeline
)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

#Load DistilBERT Tokenizer

model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

sentences = [
    "I love machine learning",
    "This movie is very interesting"
]

print("\nTOKENIZER OUTPUT")

for sentence in sentences:
    result = tokenizer(sentence)
    print("\nSentence:", sentence)
    print("Tokens:", tokenizer.convert_ids_to_tokens(result["input_ids"]))
    print("Input IDs:", result["input_ids"])
    print("Attention Mask:", result["attention_mask"])

# Sentiment Analysis Pipeline

sentiment = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

sentences = [
    "I really love this product",
    "This is a wonderful experience",
    "I hate this service"
]

print("\nSENTIMENT ANALYSIS")

for sentence in sentences:
    print(sentence, "->", sentiment(sentence))

# Named Entity Recognition Pipeline

ner = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple"
)

ner_sentences = [
    "Elon Musk works at Tesla.",
    "Google is located in California.",
    "Sachin Tendulkar is from India."
]

print("\nNAMED ENTITY RECOGNITION")

for sentence in ner_sentences:
    print(sentence, "->", ner(sentence))

#Load Sentiment Dataset

print("\nLoading Dataset...")

dataset = load_dataset("nyu-mll/glue", "sst2")

train_data = dataset["train"].shuffle(seed=42).select(range(2000))
val_data = dataset["validation"].select(range(500))

print("Training samples:", len(train_data))
print("Validation samples:", len(val_data))

#TF-IDF Baseline

X_train = train_data["sentence"]
y_train = train_data["label"]

X_val = val_data["sentence"]
y_val = val_data["label"]

tfidf = TfidfVectorizer(max_features=5000)

start = time.time()

X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_tfidf, y_train)

tfidf_train_time = time.time() - start

start = time.time()

tfidf_predictions = lr.predict(X_val_tfidf)

tfidf_inference_time = time.time() - start

tfidf_accuracy = accuracy_score(y_val, tfidf_predictions)

tfidf_f1 = f1_score(
    y_val, tfidf_predictions, average="macro"
)

print("\nTF-IDF BASELINE")
print("Accuracy:", round(tfidf_accuracy, 4))
print("Macro F1:", round(tfidf_f1, 4))

#Tokenize Dataset for DistilBERT

def tokenize_function(examples):
    return tokenizer(
        examples["sentence"],
        truncation=True,
        max_length=128
    )

train_tokenized = train_data.map(
    tokenize_function,
    batched=True,
    remove_columns=["sentence", "idx"]
)

val_tokenized = val_data.map(
    tokenize_function,
    batched=True,
    remove_columns=["sentence", "idx"]
)

#Load Pretrained DistilBERT Model

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

# Evaluation Metrics

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    accuracy = accuracy_score(labels, predictions)

    f1 = f1_score(
        labels, predictions, average="macro"
    )

    return {
        "accuracy": accuracy,
        "macro_f1": f1
    }

# Training Arguments

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    eval_strategy="epoch",
    save_strategy="no",
    logging_steps=50,
    report_to="none",
    fp16=torch.cuda.is_available()
)

#Create Trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tokenized,
    eval_dataset=val_tokenized,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

# Fine-Tune DistilBERT

print("\nStarting DistilBERT Training...")

start = time.time()

trainer.train()

bert_train_time = time.time() - start

print("\nTraining Completed!")

# Evaluate Model

results = trainer.evaluate()

bert_accuracy = results["eval_accuracy"]
bert_f1 = results["eval_macro_f1"]

print("\nDISTILBERT RESULTS")
print("Accuracy:", round(bert_accuracy, 4))
print("Macro F1:", round(bert_f1, 4))

# Save Model

trainer.save_model("./distilbert_sentiment")
tokenizer.save_pretrained("./distilbert_sentiment")

print("\nModel Saved Successfully!")

# Measure Inference Time

bert_pipeline = pipeline(
    "text-classification",
    model="./distilbert_sentiment",
    tokenizer="./distilbert_sentiment",
    device=0 if torch.cuda.is_available() else -1
)

test_texts = X_val[:100]

start = time.time()

bert_predictions = bert_pipeline(
    test_texts,
    batch_size=16,
    truncation=True
)

bert_inference_time = time.time() - start

print("\nSample Prediction:")
print(bert_pipeline("I really love this movie"))

# Compare TF-IDF and DistilBERT

comparison = pd.DataFrame({
    "Model": ["TF-IDF", "DistilBERT"],
    "Accuracy": [tfidf_accuracy, bert_accuracy],
    "Macro F1": [tfidf_f1, bert_f1],
    "Training Time (seconds)": [
        tfidf_train_time, bert_train_time
    ],
    "Inference Time (seconds)": [
        tfidf_inference_time, bert_inference_time
    ]
})

print("\nFINAL COMPARISON TABLE")
print(comparison.round(4).to_string(index=False))

#BERT vs GPT

print("\nBERT vs GPT")

print("1. BERT is an encoder-based transformer.")
print("2. GPT is a decoder-based transformer.")
print("3. BERT understands context from both directions.")
print("4. GPT generates text based on previous tokens.")
print("5. BERT is suitable for sentiment classification tasks.")

print("\nTASK 4 COMPLETED SUCCESSFULLY!")
