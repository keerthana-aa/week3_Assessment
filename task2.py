import torch
import torch.nn as nn
import numpy as np

from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Dataset
data = load_breast_cancer()

X = data.data
y = data.target

# Split Dataset
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale Features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# Convert into Tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
y_val = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)

# Create Custom Dataset
class CancerDataset(Dataset):

    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


train_dataset = CancerDataset(X_train, y_train)
val_dataset = CancerDataset(X_val, y_val)

# Create DataLoaders
train_loader = DataLoader(
    train_dataset, batch_size=32, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=32, shuffle=False
)

# Build MLP Model
class MLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(30, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


model = MLP()

params = sum(p.numel() for p in model.parameters())
print("Total Parameters:", params)

# Loss and Optimizer
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training Loop with Early Stopping
best_accuracy = 0
best_loss = float("inf")
patience = 7
counter = 0

for epoch in range(40):

    model.train()
    train_loss = 0

    for inputs, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

    model.eval()

    correct = 0
    total = 0
    val_loss = 0

    with torch.no_grad():

        for inputs, labels in val_loader:

            outputs = model(inputs)

            loss = criterion(outputs, labels)
            val_loss += loss.item()

            predictions = (outputs >= 0).float()

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    val_accuracy = correct / total
    avg_train_loss = train_loss / len(train_loader)
    avg_val_loss = val_loss / len(val_loader)

    print(
        f"Epoch {epoch+1}/40 | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    if val_accuracy > best_accuracy:
        best_accuracy = val_accuracy
        best_loss = avg_val_loss
        counter = 0

        torch.save(model.state_dict(), "best_model.pth")

    else:
        counter += 1
        
    if counter >= patience:
        print("Early Stopping Triggered!")
        break


print("\nBest Validation Accuracy:", round(best_accuracy, 4))

#Reload Saved Model
loaded_model = MLP()

loaded_model.load_state_dict(
    torch.load("best_model.pth", weights_only=True)
)

loaded_model.eval()

correct = 0
total = 0

with torch.no_grad():

    for inputs, labels in val_loader:

        outputs = loaded_model(inputs)

        predictions = (outputs >= 0).float()

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

reloaded_accuracy = correct / total

print("Reloaded Model Accuracy:", round(reloaded_accuracy, 4))

print(
    "Accuracy Identical:",
    abs(best_accuracy - reloaded_accuracy) < 0.000001
)

# Compare with Logistic Regression
lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train.numpy(), y_train.numpy().ravel())

lr_predictions = lr_model.predict(X_val.numpy())

lr_accuracy = accuracy_score(
    y_val.numpy().ravel(), lr_predictions
)

print("\nLogistic Regression Accuracy:", round(lr_accuracy, 4))

print("PyTorch MLP Accuracy:", round(reloaded_accuracy, 4))

print("\nTask 2 Completed Successfully!")
