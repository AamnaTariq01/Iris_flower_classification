import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, log_loss
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

import os
print("Current Working Directory:", os.getcwd())


# Load dataset
data = pd.read_csv("Iris.csv")


# Display first few rows
print("First 5 rows of the dataset:")
print(data.head())

# Check for missing values
print("\nMissing values:")
print(data.isnull().sum())

# Encode species labels
label_encoder = LabelEncoder()
data['species'] = label_encoder.fit_transform(data['species'])

# Features and target
X = data.drop('species', axis=1)
y = data['species']

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Initialize SGDClassifier (acts like logistic regression)
model = SGDClassifier(loss='log_loss', max_iter=1, learning_rate='constant', eta0=0.01, warm_start=True)

# Track loss manually
loss_list = []
n_epochs = 100

for epoch in range(n_epochs):
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_train)
    loss = log_loss(y_train, y_prob)
    loss_list.append(loss)

# Predict on test set
y_pred = model.predict(X_test)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print(f"\nAccuracy: {accuracy:.2f}")
print(f"Precision: {precision:.2f}")
print(f"Recall: {recall:.2f}")
print(f"F1-Score: {f1:.2f}")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# Plot confusion matrix
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_, cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.show()

# Plot loss curve
plt.figure(figsize=(6, 4))
plt.plot(loss_list, label="Training Loss", color='red')
plt.title("Log Loss Over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Log Loss")
plt.legend()
plt.tight_layout()
plt.show()
