# Complete code for Project 3 - Fraud Detection
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

# Step 1: Data Ingestion (Download 'creditcard.csv' from Kaggle ~284k rows)
df = pd.read_csv('creditcard.csv')
print("Dataset shape:", df.shape)
print("Fraud rate:", df['Class'].mean())

# Step 2: Preprocessing
X = df.drop('Class', axis=1)
y = df['Class']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# EDA
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.countplot(x=y)
plt.title('Fraud Distribution (Imbalanced)')
plt.subplot(1, 2, 2)
df_fraud = df[df['Class']==1]
plt.scatter(df_fraud['Time'], df_fraud['Amount'])
plt.title('Fraud Transactions')
plt.tight_layout()
plt.show()

# Step 3: Training with imbalance handling
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
model.fit(X_train, y_train)

# Step 4: Evaluation
y_pred = model.predict(X_test)
print("F1-Score:", f1_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d')
plt.title('Confusion Matrix')
plt.show()

# Fraud Patterns
feat_imp = pd.Series(model.feature_importances_, index=X.columns).nlargest(10)
sns.barplot(x=feat_imp.values, y=feat_imp.index)
plt.title('Top Fraud Indicators')
plt.show()
