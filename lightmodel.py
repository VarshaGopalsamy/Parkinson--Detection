import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
from lightgbm import LGBMClassifier
import matplotlib.pyplot as plt
import seaborn as sns

file_path = r"C:\Users\varsh\Downloads\parkinsons.data"
df = pd.read_csv(file_path)

X = df.drop(columns=['name', 'status']) if 'name' in df.columns else df.drop(columns=['status'])
y = df['status']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

model = LGBMClassifier(random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("Baseline Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Baseline ROC AUC:", round(roc_auc_score(y_test, y_prob), 4))
print("\nBaseline Classification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', cbar=False,
            xticklabels=['Healthy','Parkinsons'], yticklabels=['Healthy','Parkinsons'])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - LightGBM (Baseline)")
plt.tight_layout()
plt.savefig("confusion_matrix_lightgbm_baseline.png", dpi=300)
plt.show()

param_grid = {
    'num_leaves': [15, 31, 63],
    'learning_rate': [0.01, 0.05, 0.1],
    'n_estimators': [50, 100, 200]
}

grid = GridSearchCV(LGBMClassifier(random_state=42, n_jobs=-1),
                    param_grid, cv=5, scoring='roc_auc', n_jobs=-1, verbose=1)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
y_pred_best = best_model.predict(X_test)
y_prob_best = best_model.predict_proba(X_test)[:, 1]

print("\nBest Parameters:", grid.best_params_)
print("Tuned Accuracy:", round(accuracy_score(y_test, y_pred_best), 4))
print("Tuned ROC AUC:", round(roc_auc_score(y_test, y_prob_best), 4))
print("\nTuned Classification Report:\n", classification_report(y_test, y_pred_best))

cm_best = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(6,5))
sns.heatmap(cm_best, annot=True, fmt='d', cmap='Oranges', cbar=False,
            xticklabels=['Healthy','Parkinsons'], yticklabels=['Healthy','Parkinsons'])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - LightGBM (Tuned)")
plt.tight_layout()
plt.savefig("confusion_matrix_lightgbm_tuned.png", dpi=300)
plt.show()
