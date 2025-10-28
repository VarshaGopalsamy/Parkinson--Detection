import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns

# we will load the data
file_path = r"C:\Users\varsh\Downloads\parkinsons.data"
df = pd.read_csv(file_path)
print("data shape:", df.shape)
print("first 5 rows of data:\n", df.head())  
print("columns in dataset:\n", df.columns.tolist()) 

X = df.drop(['name','status'], axis=1) if 'name' in df.columns else df.drop('status', axis=1)
y = df['status']

# split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# train basic svm
clf = SVC(kernel='rbf', probability=True)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:,1]

print("accuracy:", accuracy_score(y_test, y_pred))
print("roc auc:", roc_auc_score(y_test, y_proba))
print("confusion matrix:\n", confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# grid search
params = {'C': [0.1, 1, 10], 'gamma': ['scale', 0.01], 'kernel': ['rbf']}
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
grid = GridSearchCV(SVC(probability=True), params, cv=cv, scoring='roc_auc', n_jobs=1)
grid.fit(X_train, y_train)
print("best params:", grid.best_params_)

best = grid.best_estimator_
y_pred_best = best.predict(X_test)
y_proba_best = best.predict_proba(X_test)[:,1]

print("tuned model accuracy:", accuracy_score(y_test, y_pred_best))
print("tuned model roc auc:", roc_auc_score(y_test, y_proba_best))
print(confusion_matrix(y_test, y_pred_best))
print(classification_report(y_test, y_pred_best))

# roc curve 
fpr, tpr, _ = roc_curve(y_test, y_proba_best)
plt.figure()
plt.plot(fpr, tpr)
plt.xlabel("fpr")
plt.ylabel("tpr")
plt.title("roc curve")
plt.show(block=False)  

# confusion matrix heatmap 
plt.figure()
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('predicted')
plt.ylabel('actual')
plt.title('confusion matrix')
plt.show()
