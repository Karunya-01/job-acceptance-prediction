import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("C:/Karunya/job_acceptance_project/data/featured_data.csv")

# -----------------------------------------------
# STEP 1: ENCODE CATEGORICAL COLUMNS
# -----------------------------------------------
# Machine learning numbers mattum understand pannum
# Text columns = numbers aa convert pannuvom

le = LabelEncoder()

cat_cols = ['gender', 'degree_specialization', 'internship_experience',
            'career_switch_willingness', 'relevant_experience', 'company_tier',
            'job_role_match', 'competition_level', 'bond_requirement',
            'layoff_history', 'relocation_willingness',
            'experience_category', 'academic_band', 'skills_level',
            'interview_category']

for col in cat_cols:
    df[col] = le.fit_transform(df[col].astype(str))

print("Encoding done!")

# -----------------------------------------------
# STEP 2: DEFINE X AND Y
# -----------------------------------------------
# X = input features (all columns except status)
# Y = target (status - what we want to predict)

X = df.drop('status', axis=1)
y = df['status']

print("X shape:", X.shape)
print("y shape:", y.shape)

# -----------------------------------------------
# STEP 3: TRAIN TEST SPLIT
# -----------------------------------------------
# 80% data = train pannrom (machine learn pannudu)
# 20% data = test pannrom (machine predict pannudu)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Train size:", X_train.shape)
print("Test size:", X_test.shape)

# -----------------------------------------------
# STEP 4: FEATURE SCALING
# -----------------------------------------------
# All numbers same scale la vaikurom

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Scaling done!")

# -----------------------------------------------
# STEP 5: MODEL 1 - LOGISTIC REGRESSION
# -----------------------------------------------
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
lr_accuracy = accuracy_score(y_test, lr_pred)
print(f"\nLogistic Regression Accuracy: {lr_accuracy:.4f}")

# -----------------------------------------------
# STEP 6: MODEL 2 - DECISION TREE
# -----------------------------------------------
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)
dt_accuracy = accuracy_score(y_test, dt_pred)
print(f"Decision Tree Accuracy: {dt_accuracy:.4f}")

# -----------------------------------------------
# STEP 7: MODEL 3 - RANDOM FOREST
# -----------------------------------------------
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)
print(f"Random Forest Accuracy: {rf_accuracy:.4f}")

# -----------------------------------------------
# STEP 8: BEST MODEL RESULTS
# -----------------------------------------------
print("\n--- Model Comparison ---")
print(f"Logistic Regression: {lr_accuracy:.4f}")
print(f"Decision Tree:       {dt_accuracy:.4f}")
print(f"Random Forest:       {rf_accuracy:.4f}")

best_accuracy = max(lr_accuracy, dt_accuracy, rf_accuracy)
if best_accuracy == rf_accuracy:
    best_pred = rf_pred
    print("\nBest Model: Random Forest!")
elif best_accuracy == dt_accuracy:
    best_pred = dt_pred
    print("\nBest Model: Decision Tree!")
else:
    best_pred = lr_pred
    print("\nBest Model: Logistic Regression!")

# -----------------------------------------------
# STEP 9: CLASSIFICATION REPORT
# -----------------------------------------------
print("\nClassification Report (Best Model):")
print(classification_report(y_test, best_pred))

# -----------------------------------------------
# STEP 10: CONFUSION MATRIX
# -----------------------------------------------
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, best_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Placed', 'Placed'],
            yticklabels=['Not Placed', 'Placed'])
plt.title('Confusion Matrix - Best Model')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('C:/Karunya/job_acceptance_project/output/11_confusion_matrix.png')
plt.close()
print("Confusion matrix saved!")

# -----------------------------------------------
# STEP 11: FEATURE IMPORTANCE
# -----------------------------------------------
feature_importance = pd.DataFrame({
    'Feature': df.drop('status', axis=1).columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(data=feature_importance, x='Importance', y='Feature', color='steelblue')
plt.title('Top 10 Important Features - Random Forest')
plt.tight_layout()
plt.savefig('C:/Karunya/job_acceptance_project/output/12_feature_importance.png')
plt.close()
print("Feature importance saved!")

print("\nMachine Learning Complete!")