
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier,plot_tree
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import os
from pathlib import Path


file_path=os.path.join("loan-approval-prediction","data", "processed", "cleaned_data.csv")

# Load processed dataset
df=pd.read_csv(file_path)
print("Cleaned Data Loaded Successfully")

#Separate features and target
X=df.drop(columns=['loan_status'])
y = df["loan_status"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=30)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


#Build and run the model
clf=LogisticRegression(max_iter=10000, random_state=30)
clf.fit(X_train_scaled,y_train)

# Evaluate model
y_pred = clf.predict(X_test_scaled)
accuracy=accuracy_score(y_test,y_pred)

print("*************************Logistic Regression*********************************************")

print("Logistic regression Accuracy is:",accuracy)
print("logistic regression Classification Report:")
print(classification_report(y_test, y_pred))

file_path_to_save_reports=os.path.join("loan-approval-prediction","reports","classification_logistic.txt")

with open(file_path_to_save_reports,'w') as f:
    f.write(classification_report(y_test, y_pred))
    
# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(clf, "models/loan_model_lr.pkl")
print("Logistic regression Model training completed!")


print("***********************Decision Tree***********************************************")
clf_decision = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42)
clf_decision.fit(X_train, y_train)
y_pred_dt=clf_decision.predict(X_test)
print(f"Decision tree Accuracy: {accuracy_score(y_test, y_pred_dt)}")

y_pred = clf_decision.predict(X_test)
cm = confusion_matrix(y_test, y_pred_dt)
print("decision tree Confusion Matrix:\n", cm)


file_path_to_save_reports_dt=os.path.join("loan-approval-prediction","reports","Classification_Decision_tree.txt")

with open(file_path_to_save_reports_dt,'w') as f:
    f.write(classification_report(y_test, y_pred_dt))

plt.figure(figsize=(18, 15))
plot_tree(
    clf_decision,
    feature_names=X.columns.tolist(),
    class_names=[str(c) for c in clf.classes_],
    filled=True,
    rounded=True,
    impurity=False,
    proportion=True,
    fontsize=10,
)
plt.title('Decision Tree Visualization')
file_path_to_save_reports_decision=os.path.join("loan-approval-prediction","reports","Decision tree.png")


plt.savefig(file_path_to_save_reports_decision)
plt.show()

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(clf_decision, "models/loan_model_dt.pkl")
print("Decision tree Model training completed!")

print("******************************Random Forest****************************************")

#Initialize and train the Random Forest
rf = RandomForestClassifier(
    n_estimators=100,  # Number of trees in the forest
    max_depth=10,  # Limits tree depth to prevent overfitting
    random_state=42,
)
rf.fit(X_train, y_train)

# 3. Check Train vs. Test Accuracy
train_acc = rf.score(X_train, y_train)
test_acc = rf.score(X_test, y_test)

print(f"Train Accuracy: {train_acc:.4f}")
print(f"Test Accuracy:  {test_acc:.4f}")

# 4. Optional: Detailed precision, recall, and F1-score
y_pred_rf = rf.predict(X_test)
print("\nClassification Report:\n", classification_report(y_test, y_pred_rf))

file_path_to_save_reports_rf=os.path.join("loan-approval-prediction","reports","Classification_random_forest")

with open(file_path_to_save_reports_rf,'w') as f:
    f.write(classification_report(y_test, y_pred_rf))

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(rf, "models/loan_model_rf.pkl")
print("Random forest Model training completed!")