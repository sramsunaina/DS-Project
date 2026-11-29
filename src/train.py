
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

#from src.data_preprocessing import load_data, preprocess_data
# Load processed dataset
df = pd.read_csv("/Users/sunainasram/loan-approval-prediction/DS-Project/loan-approval-prediction/data/processed/cleaned_data.csv")

# Separate features and target
X=df.drop(columns=['loan_status'])
y = df["loan_status"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=30)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)


clf=LogisticRegression(max_iter=10000, random_state=30)
clf.fit(X_train_scaled,y_train)


# # Evaluate model
y_pred = clf.predict(X_test_scaled)

accuracy=accuracy_score(y_test,y_pred)
print("*************************Logistic Regression*********************************************")

print("Logistic regression Accuracy is:",accuracy)
print("logistic regression Classification Report:")
print(classification_report(y_test, y_pred))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(clf, "models/loan_model_lr.pkl")

print("Logistic regression Model training completed!")

print("***********************Decision Tree***********************************************")

clf_decision = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42)
clf_decision.fit(X_train, y_train)
y_pred=clf_decision.predict(X_test)
print(f"Decision tree Accuracy: {accuracy_score(y_test, y_pred)}")

y_pred = clf_decision.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
print("decision tree Confusion Matrix:\n", cm)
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
plt.savefig("/Users/sunainasram/Downloads/DS-Project-1/loan-approval-prediction/reports/Decision.png")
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
y_pred = rf.predict(X_test)
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(rf, "models/loan_model_rf.pkl")

print("Random forest Model training completed!")

# #clustering
# inertia = []
# k_range = range(1, 11)

# for k in k_range:
#   km = KMeans(n_clusters=k, init='k-means++', random_state=42)
#   km.fit(X_train_scaled)
#   inertia.append(km.inertia_)

# plt.figure(figsize=(7, 4))
# plt.plot(k_range, inertia, marker='o')
# plt.title('Elbow Method for Optimal k')
# plt.xlabel('Number of Clusters (k)')
# plt.ylabel('Inertia')
# plt.xticks(k_range)
# plt.show()

# cluster_df = pd.DataFrame(
#     X_train_scaled,
#     columns=X.columns
# )

# cluster_df['Cluster'] = km.labels_

# print(cluster_df)
# cluster_summary = cluster_df.groupby('Cluster').mean()

# print(cluster_summary)

# import matplotlib.pyplot as plt
# import seaborn as sns

# plt.figure(figsize=(10, 5))

# sns.countplot(data=cluster_df, x='Cluster', hue='Cluster', palette='viridis', legend=False)

# plt.title('Number of Applicants in Each Cluster')
# plt.xlabel('Cluster')
# plt.ylabel('Number of Applicants')

# plt.show()

# # Convert scaled feature averages back to original values

# cluster_means = cluster_df.groupby('Cluster').mean()

# original_means = pd.DataFrame(
#     scaler.inverse_transform(cluster_means),
#     columns=X.columns,
#     index=cluster_means.index
# )

# original_means.to_csv("/Users/sunainasram/Downloads/DS-Project-1/loan-approval-prediction/reports/clusters.csv")