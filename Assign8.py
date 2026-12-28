import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

# 1. Load Dataset
df = pd.read_csv("winequality-red (1).csv", sep=';')

print("First Five Records:")
print(df.head())

# 2. Create Binary Target Variable
df['Quality_Class'] = df['quality'].apply(
    lambda x: 1 if x >= 6 else 0
)

# 3. Separate Input Features and Target
X = df.drop(['quality', 'Quality_Class'], axis=1)
y = df['Quality_Class']

# 4. Split Dataset (60:20:20)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40,
    stratify=y, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50,
    stratify=y_temp, random_state=42
)

print("\nDataset Splitting:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# 5. Decision Tree Using Gini

model_gini = DecisionTreeClassifier(
    criterion='gini',
    max_depth=None,
    random_state=42
)

model_gini.fit(X_train, y_train)

# 6. Decision Tree Using Entropy

model_entropy = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=None,
    random_state=42
)

model_entropy.fit(X_train, y_train)

# 7. Validation Predictions

y_pred_gini = model_gini.predict(X_val)
y_pred_entropy = model_entropy.predict(X_val)

# 8. Calculate Accuracy

gini_accuracy = accuracy_score(y_val, y_pred_gini)
entropy_accuracy = accuracy_score(y_val, y_pred_entropy)

print("\nGini Validation Accuracy:", gini_accuracy)
print("Entropy Validation Accuracy:", entropy_accuracy)

# 9. Classification Reports

print("\nGini Classification Report:")
print(classification_report(y_val, y_pred_gini))

print("\nEntropy Classification Report:")
print(classification_report(y_val, y_pred_entropy))

# 10. Compare Accuracy Using Bar Chart

models = ['Gini', 'Entropy']
accuracies = [gini_accuracy, entropy_accuracy]

plt.figure(figsize=(7, 5))
plt.bar(models, accuracies)

plt.title("Gini vs Entropy Accuracy")
plt.xlabel("Decision Tree Criterion")
plt.ylabel("Validation Accuracy")
plt.ylim(0, 1)

for i, value in enumerate(accuracies):
    plt.text(i, value + 0.02, f'{value:.2f}', ha='center')

plt.show()

# 11. Visualize Gini Decision Tree

plt.figure(figsize=(20, 10))

plot_tree(
    model_gini,
    feature_names=X.columns,
    class_names=['Unacceptable', 'Acceptable'],
    filled=True,
    rounded=True,
    max_depth=3
)

plt.title("Decision Tree - Gini Impurity")
plt.show()

# 12. Visualize Entropy Decision Tree

plt.figure(figsize=(20, 10))

plot_tree(
    model_entropy,
    feature_names=X.columns,
    class_names=['Unacceptable', 'Acceptable'],
    filled=True,
    rounded=True,
    max_depth=3
)

plt.title("Decision Tree - Entropy")
plt.show()

# 13. Display Tree Information

print("\nGini Tree Depth:", model_gini.get_depth())
print("Gini Tree Leaves:", model_gini.get_n_leaves())

print("\nEntropy Tree Depth:", model_entropy.get_depth())
print("Entropy Tree Leaves:", model_entropy.get_n_leaves())

# 14. Final Testing Accuracy

print("\nGini Testing Accuracy:",
      accuracy_score(y_test, model_gini.predict(X_test)))

print("Entropy Testing Accuracy:",
      accuracy_score(y_test, model_entropy.predict(X_test)))