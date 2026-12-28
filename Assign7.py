
# ==========================================================
# DECISION TREE CLASSIFICATION - RAISIN DATASET
# COMPLETE PROGRAM
# ==========================================================

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score


# ==========================================================
# 1. LOAD DATASET
# ==========================================================

df = pd.read_excel("Raisin_Dataset (1).xlsx")

print("\nFIRST TEN RECORDS:")
print(df.head(10))

print("\nNUMBER OF SAMPLES:", df.shape[0])
print("NUMBER OF INPUT ATTRIBUTES:", df.shape[1] - 1)

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nDUPLICATE RECORDS:", df.duplicated().sum())


# ==========================================================
# 2. VISUALISE TARGET CLASS DISTRIBUTION
# ==========================================================

plt.figure(figsize=(6, 4))

sns.countplot(data=df, x="Class")

plt.title("Raisin Class Distribution")
plt.xlabel("Raisin Class")
plt.ylabel("Number of Samples")
plt.show()


# ==========================================================
# 3. SEPARATE INPUT FEATURES AND TARGET
# ==========================================================

X = df.drop("Class", axis=1)
y = df["Class"]

# Encode target variable
y = y.map({
    "Kecimen": 0,
    "Besni": 1
})

print("\nENCODED TARGET VALUES:")
print(y.head())


# ==========================================================
# 4. DIVIDE DATASET USING STRATIFIED SAMPLING
# ==========================================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.4,
    stratify=y,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.5,
    stratify=y_temp,
    random_state=42
)

print("\nDATASET SPLIT:")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


# ==========================================================
# 5. TRAIN DECISION TREE USING GINI
# ==========================================================

model_gini = DecisionTreeClassifier(
    criterion="gini",
    max_depth=None,
    random_state=42
)

model_gini.fit(X_train, y_train)

train_acc = accuracy_score(y_train, model_gini.predict(X_train))
val_acc = accuracy_score(y_val, model_gini.predict(X_val))

print("\nGINI DECISION TREE")
print("Training Accuracy:", train_acc)
print("Validation Accuracy:", val_acc)
print("Accuracy Gap:", train_acc - val_acc)


# ==========================================================
# 6. VISUALISE GINI DECISION TREE
# ==========================================================

plt.figure(figsize=(20, 10))

plot_tree(
    model_gini,
    feature_names=X.columns,
    class_names=["Kecimen", "Besni"],
    filled=True,
    rounded=True,
    fontsize=7
)

plt.title("Decision Tree - Gini")
plt.show()


# ==========================================================
# 7. ROOT ATTRIBUTE AND THRESHOLD
# ==========================================================

root_index = model_gini.tree_.feature[0]
root_threshold = model_gini.tree_.threshold[0]

print("\nROOT NODE ATTRIBUTE:")
print(X.columns[root_index])

print("ROOT NODE THRESHOLD:")
print(root_threshold)


# ==========================================================
# 8. TREE STRUCTURE DETAILS
# ==========================================================

print("\nTREE STRUCTURE DETAILS")
print("Actual Depth:", model_gini.get_depth())
print("Total Nodes:", model_gini.tree_.node_count)
print("Leaf Nodes:", model_gini.get_n_leaves())


# ==========================================================
# 9. GINI AND ENTROPY COMPARISON
# ==========================================================

model_entropy = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=None,
    random_state=42
)

model_entropy.fit(X_train, y_train)

gini_train = accuracy_score(y_train, model_gini.predict(X_train))
gini_val = accuracy_score(y_val, model_gini.predict(X_val))

entropy_train = accuracy_score(y_train, model_entropy.predict(X_train))
entropy_val = accuracy_score(y_val, model_entropy.predict(X_val))

comparison = pd.DataFrame({
    "Criterion": ["Gini", "Entropy"],
    "Actual Depth": [
        model_gini.get_depth(),
        model_entropy.get_depth()
    ],
    "Nodes": [
        model_gini.tree_.node_count,
        model_entropy.tree_.node_count
    ],
    "Leaves": [
        model_gini.get_n_leaves(),
        model_entropy.get_n_leaves()
    ],
    "Train Accuracy": [gini_train, entropy_train],
    "Validation Accuracy": [gini_val, entropy_val]
})

comparison["Accuracy Gap"] = (
    comparison["Train Accuracy"] -
    comparison["Validation Accuracy"]
)

print("\nGINI VS ENTROPY COMPARISON:")
print(comparison.to_string(index=False))

print("\nROOT ATTRIBUTE COMPARISON:")
print("Gini:", X.columns[model_gini.tree_.feature[0]])
print("Entropy:", X.columns[model_entropy.tree_.feature[0]])

print("\nARE ROOT ATTRIBUTES SAME?")
print(
    X.columns[model_gini.tree_.feature[0]] ==
    X.columns[model_entropy.tree_.feature[0]]
)

print("\nARE TREE STRUCTURES IDENTICAL?")
print(
    np.array_equal(
        model_gini.tree_.feature,
        model_entropy.tree_.feature
    ) and np.array_equal(
        model_gini.tree_.threshold,
        model_entropy.tree_.threshold
    ) and np.array_equal(
        model_gini.tree_.children_left,
        model_entropy.tree_.children_left
    ) and np.array_equal(
        model_gini.tree_.children_right,
        model_entropy.tree_.children_right
    )
)

print("\nSIMPLER TREE:")
if model_gini.tree_.node_count < model_entropy.tree_.node_count:
    print("Gini produces a simpler tree.")
elif model_entropy.tree_.node_count < model_gini.tree_.node_count:
    print("Entropy produces a simpler tree.")
else:
    print("Both have the same number of nodes.")

print("\nBETTER VALIDATION ACCURACY:")
if gini_val > entropy_val:
    print("Gini performs better.")
elif entropy_val > gini_val:
    print("Entropy performs better.")
else:
    print("Both perform equally.")


# ==========================================================
# 10. MAXIMUM DEPTH EXPERIMENT
# ==========================================================

depth_values = [1, 2, 3, 4, 5, 6, 8, 10, None]

depth_results = []

for depth in depth_values:

    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_accuracy = accuracy_score(
        y_train, model.predict(X_train)
    )

    val_accuracy = accuracy_score(
        y_val, model.predict(X_val)
    )

    depth_results.append({
        "Maximum Depth": str(depth),
        "Actual Depth": model.get_depth(),
        "Nodes": model.tree_.node_count,
        "Leaves": model.get_n_leaves(),
        "Train Accuracy": train_accuracy,
        "Val. Accuracy": val_accuracy,
        "Accuracy Gap": train_accuracy - val_accuracy
    })


depth_df = pd.DataFrame(depth_results)

print("\nMAXIMUM DEPTH COMPARISON:")
print(depth_df.to_string(index=False))


# ==========================================================
# 11. VISUAL REPRESENTATION OF MAXIMUM DEPTH
# ==========================================================

plt.figure(figsize=(10, 5))

plt.plot(
    depth_df["Maximum Depth"],
    depth_df["Train Accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    depth_df["Maximum Depth"],
    depth_df["Val. Accuracy"],
    marker="s",
    label="Validation Accuracy"
)

plt.title("Maximum Depth vs Accuracy")
plt.xlabel("Maximum Depth")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()


# Accuracy gap graph

plt.figure(figsize=(10, 5))

plt.bar(
    depth_df["Maximum Depth"],
    depth_df["Accuracy Gap"]
)

plt.title("Maximum Depth vs Accuracy Gap")
plt.xlabel("Maximum Depth")
plt.ylabel("Accuracy Gap")
plt.grid(axis="y")
plt.show()


# ==========================================================
# 12. FIND OPTIMAL MAXIMUM DEPTH
# ==========================================================

best_index = depth_df["Val. Accuracy"].idxmax()

print("\nOPTIMAL MAXIMUM DEPTH:")
print(depth_df.loc[best_index])


# ==========================================================
# 13. HYPERPARAMETER TUNING
# ==========================================================

# Parameter values

split_values = [2, 5, 10, 20, 40]

leaf_values = [1, 2, 5, 10, 20]

impurity_values = [0.0, 0.001, 0.005, 0.01, 0.02]


# Function to train and record results

def evaluate_model(model, parameter, value):

    model.fit(X_train, y_train)

    train_accuracy = accuracy_score(
        y_train, model.predict(X_train)
    )

    val_accuracy = accuracy_score(
        y_val, model.predict(X_val)
    )

    return {
        "Parameter": parameter,
        "Value": value,
        "Train Accuracy": train_accuracy,
        "Validation Accuracy": val_accuracy,
        "Actual Depth": model.get_depth(),
        "Nodes": model.tree_.node_count,
        "Leaf Nodes": model.get_n_leaves(),
        "Accuracy Gap": train_accuracy - val_accuracy
    }


# ==========================================================
# 14. MINIMUM SAMPLES REQUIRED FOR SPLITTING
# ==========================================================

split_results = []

for value in split_values:

    model = DecisionTreeClassifier(
        criterion="gini",
        min_samples_split=value,
        random_state=42
    )

    result = evaluate_model(
        model, "min_samples_split", value
    )

    split_results.append(result)


split_df = pd.DataFrame(split_results)

print("\nMINIMUM SAMPLES SPLIT RESULTS:")
print(split_df.to_string(index=False))


# Graph

plt.figure(figsize=(8, 5))

plt.plot(
    split_df["Value"],
    split_df["Train Accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    split_df["Value"],
    split_df["Validation Accuracy"],
    marker="s",
    label="Validation Accuracy"
)

plt.title("Minimum Samples Split vs Accuracy")
plt.xlabel("Minimum Samples Split")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()


# ==========================================================
# 15. MINIMUM SAMPLES PER LEAF
# ==========================================================

leaf_results = []

for value in leaf_values:

    model = DecisionTreeClassifier(
        criterion="gini",
        min_samples_leaf=value,
        random_state=42
    )

    result = evaluate_model(
        model, "min_samples_leaf", value
    )

    leaf_results.append(result)


leaf_df = pd.DataFrame(leaf_results)

print("\nMINIMUM SAMPLES LEAF RESULTS:")
print(leaf_df.to_string(index=False))


# Graph

plt.figure(figsize=(8, 5))

plt.plot(
    leaf_df["Value"],
    leaf_df["Train Accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    leaf_df["Value"],
    leaf_df["Validation Accuracy"],
    marker="s",
    label="Validation Accuracy"
)

plt.title("Minimum Samples Leaf vs Accuracy")
plt.xlabel("Minimum Samples Leaf")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()


# ==========================================================
# 16. MINIMUM IMPURITY DECREASE
# ==========================================================

impurity_results = []

for value in impurity_values:

    model = DecisionTreeClassifier(
        criterion="gini",
        min_impurity_decrease=value,
        random_state=42
    )

    result = evaluate_model(
        model, "min_impurity_decrease", value
    )

    impurity_results.append(result)


impurity_df = pd.DataFrame(impurity_results)

print("\nMINIMUM IMPURITY DECREASE RESULTS:")
print(impurity_df.to_string(index=False))


# Graph

plt.figure(figsize=(8, 5))

plt.plot(
    impurity_df["Value"],
    impurity_df["Train Accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    impurity_df["Value"],
    impurity_df["Validation Accuracy"],
    marker="s",
    label="Validation Accuracy"
)

plt.title("Minimum Impurity Decrease vs Accuracy")
plt.xlabel("Minimum Impurity Decrease")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()


# ==========================================================
# 17. FINAL BEST MODEL FROM HYPERPARAMETER EXPERIMENTS
# ==========================================================

all_results = pd.concat(
    [split_df, leaf_df, impurity_df],
    ignore_index=True
)

print("\nCOMPLETE HYPERPARAMETER RESULTS:")
print(all_results.to_string(index=False))

best_hyperparameter = all_results.loc[
    all_results["Validation Accuracy"].idxmax()
]

print("\nBEST HYPERPARAMETER CONFIGURATION:")
print(best_hyperparameter)


# ==========================================================
# 18. FINAL TREE VISUALISATION
# ==========================================================

# Visualise the best depth model

best_depth = depth_values[best_index]

final_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=best_depth,
    random_state=42
)

final_model.fit(X_train, y_train)

plt.figure(figsize=(20, 10))

plot_tree(
    final_model,
    feature_names=X.columns,
    class_names=["Kecimen", "Besni"],
    filled=True,
    rounded=True,
    fontsize=7
)

plt.title("Final Optimal Decision Tree")
plt.show()


print("\nPROGRAM EXECUTED SUCCESSFULLY!")
