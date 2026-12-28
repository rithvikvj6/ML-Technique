
# ==========================================================
# DECISION TREE CLASSIFICATION - SYMPTOMS RISK DATASET
# GINI VS ENTROPY
# ==========================================================

# 1. IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


# ==========================================================
# 2. LOAD THE DATASET
# ==========================================================

df = pd.read_csv("symptoms_risk_dataset (1).csv")

print("\n========== FIRST 10 RECORDS ==========")
print(df.head(10))

print("\n========== DATASET INFORMATION ==========")
print(df.info())

print("\n========== DESCRIPTIVE STATISTICS ==========")
print(df.describe(include="all"))

print("\n========== DATASET SHAPE ==========")
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])


# ==========================================================
# 3. CHECK MISSING VALUES AND DUPLICATES
# ==========================================================

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE RECORDS ==========")
print(df.duplicated().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Remove records with missing target
df = df.dropna(subset=["Risk_Level"])

# Fill missing input values with median
feature_columns = [
    "Weight_Loss",
    "Fatigue",
    "Lump",
    "Bleeding"
]

for col in feature_columns:
    df[col] = df[col].fillna(df[col].median())

print("\nDataset after preprocessing:")
print(df.shape)

print("\nMissing values after preprocessing:")
print(df.isnull().sum())


# ==========================================================
# 4. CLASS DISTRIBUTION
# ==========================================================

print("\n========== RISK LEVEL DISTRIBUTION ==========")
print(df["Risk_Level"].value_counts())

df["Risk_Level"].value_counts().reindex(
    ["Low", "Moderate", "High"], fill_value=0
).plot(kind="bar")

plt.title("Distribution of Risk Levels")
plt.xlabel("Risk Level")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.grid(axis="y")
plt.tight_layout()
plt.show()


# ==========================================================
# 5. ENCODE TARGET VARIABLE
# ==========================================================

# Low = 0, Moderate = 1, High = 2

df["Risk_Level"] = df["Risk_Level"].map({
    "Low": 0,
    "Moderate": 1,
    "High": 2
})

print("\n========== ENCODED TARGET ==========")
print(df[["Risk_Level"]].head(10))


# ==========================================================
# 6. SEPARATE INPUT FEATURES AND TARGET
# ==========================================================

X = df[feature_columns]
y = df["Risk_Level"]

print("\nINPUT FEATURES:")
print(X.head())

print("\nTARGET VARIABLE:")
print(y.head())


# ==========================================================
# 7. SPLIT DATASET INTO 60:20:20
# ==========================================================

# First split: 60% training and 40% remaining

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

# Second split: 20% validation and 20% testing

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\n========== DATASET SPLITTING ==========")

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

print("Training percentage:",
      len(X_train) / len(df) * 100)

print("Validation percentage:",
      len(X_val) / len(df) * 100)

print("Testing percentage:",
      len(X_test) / len(df) * 100)


# ==========================================================
# 8. CONSTRUCT GINI AND ENTROPY DECISION TREES
# ==========================================================

gini_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=None,
    random_state=42
)

entropy_model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=None,
    random_state=42
)

gini_model.fit(X_train, y_train)
entropy_model.fit(X_train, y_train)

print("\nBoth Decision Tree models trained successfully.")


# ==========================================================
# 9. VISUALISE GINI DECISION TREE
# ==========================================================

plt.figure(figsize=(18, 10))

plot_tree(
    gini_model,
    feature_names=feature_columns,
    class_names=["Low", "Moderate", "High"],
    filled=True,
    rounded=True,
    fontsize=9
)

plt.title("Decision Tree using Gini Impurity")
plt.tight_layout()
plt.show()


# ==========================================================
# 10. VISUALISE ENTROPY DECISION TREE
# ==========================================================

plt.figure(figsize=(18, 10))

plot_tree(
    entropy_model,
    feature_names=feature_columns,
    class_names=["Low", "Moderate", "High"],
    filled=True,
    rounded=True,
    fontsize=9
)

plt.title("Decision Tree using Entropy")
plt.tight_layout()
plt.show()


# ==========================================================
# 11. MANUAL IMPURITY CALCULATION
# ==========================================================

def calculate_impurity(labels, criterion):

    if len(labels) == 0:
        return 0

    proportions = labels.value_counts(normalize=True).values

    if criterion == "gini":

        return 1 - np.sum(proportions ** 2)

    elif criterion == "entropy":

        return -np.sum(
            proportions * np.log2(proportions)
        )


# ==========================================================
# 12. ROOT NODE AND TREE DETAILS
# ==========================================================

def tree_details(model, name):

    tree = model.tree_

    print("\n==========================================")
    print(name)
    print("==========================================")

    # Root feature and threshold

    root_index = tree.feature[0]

    if root_index >= 0:

        root_feature = feature_columns[root_index]
        root_threshold = tree.threshold[0]

    else:

        root_feature = "No split"
        root_threshold = "No split"

    print("\nRoot Feature:", root_feature)
    print("Root Threshold:", root_threshold)

    # Root impurity

    root_impurity = tree.impurity[0]

    print("Root Impurity:", root_impurity)

    # Manual root impurity

    criterion = model.criterion

    manual_root = calculate_impurity(
        y_train, criterion
    )

    print("Manual Root Impurity:", manual_root)

    # Left and right child nodes

    left = tree.children_left[0]
    right = tree.children_right[0]

    # Get training samples belonging to each child

    leaf_nodes = model.apply(X_train)

    left_labels = y_train[leaf_nodes == left]
    right_labels = y_train[leaf_nodes == right]

    left_impurity = calculate_impurity(
        left_labels, criterion
    )

    right_impurity = calculate_impurity(
        right_labels, criterion
    )

    # Weighted child impurity

    total = len(y_train)

    weighted_impurity = (
        (len(left_labels) / total) * left_impurity
        +
        (len(right_labels) / total) * right_impurity
    )

    # Impurity reduction

    impurity_reduction = (
        manual_root - weighted_impurity
    )

    print("Left Child Impurity:", left_impurity)
    print("Right Child Impurity:", right_impurity)

    print("Weighted Child Impurity:",
          weighted_impurity)

    print("Impurity Reduction:",
          impurity_reduction)

    # Tree structure

    print("\nTree Depth:", model.get_depth())

    print("Number of Nodes:",
          tree.node_count)

    print("Number of Leaves:",
          model.get_n_leaves())

    # Accuracy

    train_accuracy = accuracy_score(
        y_train,
        model.predict(X_train)
    )

    val_accuracy = accuracy_score(
        y_val,
        model.predict(X_val)
    )

    print("\nTraining Accuracy:", train_accuracy)

    print("Validation Accuracy:", val_accuracy)

    accuracy_gap = train_accuracy - val_accuracy

    print("Training-Validation Gap:", accuracy_gap)

    return [
        root_feature,
        root_threshold,
        root_impurity,
        weighted_impurity,
        impurity_reduction,
        model.get_depth(),
        tree.node_count,
        model.get_n_leaves(),
        train_accuracy,
        val_accuracy
    ]


# Calculate Gini details

gini_results = tree_details(
    gini_model,
    "GINI DECISION TREE"
)

# Calculate Entropy details

entropy_results = tree_details(
    entropy_model,
    "ENTROPY DECISION TREE"
)


# ==========================================================
# 13. COMPARISON TABLE
# ==========================================================

comparison = pd.DataFrame({

    "Parameter": [
        "Root feature",
        "Root threshold",
        "Root impurity",
        "Weighted child impurity",
        "Impurity reduction",
        "Tree depth",
        "Number of nodes",
        "Number of leaves",
        "Training accuracy",
        "Validation accuracy"
    ],

    "Gini": gini_results,

    "Entropy": entropy_results

})

print("\n========== GINI VS ENTROPY COMPARISON ==========")

print(comparison.to_string(index=False))


# ==========================================================
# 14. TRAINING AND VALIDATION ACCURACY
# ==========================================================

print("\n========== ACCURACY COMPARISON ==========")

print("GINI TRAINING ACCURACY:",
      accuracy_score(y_train, gini_model.predict(X_train)))

print("GINI VALIDATION ACCURACY:",
      accuracy_score(y_val, gini_model.predict(X_val)))

print("ENTROPY TRAINING ACCURACY:",
      accuracy_score(y_train, entropy_model.predict(X_train)))

print("ENTROPY VALIDATION ACCURACY:",
      accuracy_score(y_val, entropy_model.predict(X_val)))


# ==========================================================
# 15. CONFUSION MATRIX
# ==========================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ConfusionMatrixDisplay.from_predictions(
    y_val,
    gini_model.predict(X_val),
    display_labels=["Low", "Moderate", "High"],
    ax=axes[0],
    colorbar=False
)

axes[0].set_title("Gini Confusion Matrix")

ConfusionMatrixDisplay.from_predictions(
    y_val,
    entropy_model.predict(X_val),
    display_labels=["Low", "Moderate", "High"],
    ax=axes[1],
    colorbar=False
)

axes[1].set_title("Entropy Confusion Matrix")

plt.tight_layout()
plt.show()


# ==========================================================
# 16. CLASSIFICATION REPORT
# ==========================================================

print("\n========== GINI CLASSIFICATION REPORT ==========")

print(classification_report(
    y_val,
    gini_model.predict(X_val),
    labels=[0, 1, 2],
    target_names=["Low", "Moderate", "High"],
    zero_division=0
))

print("\n========== ENTROPY CLASSIFICATION REPORT ==========")

print(classification_report(
    y_val,
    entropy_model.predict(X_val),
    labels=[0, 1, 2],
    target_names=["Low", "Moderate", "High"],
    zero_division=0
))


# ==========================================================
# 17. MAXIMUM DEPTH ANALYSIS
# ==========================================================

depth_values = [1, 2, 3, 4, 5, 6, 8, 10, None]

gini_train = []
gini_val = []

entropy_train = []
entropy_val = []

for depth in depth_values:

    # Gini model

    gm = DecisionTreeClassifier(
        criterion="gini",
        max_depth=depth,
        random_state=42
    )

    gm.fit(X_train, y_train)

    gini_train.append(
        accuracy_score(
            y_train, gm.predict(X_train)
        )
    )

    gini_val.append(
        accuracy_score(
            y_val, gm.predict(X_val)
        )
    )

    # Entropy model

    em = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=depth,
        random_state=42
    )

    em.fit(X_train, y_train)

    entropy_train.append(
        accuracy_score(
            y_train, em.predict(X_train)
        )
    )

    entropy_val.append(
        accuracy_score(
            y_val, em.predict(X_val)
        )
    )


# ==========================================================
# 18. ACCURACY VS MAXIMUM DEPTH - GINI
# ==========================================================

depth_labels = [
    "1", "2", "3", "4", "5", "6", "8", "10", "None"
]

plt.figure(figsize=(10, 5))

plt.plot(
    depth_labels,
    gini_train,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    depth_labels,
    gini_val,
    marker="s",
    label="Validation Accuracy"
)

plt.xlabel("Maximum Depth")
plt.ylabel("Accuracy")
plt.title("Gini: Training and Validation Accuracy")

plt.legend()
plt.grid()
plt.tight_layout()
plt.show()


# ==========================================================
# 19. ACCURACY VS MAXIMUM DEPTH - ENTROPY
# ==========================================================

plt.figure(figsize=(10, 5))

plt.plot(
    depth_labels,
    entropy_train,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    depth_labels,
    entropy_val,
    marker="s",
    label="Validation Accuracy"
)

plt.xlabel("Maximum Depth")
plt.ylabel("Accuracy")
plt.title("Entropy: Training and Validation Accuracy")

plt.legend()
plt.grid()
plt.tight_layout()
plt.show()


# ==========================================================
# 20. MAXIMUM DEPTH COMPARISON TABLE
# ==========================================================

depth_comparison = pd.DataFrame({

    "Maximum Depth": depth_labels,

    "Gini Training": gini_train,

    "Gini Validation": gini_val,

    "Entropy Training": entropy_train,

    "Entropy Validation": entropy_val

})

print("\n========== MAXIMUM DEPTH COMPARISON ==========")

print(depth_comparison.to_string(index=False))


# ==========================================================
# 21. FIND OPTIMAL MAXIMUM DEPTH
# ==========================================================

best_gini_index = np.argmax(gini_val)

best_entropy_index = np.argmax(entropy_val)

print("\n========== OPTIMAL MAXIMUM DEPTH ==========")

print("Best Gini Depth:",
      depth_labels[best_gini_index])

print("Best Gini Validation Accuracy:",
      gini_val[best_gini_index])

print("Best Entropy Depth:",
      depth_labels[best_entropy_index])

print("Best Entropy Validation Accuracy:",
      entropy_val[best_entropy_index])


# ==========================================================
# 22. UNDERFITTING AND OVERFITTING ANALYSIS
# ==========================================================

print("\n========== UNDERFITTING AND OVERFITTING ==========")

for i, depth in enumerate(depth_values):

    print("\nMaximum Depth:", depth)

    for name, train_acc, val_acc in [

        ("GINI", gini_train[i], gini_val[i]),

        ("ENTROPY", entropy_train[i], entropy_val[i])

    ]:

        gap = train_acc - val_acc

        print("\nModel:", name)

        print("Training Accuracy:", train_acc)

        print("Validation Accuracy:", val_acc)

        print("Accuracy Gap:", gap)

        if train_acc < 0.70 and val_acc < 0.70:

            print("Possible Underfitting")

        elif gap > 0.10:

            print("Possible Overfitting")

        else:

            print("No strong evidence of underfitting or overfitting")


# ==========================================================
# 23. FEATURE IMPORTANCE REPRESENTATION
# ==========================================================

plt.figure(figsize=(9, 5))

plt.bar(
    feature_columns,
    gini_model.feature_importances_
)

plt.title("Feature Importance - Gini Decision Tree")
plt.xlabel("Input Features")
plt.ylabel("Importance")
plt.tight_layout()
plt.show()


plt.figure(figsize=(9, 5))

plt.bar(
    feature_columns,
    entropy_model.feature_importances_
)

plt.title("Feature Importance - Entropy Decision Tree")
plt.xlabel("Input Features")
plt.ylabel("Importance")
plt.tight_layout()
plt.show()


# ==========================================================
# 24. FINAL TEST ACCURACY
# ==========================================================

print("\n========== FINAL TEST ACCURACY ==========")

gini_test = accuracy_score(
    y_test,
    gini_model.predict(X_test)
)

entropy_test = accuracy_score(
    y_test,
    entropy_model.predict(X_test)
)

print("Gini Test Accuracy:", gini_test)

print("Entropy Test Accuracy:", entropy_test)


print("\n==========================================")
print("DECISION TREE CLASSIFICATION COMPLETED")
print("==========================================")
