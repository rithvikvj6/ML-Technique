
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# 1. Load the dataset and display first five records
df = pd.read_csv(r"C:\Users\GOVIND\OneDrive\Documents\GitHub\ML tech lab\Salary.csv")

print("First five records:")
print(df.head())

# 2. Check for missing values and duplicate records
print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate records:")
print(df.duplicated().sum())

# 3. Plot scatter plot of experience against salary
plt.scatter(df['YearsExperience'], df['Salary'])
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Experience vs Salary")
plt.show()

# 4. Calculate correlation coefficient
correlation = df['YearsExperience'].corr(df['Salary'])
print("\nCorrelation Coefficient:", correlation)

# 5. Split dataset into 80% training and 20% testing
X = df[['YearsExperience']]
y = df['Salary']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 6. Implement Simple Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)

# 7. Display slope, intercept and regression equation
slope = model.coef_[0]
intercept = model.intercept_

print("\nSlope:", slope)
print("Intercept:", intercept)

print("\nRegression Equation:")
print("Salary =", slope, "* YearsExperience +", intercept)

# 8. Plot regression line along with actual data points
y_pred = model.predict(X_test)

plt.scatter(X_test, y_test, label="Actual Data")
plt.plot(X_test, y_pred, color='red', label="Regression Line")

plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Simple Linear Regression")
plt.legend()
plt.show()

# Model Evaluation
print("\nModel Evaluation:")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))
