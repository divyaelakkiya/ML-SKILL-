import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

print("All libraries imported successfully!")
data = pd.read_csv("superstore.csv", encoding="latin1")

print(data.head())
print("Dataset Shape:")
print(data.shape)

print("\nColumn Names:")
print(data.columns)

print("\nDataset Information:")
print(data.info())

print("\nStatistical Summary:")
print(data.describe())
data = data.drop_duplicates()

print("Shape After Removing Duplicates:")
print(data.shape)
data = data.dropna(
    subset=['Quantity', 'Discount', 'Sales']
)

print("Missing Values Removed")
print(data.shape)
data['Quantity'] = pd.to_numeric(
    data['Quantity'], errors='coerce'
)

data['Discount'] = pd.to_numeric(
    data['Discount'], errors='coerce'
)

data['Sales'] = pd.to_numeric(
    data['Sales'], errors='coerce'
)

print("Data Types Converted Successfully")
data = data.dropna(
    subset=['Quantity', 'Discount', 'Sales']
)

data = data[
    (data['Quantity'] > 0) &
    (data['Discount'] >= 0) &
    (data['Sales'] >= 0)
]

print("Dataset Shape After Cleaning:")
print(data.shape)

X = data[['Quantity', 'Discount']]

y = data['Sales']

print("Input Features (X):")
print(X.head())

print("\nTarget Variable (y):")
print(y.head())
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
model = LinearRegression()

model.fit(X_train, y_train)

print("Model Training Completed!")
print("Intercept:", model.intercept_)

print("Coefficients:", model.coef_)
y_pred = model.predict(X_test)

print("Predicted Sales:")
print(y_pred[:10])
result = pd.DataFrame({
    'Actual Sales': y_test.values,
    'Predicted Sales': y_pred
})

print("Actual vs Predicted Sales:")
print(result.head(10))
mae = mean_absolute_error(y_test, y_pred)

print("Mean Absolute Error:", mae)
r2 = r2_score(y_test, y_pred)

print("R2 Score:", r2)  
plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")

plt.ylabel("Predicted Sales")

plt.title("Actual vs Predicted Sales")

plt.show()
new_order = pd.DataFrame({
    'Quantity': [5],
    'Discount': [0.10]
})

predicted_sales = model.predict(new_order)

print("\nNew Order Details:")
print(new_order)

print("Predicted Sales:", predicted_sales[0])
