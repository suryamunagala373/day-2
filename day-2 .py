# Data Ingestion and Exploratory Data Analysis (EDA)

# Step 1: Import Libraries


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Step 2: Data Ingestion (Load Dataset)


# Load dataset
df = pd.read_csv("data.csv")

# Display first 5 rows
print("First 5 rows of dataset:")
print(df.head())


# Step 3: Dataset Information


# Check dataset information
print("\nDataset Info:")
print(df.info())

# Check statistical summary
print("\nStatistical Summary:")
print(df.describe())


# Step 4: Check Missing Values


print("\nMissing Values:")
print(df.isnull().sum())


# Step 5: Data Cleaning


# Fill missing values with mean (numeric columns)
df.fillna(df.mean(numeric_only=True), inplace=True)

# Remove duplicate rows
df.drop_duplicates(inplace=True)

print("\nData after cleaning:")
print(df.head())


# Step 6: Exploratory Data Analysis (EDA)

## Histogram


df.hist(figsize=(10,8))
plt.show()


## Correlation Heatmap


plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()


## Boxplot


plt.figure(figsize=(8,5))
sns.boxplot(data=df)
plt.title("Boxplot for Outlier Detection")
plt.show()


## Scatter Plot


# Example scatter plot (change columns according to dataset)
plt.scatter(df.iloc[:,0], df.iloc[:,1])
plt.xlabel(df.columns[0])
plt.ylabel(df.columns[1])
plt.title("Scatter Plot")
plt.show()


# Step 7: Save Cleaned Dataset


df.to_csv("cleaned_data.csv", index=False)
print("\nCleaned dataset saved successfully.")

