# Assignment: Data Loading, Analysis, and Visualization
# Author: [Your Name]

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ----------------------------
# Task 1: Load and Explore the Dataset
# ----------------------------

try:
    # Load Iris dataset
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

    # Display first 5 rows
    print("First 5 rows of the dataset:")
    print(df.head())

    # Explore structure
    print("\nDataset info:")
    print(df.info())

    # Check missing values
    print("\nMissing values per column:")
    print(df.isnull().sum())

except FileNotFoundError:
    print("Error: Dataset file not found.")
except Exception as e:
    print(f"An error occurred: {e}")

# ----------------------------
# Task 2: Basic Data Analysis
# ----------------------------

# Descriptive statistics
print("\nDescriptive statistics of numerical columns:")
print(df.describe())

# Group by species and compute mean of each numerical column
print("\nAverage measurements per species:")
print(df.groupby('species').mean())

# Observation: Iris-setosa has smaller sepal and petal sizes compared to other species

# ----------------------------
# Task 3: Data Visualization
# ----------------------------

# Set Seaborn style
sns.set(style="whitegrid")

# 1️⃣ Line Chart (example: trend of sepal length across samples)
plt.figure(figsize=(8, 4))
plt.plot(df.index, df['sepal length (cm)'], label='Sepal Length', color='blue')
plt.title("Sepal Length Trend Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2️⃣ Bar Chart (average petal length per species)
plt.figure(figsize=(6, 4))
sns.barplot(x='species', y='petal length (cm)', data=df, palette='viridis')
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3️⃣ Histogram (distribution of sepal width)
plt.figure(figsize=(6, 4))
plt.hist(df['sepal width (cm)'], bins=15, color='orange', edgecolor='black')
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4️⃣ Scatter Plot (sepal length vs petal length)
plt.figure(figsize=(6, 4))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df, palette='Set1')
plt.title("Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# Additional observation:
# - Setosa has smaller petal and sepal sizes
# - Versicolor and Virginica overlap in sepal and petal measurements
