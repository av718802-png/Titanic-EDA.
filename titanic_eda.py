import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(r"C:\Users\acer\Downloads\titanic\train.csv")

print("Titanic Dataset Loaded Successfully!")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# Data Cleaning

df["Age"] = df["Age"].fillna(df["Age"].median())

df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)

df = df.drop(columns=["Cabin"])

print("\nAfter Data Cleaning:")
print(df.isnull().sum())

# Survival Count Visualization

sns.countplot(x="Survived", data=df)

plt.title("Titanic Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")

plt.show()

plt.title("Titanic Survival Count")
plt.show()

sns.countplot(x="Survived", data=df)

plt.title("Titanic Survival Count")
plt.xlabel("0 = Not Survived, 1 = Survived")
plt.ylabel("Number of Passengers")

plt.show()

# Gender-wise Survival Rate

sns.barplot(x="Sex", y="Survived", data=df)

plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")

plt.show()

# Class-wise Survival Rate

sns.barplot(x="Pclass", y="Survived", data=df)

plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")

plt.show()

# Age Group-wise Survival Analysis

df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0, 12, 18, 35, 60, 100],
    labels=["Child", "Teenager", "Adult", "Middle Age", "Senior"]
)

sns.barplot(x="AgeGroup", y="Survived", data=df)

plt.title("Survival Rate by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Survival Rate")

plt.show()

# 1. Only 38.4% of passengers survived the Titanic disaster.
# 2. Female passengers had a much higher survival rate than male passengers.
# 3. First-class passengers had the highest survival rate, while third-class passengers had the lowest.
# 4. Age played an important role in survival chances.
# 5. Overall, gender and passenger class were important factors associated with survival.


print("\n--- Important Insights ---")
print("1. Around 38.4% passengers survived.")
print("2. Female passengers had a higher survival rate than males.")
print("3. First-class passengers had better survival chances.")
print("4. Survival rates varied across different age groups.")
print("5. Most passengers did not survive.")