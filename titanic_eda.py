import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("train.csv")
# Display first 5 rows
print("First 5 Rows:")
print(df.head())

# Dataset information
print("\nDataset Information:")
print(df.info())

# Statistical description
print("\nStatistical Description:")
print(df.describe())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicates
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Handle missing values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)

# Grouping and aggregation
print("\nSurvival by Gender:")
print(df.groupby("Sex")["Survived"].mean())

print("\nSurvival by Passenger Class:")
print(df.groupby("Pclass")["Survived"].mean())

# Survival chart
sns.countplot(data=df, x="Survived")
plt.title("Titanic Survival Count")
plt.show()

# Age distribution
plt.hist(df["Age"], bins=20)
plt.title("Passenger Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()

# Survival by gender
sns.barplot(data=df, x="Sex", y="Survived")
plt.title("Survival Rate by Gender")
plt.show()

print("\nEDA Completed Successfully!")