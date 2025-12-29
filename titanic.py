import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# ------------------ LOAD DATA ------------------
df = pd.read_csv("titanic.csv")

print("Dataset Loaded Successfully")
print(df.head())
print("\nMissing Values:\n", df.isnull().sum())

# =========================================================
# 1. Survival Rate by Passenger Class
# =========================================================
print("\n1. Survival Rate by Passenger Class")
class_survival = df.groupby("Pclass")["Survived"].mean()
print(class_survival)

# =========================================================
# 2. Gender Bias in Survival
# =========================================================
print("\n2. Gender Survival Rate")
gender_survival = df.groupby("Sex")["Survived"].mean()
overall_survival = df["Survived"].mean()
print(gender_survival)
print("Overall Survival Rate:", overall_survival)

# =========================================================
# 3. Missing Cabin Class Analysis
# =========================================================
print("\n3. Survival with / without Cabin")
df["HasCabin"] = df["Cabin"].notna()
cabin_survival = df.groupby("HasCabin")["Survived"].mean()
print(cabin_survival)

# =========================================================
# 4. Family Size Impact
# =========================================================
print("\n4. Family Size Impact")
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
print("Correlation with Survival:",
      df["FamilySize"].corr(df["Survived"]))

plt.hist(df["FamilySize"], bins=10)
plt.title("Family Size Distribution")
plt.xlabel("Family Size")
plt.ylabel("Count")
plt.show()

# =========================================================
# 5. Age Distribution of Survivors vs Non-Survivors
# =========================================================
print("\n5. Age Distribution")
sns.histplot(df[df["Survived"] == 1]["Age"].dropna(),
             color="green", label="Survived", bins=30)
sns.histplot(df[df["Survived"] == 0]["Age"].dropna(),
             color="red", label="Not Survived", bins=30)
plt.legend()
plt.title("Age Distribution by Survival")
plt.show()

# =========================================================
# 6. Embarkation Port Analysis
# =========================================================
print("\n6. Survival Rate by Embarkation Port")
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)
embark_survival = df.groupby("Embarked")["Survived"].mean()
print(embark_survival)

# =========================================================
# 7. Ticket Class vs Survival
# =========================================================
print("\n7. Ticket Class vs Survival")
df["TicketClass"] = df["Ticket"].astype(str).str[0]
ticket_survival = df.groupby("TicketClass")["Survived"].mean()
print(ticket_survival)

# =========================================================
# 8. Missing Fare Handling
# =========================================================
print("\n8. Missing Fare Handling")
print("Missing Fare Count:", df["Fare"].isnull().sum())

df["Fare"] = df.groupby("Pclass")["Fare"].transform(
    lambda x: x.fillna(x.median())
)

# =========================================================
# 9. Correlation Matrix Analysis
# =========================================================
print("\n9. Correlation Matrix")
corr = df[["Age", "Fare", "Survived"]].corr()
print(corr)

sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# =========================================================
# 10. Advanced Feature Engineering (Family Size Groups)
# =========================================================
print("\n10. Advanced Family Size Survival Analysis")

df["FamilyGroup"] = df["FamilySize"].apply(
    lambda x: "Solo" if x == 1 else "Family"
)

family_survival = df.groupby("FamilyGroup")["Survived"].mean()
print(family_survival)

print("\nAnalysis Completed Successfully")
