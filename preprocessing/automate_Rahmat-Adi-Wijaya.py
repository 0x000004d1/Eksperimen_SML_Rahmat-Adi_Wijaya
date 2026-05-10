import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# =========================================================
# DOWNLOAD DATASET
# =========================================================

path = kagglehub.dataset_download(
    "altruistdelhite04/loan-prediction-problem-dataset"
)

print("Path to dataset files:", path)

# =========================================================
# LOAD DATASET
# =========================================================

dataset_file = os.path.join(
    path,
    "train_u6lujuX_CVtuZ9i.csv"
)

df = pd.read_csv(dataset_file)

print("\nDataset Preview:")
print(df.head())

# =========================================================
# DATASET INFORMATION
# =========================================================

print("\nDataset Columns:")
print(df.columns.tolist())

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# =========================================================
# EXPLORATORY DATA ANALYSIS (EDA)
# =========================================================

TARGET_COLUMN = 'Loan_Status'

# Missing Values
print("\nMissing Values:")
missing_values = df.isnull().sum()
print(missing_values)

# Missing Values Heatmap
plt.figure(figsize=(10, 5))

sns.heatmap(
    df.isnull(),
    cbar=False,
    cmap='viridis'
)

#plt.title('Missing Values Heatmap')

# plt.show()

# Target Distribution
plt.figure(figsize=(8, 5))

sns.countplot(
    x=TARGET_COLUMN,
    data=df
)

# plt.title('Loan Status Distribution')

# plt.show()

# Numerical Features Distribution
df.hist(figsize=(12, 10))

plt.tight_layout()

# plt.show()

# Correlation Matrix
numeric_df = df.select_dtypes(
    include=['int64', 'float64']
)

plt.figure(figsize=(12, 8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap='coolwarm'
)

# plt.title('Correlation Matrix')

# plt.show()

# Categorical Features Distribution
categorical_cols = df.select_dtypes(
    include=['object']
).columns.tolist()

if TARGET_COLUMN in categorical_cols:
    categorical_cols.remove(TARGET_COLUMN)

for col in categorical_cols:

    plt.figure(figsize=(6, 4))

    sns.countplot(
        x=col,
        data=df
    )

    # plt.title(f'Distribution of {col}')

    # plt.xticks(rotation=45)

    # plt.show()

# Boxplot Numerical Features
numerical_cols = df.select_dtypes(
    include=['int64', 'float64']
).columns.tolist()

for col in numerical_cols:

    plt.figure(figsize=(6, 4))

    sns.boxplot(
        x=df[col]
    )

    # plt.title(f'Boxplot of {col}')

    # plt.show()

# =========================================================
# DATA PREPROCESSING
# =========================================================

# Drop Loan_ID if exists
if 'Loan_ID' in df.columns:
    df.drop(
        'Loan_ID',
        axis=1,
        inplace=True
    )

print("\nDataset After Dropping Loan_ID:")
print(df.head())

# Re-identify columns
categorical_cols = df.select_dtypes(
    include=['object']
).columns.tolist()

numerical_cols = df.select_dtypes(
    include=['int64', 'float64']
).columns.tolist()

if TARGET_COLUMN in categorical_cols:
    categorical_cols.remove(TARGET_COLUMN)

print("\nCategorical Columns:")
print(categorical_cols)

print("\nNumerical Columns:")
print(numerical_cols)

# =========================================================
# HANDLE MISSING VALUES
# =========================================================

num_imputer = SimpleImputer(
    strategy='median'
)

cat_imputer = SimpleImputer(
    strategy='most_frequent'
)

df[numerical_cols] = num_imputer.fit_transform(
    df[numerical_cols]
)

df[categorical_cols] = cat_imputer.fit_transform(
    df[categorical_cols]
)

print("\nMissing Values After Imputation:")
print(df.isnull().sum())

# =========================================================
# ENCODING
# =========================================================

encoder = LabelEncoder()

for col in categorical_cols:

    df[col] = encoder.fit_transform(
        df[col]
    )

# Encode target
df[TARGET_COLUMN] = encoder.fit_transform(
    df[TARGET_COLUMN]
)

print("\nDataset After Encoding:")
print(df.head())

# =========================================================
# FEATURE SCALING
# =========================================================

scaler = StandardScaler()

df[numerical_cols] = scaler.fit_transform(
    df[numerical_cols]
)

print("\nDataset After Scaling:")
print(df.head())

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X = df.drop(
    TARGET_COLUMN,
    axis=1
)

y = df[TARGET_COLUMN]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain Test Split Result:")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

# =========================================================
# SAVE PROCESSED DATASET
# =========================================================

processed_df = pd.concat(
    [X, y],
    axis=1
)

processed_df.to_csv(
    'preprocessing/processed_dataset.csv',
    index=False
)

print("\nProcessed dataset saved successfully.")