import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("C:/Karunya/job_acceptance_project/data/HR_Job_Placement_Dataset.csv")

# First look
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nColumn info:")
print(df.info())
print("\nBasic statistics:")
print(df.describe())
print("\nMissing values:")
print(df.isnull().sum())