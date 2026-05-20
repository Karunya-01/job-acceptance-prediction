import pandas as pd
import numpy as np

df = pd.read_csv("C:/Karunya/job_acceptance_project/data/HR_Job_Placement_Dataset.csv")

# -----------------------------------------------
# STEP 1: Fix Missing Values
# -----------------------------------------------

# Numeric columns - fill with median
df['ssc_percentage'].fillna(df['ssc_percentage'].median(), inplace=True)
df['hsc_percentage'].fillna(df['hsc_percentage'].median(), inplace=True)
df['notice_period_days'].fillna(df['notice_period_days'].median(), inplace=True)
df['employment_gap_months'].fillna(df['employment_gap_months'].median(), inplace=True)

# Categorical columns - fill with mode
df['career_switch_willingness'].fillna(df['career_switch_willingness'].mode()[0], inplace=True)
df['relevant_experience'].fillna(df['relevant_experience'].mode()[0], inplace=True)
df['job_role_match'].fillna(df['job_role_match'].mode()[0], inplace=True)
df['layoff_history'].fillna(df['layoff_history'].mode()[0], inplace=True)
df['relocation_willingness'].fillna(df['relocation_willingness'].mode()[0], inplace=True)

# -----------------------------------------------
# STEP 2: Fix Target Column
# -----------------------------------------------

# status column - Placed = 1, Not Placed = 0
df['status'] = df['status'].map({'Placed': 1, 'Not Placed': 0})
print("Status value counts:")
print(df['status'].value_counts())

# -----------------------------------------------
# STEP 3: Standardize categorical values
# -----------------------------------------------

# Strip spaces and lowercase all categorical columns
cat_cols = ['gender', 'degree_specialization', 'internship_experience',
            'career_switch_willingness', 'relevant_experience', 'company_tier',
            'job_role_match', 'competition_level', 'bond_requirement',
            'layoff_history', 'relocation_willingness']

for col in cat_cols:
    df[col] = df[col].str.strip().str.title()

# -----------------------------------------------
# STEP 4: Check after cleaning
# -----------------------------------------------
print("\nMissing values after cleaning:")
print(df.isnull().sum())
print("\nShape:", df.shape)

# Save cleaned data
df.to_csv("C:/Karunya/job_acceptance_project/data/cleaned_data.csv", index=False)
print("\nCleaned data saved!")