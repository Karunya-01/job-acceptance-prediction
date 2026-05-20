import pandas as pd
import numpy as np

df = pd.read_csv("C:/Karunya/job_acceptance_project/data/cleaned_data.csv")

# -----------------------------------------------
# 1. EXPERIENCE CATEGORY
# -----------------------------------------------
def exp_category(years):
    if years == 0:
        return 'Fresher'
    elif years <= 3:
        return 'Junior'
    else:
        return 'Senior'

df['experience_category'] = df['years_of_experience'].apply(exp_category)

# -----------------------------------------------
# 2. ACADEMIC PERFORMANCE BAND
# -----------------------------------------------
def academic_band(percentage):
    if percentage >= 80:
        return 'Excellent'
    elif percentage >= 65:
        return 'Good'
    elif percentage >= 50:
        return 'Average'
    else:
        return 'Poor'

df['academic_band'] = df['degree_percentage'].apply(academic_band)

# -----------------------------------------------
# 3. SKILLS MATCH LEVEL
# -----------------------------------------------
def skills_level(percentage):
    if percentage >= 75:
        return 'High'
    elif percentage >= 50:
        return 'Medium'
    else:
        return 'Low'

df['skills_level'] = df['skills_match_percentage'].apply(skills_level)

# -----------------------------------------------
# 4. INTERVIEW PERFORMANCE CATEGORY
# -----------------------------------------------
def interview_category(score):
    if score >= 80:
        return 'Excellent'
    elif score >= 60:
        return 'Good'
    elif score >= 40:
        return 'Average'
    else:
        return 'Poor'

df['interview_category'] = df['technical_score'].apply(interview_category)

# -----------------------------------------------
# 5. PLACEMENT PROBABILITY SCORE
# -----------------------------------------------
df['placement_probability'] = (
    df['technical_score'] * 0.3 +
    df['skills_match_percentage'] * 0.3 +
    df['communication_score'] * 0.2 +
    df['degree_percentage'] * 0.2
) / 100

# -----------------------------------------------
# CHECK
# -----------------------------------------------
print("New columns added:")
print(df[['experience_category', 'academic_band', 
          'skills_level', 'interview_category', 
          'placement_probability']].head(10))

print("\nExperience category counts:")
print(df['experience_category'].value_counts())

print("\nAcademic band counts:")
print(df['academic_band'].value_counts())

print("\nSkills level counts:")
print(df['skills_level'].value_counts())

# Save
df.to_csv("C:/Karunya/job_acceptance_project/data/featured_data.csv", index=False)
print("\nFeatured data saved!")