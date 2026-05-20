import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load CLEANED data - not original!
df = pd.read_csv("C:/Karunya/job_acceptance_project/data/cleaned_data.csv")

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# 1. PLACEMENT STATUS DISTRIBUTION
plt.figure()
df['status'].value_counts().plot(kind='bar', color=['coral', 'skyblue'])
plt.title('Placement Status Distribution')
plt.xlabel('Status (0=Not Placed, 1=Placed)')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('C:/Karunya/job_acceptance_project/output/01_status_distribution.png')
plt.close()
print("1. Status distribution done!")

# 2. DEGREE VS PLACEMENT
plt.figure()
sns.boxplot(data=df, x='status', y='degree_percentage', palette=['coral', 'skyblue'])
plt.title('Degree Percentage vs Placement Status')
plt.tight_layout()
plt.savefig('C:/Karunya/job_acceptance_project/output/02_degree_vs_placement.png')
plt.close()
print("2. Degree done!")

# 3. TECHNICAL SCORE VS PLACEMENT
plt.figure()
sns.boxplot(data=df, x='status', y='technical_score', palette=['coral', 'skyblue'])
plt.title('Technical Score vs Placement Status')
plt.tight_layout()
plt.savefig('C:/Karunya/job_acceptance_project/output/03_technical_vs_placement.png')
plt.close()
print("3. Technical score done!")

# 4. SKILLS MATCH VS PLACEMENT
plt.figure()
sns.boxplot(data=df, x='status', y='skills_match_percentage', palette=['coral', 'skyblue'])
plt.title('Skills Match % vs Placement Status')
plt.tight_layout()
plt.savefig('C:/Karunya/job_acceptance_project/output/04_skills_vs_placement.png')
plt.close()
print("4. Skills match done!")

# 5. COMPANY TIER VS ACCEPTANCE RATE
tier_acceptance = df.groupby('company_tier')['status'].mean().sort_values(ascending=False)
plt.figure()
tier_acceptance.plot(kind='bar', color='teal')
plt.title('Company Tier vs Acceptance Rate')
plt.tight_layout()
plt.savefig('C:/Karunya/job_acceptance_project/output/05_tier_acceptance.png')
plt.close()
print("5. Company tier done!")

# 6. EXPERIENCE VS PLACEMENT
exp_placement = df.groupby('years_of_experience')['status'].mean()
plt.figure()
exp_placement.plot(kind='line', marker='o', color='purple')
plt.title('Years of Experience vs Placement Rate')
plt.tight_layout()
plt.savefig('C:/Karunya/job_acceptance_project/output/06_experience_placement.png')
plt.close()
print("6. Experience done!")

# 7. CERTIFICATIONS VS PLACEMENT
cert_placement = df.groupby('certifications_count')['status'].mean()
plt.figure()
cert_placement.plot(kind='bar', color='gold')
plt.title('Certifications Count vs Placement Rate')
plt.tight_layout()
plt.savefig('C:/Karunya/job_acceptance_project/output/07_certifications_placement.png')
plt.close()
print("7. Certifications done!")

# 8. GENDER VS PLACEMENT
gender_placement = df.groupby('gender')['status'].mean()
plt.figure()
gender_placement.plot(kind='bar', color=['pink', 'lightblue'])
plt.title('Gender vs Placement Rate')
plt.tight_layout()
plt.savefig('C:/Karunya/job_acceptance_project/output/08_gender_placement.png')
plt.close()
print("8. Gender done!")

# 9. COMMUNICATION SCORE VS PLACEMENT
plt.figure()
sns.boxplot(data=df, x='status', y='communication_score', palette=['coral', 'skyblue'])
plt.title('Communication Score vs Placement')
plt.tight_layout()
plt.savefig('C:/Karunya/job_acceptance_project/output/09_communication_placement.png')
plt.close()
print("9. Communication done!")

# 10. CORRELATION HEATMAP
plt.figure(figsize=(12, 8))
numeric_cols = df.select_dtypes(include=[np.number]).columns
corr_matrix = df[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('C:/Karunya/job_acceptance_project/output/10_correlation_heatmap.png')
plt.close()
print("10. Correlation heatmap done!")

print("\nAll 10 EDA graphs saved!")