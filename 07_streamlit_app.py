import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# -----------------------------------------------
# PAGE CONFIG
# -----------------------------------------------
st.set_page_config(
    page_title="Job Acceptance Prediction System",
    page_icon="🎯",
    layout="wide"
)

# -----------------------------------------------
# LOAD DATA
# -----------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("C:/Karunya/job_acceptance_project/data/featured_data.csv")
    return df

df = load_data()

# -----------------------------------------------
# TITLE
# -----------------------------------------------
st.title("🎯 Job Acceptance Prediction System")
st.markdown("---")

# -----------------------------------------------
# SIDEBAR FILTERS
# -----------------------------------------------
st.sidebar.title("🔍 Filters")

company_filter = st.sidebar.multiselect(
    "Select Company Tier",
    options=df['company_tier'].unique(),
    default=df['company_tier'].unique()
)

gender_filter = st.sidebar.multiselect(
    "Select Gender",
    options=df['gender'].unique(),
    default=df['gender'].unique()
)

experience_filter = st.sidebar.multiselect(
    "Select Experience Category",
    options=df['experience_category'].unique(),
    default=df['experience_category'].unique()
)

# Apply filters
filtered_df = df[
    (df['company_tier'].isin(company_filter)) &
    (df['gender'].isin(gender_filter)) &
    (df['experience_category'].isin(experience_filter))
]

# -----------------------------------------------
# KPI CARDS
# -----------------------------------------------
st.subheader("📊 Key Performance Indicators")

col1, col2, col3, col4, col5 = st.columns(5)

total_candidates = len(filtered_df)
placed = filtered_df['status'].sum()
placement_rate = round(placed / total_candidates * 100, 2)
avg_interview = round(filtered_df['technical_score'].mean(), 2)
avg_skills = round(filtered_df['skills_match_percentage'].mean(), 2)
dropout_rate = round((1 - filtered_df['status'].mean()) * 100, 2)
high_risk = len(filtered_df[filtered_df['placement_probability'] < 0.5])
high_risk_pct = round(high_risk / total_candidates * 100, 2)

col1.metric("👥 Total Candidates", f"{total_candidates:,}")
col2.metric("✅ Placement Rate", f"{placement_rate}%")
col3.metric("📝 Avg Interview Score", f"{avg_interview}")
col4.metric("🎯 Avg Skills Match", f"{avg_skills}%")
col5.metric("⚠️ High Risk %", f"{high_risk_pct}%")

st.markdown("---")

# -----------------------------------------------
# CHARTS ROW 1
# -----------------------------------------------
st.subheader("📈 Placement Analysis")

col1, col2, col3 = st.columns(3)

with col1:
    st.write("**Placement Status Distribution**")
    fig, ax = plt.subplots()
    filtered_df['status'].value_counts().plot(
        kind='pie', autopct='%1.1f%%',
        colors=['coral', 'skyblue'],
        labels=['Not Placed', 'Placed'], ax=ax
    )
    ax.set_ylabel('')
    st.pyplot(fig)
    plt.close()

with col2:
    st.write("**Placement by Company Tier**")
    fig, ax = plt.subplots()
    tier_data = filtered_df.groupby('company_tier')['status'].mean() * 100
    tier_data.plot(kind='bar', color='teal', ax=ax)
    ax.set_xlabel('Company Tier')
    ax.set_ylabel('Placement Rate %')
    plt.xticks(rotation=45)
    st.pyplot(fig)
    plt.close()

with col3:
    st.write("**Placement by Experience**")
    fig, ax = plt.subplots()
    exp_data = filtered_df.groupby('experience_category')['status'].mean() * 100
    exp_data.plot(kind='bar', color='purple', ax=ax)
    ax.set_xlabel('Experience')
    ax.set_ylabel('Placement Rate %')
    plt.xticks(rotation=45)
    st.pyplot(fig)
    plt.close()

st.markdown("---")

# -----------------------------------------------
# CHARTS ROW 2
# -----------------------------------------------
st.subheader("🎓 Academic & Skills Analysis")

col1, col2, col3 = st.columns(3)

with col1:
    st.write("**Academic Band vs Placement**")
    fig, ax = plt.subplots()
    acad_data = filtered_df.groupby('academic_band')['status'].mean() * 100
    acad_data.plot(kind='bar', color='gold', ax=ax)
    ax.set_xlabel('Academic Band')
    ax.set_ylabel('Placement Rate %')
    plt.xticks(rotation=45)
    st.pyplot(fig)
    plt.close()

with col2:
    st.write("**Skills Level vs Placement**")
    fig, ax = plt.subplots()
    skills_data = filtered_df.groupby('skills_level')['status'].mean() * 100
    skills_data.plot(kind='bar', color='steelblue', ax=ax)
    ax.set_xlabel('Skills Level')
    ax.set_ylabel('Placement Rate %')
    plt.xticks(rotation=45)
    st.pyplot(fig)
    plt.close()

with col3:
    st.write("**Gender vs Placement**")
    fig, ax = plt.subplots()
    gender_data = filtered_df.groupby('gender')['status'].mean() * 100
    gender_data.plot(kind='bar', color=['pink', 'lightblue'], ax=ax)
    ax.set_xlabel('Gender')
    ax.set_ylabel('Placement Rate %')
    plt.xticks(rotation=45)
    st.pyplot(fig)
    plt.close()

st.markdown("---")

# -----------------------------------------------
# PREDICTION SECTION
# -----------------------------------------------
st.subheader("🤖 Job Acceptance Predictor")
st.write("Enter candidate details to predict job acceptance!")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.slider("Age", 21, 34, 27)
    technical_score = st.slider("Technical Score", 0, 100, 70)
    communication_score = st.slider("Communication Score", 0, 100, 70)
    skills_match = st.slider("Skills Match %", 0, 100, 70)

with col2:
    degree_percentage = st.slider("Degree Percentage", 50, 95, 70)
    years_experience = st.slider("Years of Experience", 0, 10, 2)
    certifications = st.slider("Certifications Count", 0, 10, 2)
    aptitude_score = st.slider("Aptitude Score", 0, 100, 70)

with col3:
    company_tier = st.selectbox("Company Tier", df['company_tier'].unique())
    internship = st.selectbox("Internship Experience", df['internship_experience'].unique())
    competition = st.selectbox("Competition Level", df['competition_level'].unique())
    gender = st.selectbox("Gender", df['gender'].unique())

if st.button("🎯 Predict Job Acceptance"):
    # Simple prediction based on placement probability
    placement_prob = (
        technical_score * 0.3 +
        skills_match * 0.3 +
        communication_score * 0.2 +
        degree_percentage * 0.2
    ) / 100

    if placement_prob >= 0.65:
        st.success(f"✅ This candidate is likely to be PLACED! (Score: {placement_prob:.2f})")
    else:
        st.error(f"❌ This candidate may NOT be placed. (Score: {placement_prob:.2f})")

st.markdown("---")
st.caption("Job Acceptance Prediction System | GUVI HCL Project")