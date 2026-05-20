import pandas as pd
from sqlalchemy import create_engine

df = pd.read_csv("C:/Karunya/job_acceptance_project/data/featured_data.csv")

# Add a count column
df['candidate_count'] = 1

# MySQL connection
engine = create_engine('mysql+pymysql://root:12345@localhost/job_placement_db')

# Insert data
df.to_sql('job_placements', con=engine, if_exists='replace', index=False)

print("Data inserted successfully!")
print(f"Total rows inserted: {len(df)}")