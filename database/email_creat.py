import pandas as pd
from db_configs import get_db_connection

CSV_PATH = "marketing_emails_200.csv"  # Your CSV file
DB_NAME = ""               # Use the same database
TABLE_NAME = ""

# Step 1: Connect to the database
conn = get_db_connection(DB_NAME)
cursor = conn.cursor()

# Step 2: Create the table if it does not exist
create_table_sql = f"""
CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
    id INT AUTO_INCREMENT PRIMARY KEY,
    subject VARCHAR(255),
    `from` VARCHAR(255),
    `to` VARCHAR(255),
    context TEXT
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""
cursor.execute(create_table_sql)
conn.commit()

# Step 3: Read the CSV
df = pd.read_csv(CSV_PATH)

# Step 4: Convert NaN to None
df = df.where(pd.notnull(df), None)

# Step 5: Insert data
insert_sql = f"""
INSERT INTO {TABLE_NAME} (subject, `from`, `to`, context)
VALUES (%s, %s, %s, %s)
"""

data_to_insert = df[["subject", "from", "to", "context"]].values.tolist()
cursor.executemany(insert_sql, data_to_insert)
conn.commit()

cursor.close()
conn.close()

print("✅ The marketing_email data has been imported into the database successfully")
