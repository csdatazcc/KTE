import pandas as pd
import pymysql
from db_configs import get_db_connection

CSV_PATH = "pokemon_200.csv"
DB_NAME = "pokemon"
TABLE_NAME = "pokemon_data"

# Step 1: Connect to MySQL without specifying a database, so the database can be created
conn = pymysql.connect(
    host="",
    port=3306,
    user="",
    password="",
    charset="utf8mb4",
)
cursor = conn.cursor()

# Step 2: Create the database if it does not exist
cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DB_NAME} CHARACTER SET utf8mb4;")
conn.commit()

# Close the initial connection
cursor.close()
conn.close()

# Step 3: Connect to the new database
conn = get_db_connection(DB_NAME)
cursor = conn.cursor()

# Step 4: Create the table if it does not exist
create_table_sql = f"""
CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(255),
    type_1 VARCHAR(255),
    type_2 VARCHAR(255),
    caption TEXT
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""
cursor.execute(create_table_sql)
conn.commit()

# Step 5: Read the CSV
df = pd.read_csv(CSV_PATH)
df = df.where(pd.notnull(df), None)

# Step 6: Insert data
insert_sql = f"""
INSERT INTO {TABLE_NAME} (name, type_1, type_2, caption)
VALUES (%s, %s, %s, %s)
"""

data_to_insert = df[["name", "type_1", "type_2", "caption"]].values.tolist()

cursor.executemany(insert_sql, data_to_insert)
conn.commit()

cursor.close()
conn.close()

print("✅ The database has been created and the data was inserted successfully!")
