import pymysql

OLD_DB = ""   # Change this to your current database name
NEW_DB = ""

# Connect to MySQL without specifying a database
conn = pymysql.connect(
    host="",
    port=3306,
    user="",
    password="",
    charset="utf8mb4"
)
cursor = conn.cursor()

# 1. Create the new database
cursor.execute(f"CREATE DATABASE IF NOT EXISTS {NEW_DB} CHARACTER SET utf8mb4;")

# 2. Get all tables from the original database
cursor.execute(f"SHOW TABLES IN {OLD_DB};")
tables = [t[0] for t in cursor.fetchall()]

# 3. Copy table schemas and data
for table in tables:
    # Create table schema
    cursor.execute(f"CREATE TABLE {NEW_DB}.{table} LIKE {OLD_DB}.{table};")
    # Copy data
    cursor.execute(f"INSERT INTO {NEW_DB}.{table} SELECT * FROM {OLD_DB}.{table};")

conn.commit()
cursor.close()
conn.close()

print(f"✅ Data has been migrated to the new database: {NEW_DB}")
