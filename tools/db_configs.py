# db_config.py
import pymysql
from pymysql.cursors import DictCursor

def get_db_connection(database_name: str):
    """
    Return a pymysql database connection to the specified database.
    """
    return pymysql.connect(
        host="",
        port=3306,
        user="",
        password="",
        database=database_name,
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor
    )
