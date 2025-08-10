import sqlite3
import pandas as pd

# Connect to SQLite database
conn = sqlite3.connect("recommender.db")
cursor = conn.cursor()

# Step 1: Create tables
cursor.execute("""
CREATE TABLE IF NOT EXISTS books (
    book_id TEXT PRIMARY KEY,
    title TEXT,
    authors TEXT,
    genres TEXT,
    description TEXT
)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS ratings (
    user_id TEXT,
    book_id TEXT,
    rating INTEGER,
    timestamp INTEGER
)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    age INTEGER,
    location TEXT
)
""")

# Step 2: Read CSVs
books_df = pd.read_csv("books.csv")
ratings_df = pd.read_csv("ratings.csv")
users_df = pd.read_csv("users.csv")

# Step 3: Insert into tables
books_df.to_sql("books", conn, if_exists="append", index=False)
ratings_df.to_sql("ratings", conn, if_exists="append", index=False)
users_df.to_sql("users", conn, if_exists="append", index=False)

conn.commit()
conn.close()