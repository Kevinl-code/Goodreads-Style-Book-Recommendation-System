# file: train_recommender.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
import sqlite3
import joblib
import scipy.sparse as sp
from collections import defaultdict

# ------------------ Load CSVs ------------------
books = pd.read_csv("books.csv")        # book_id,title,authors,description,genres
ratings = pd.read_csv("ratings.csv")    # user_id,book_id,rating,timestamp
users = pd.read_csv("users.csv") if False else pd.DataFrame({'user_id': ratings['user_id'].unique()})

# ------------------ Label construction ------------------
ratings['like'] = (ratings['rating'] >= 4).astype(int)

# ------------------ Stats ------------------
print("Num users:", ratings['user_id'].nunique())
print("Num books:", ratings['book_id'].nunique())

# ------------------ TF-IDF Content ------------------
books['content'] = books['description'].fillna('') + ' ' + books['genres'].fillna('')
tfv = TfidfVectorizer(max_features=5000, stop_words='english')
book_tfidf = tfv.fit_transform(books['content'].values)
print("TF-IDF shape:", book_tfidf.shape)

# ------------------ Collaborative Filtering Setup ------------------
user_ids = ratings['user_id'].unique()
book_ids = books['book_id'].unique()
user2idx = {u: i for i, u in enumerate(user_ids)}
book2idx = {b: i for i, b in enumerate(book_ids)}

n_users = len(user_ids)
n_books = len(book_ids)
print("n_users", n_users, "n_books", n_books)

rows = ratings['user_id'].map(user2idx)
cols = ratings['book_id'].map(book2idx)
data = ratings['rating'].astype(float)
R = sp.csr_matrix((data, (rows, cols)), shape=(n_users, n_books))

latent_dim = 50

# SVD for items (books)
svd_items = TruncatedSVD(
    n_components=min(latent_dim, min(n_users, n_books) - 1),
    random_state=42
)
item_factors = svd_items.fit_transform(R.T)  # shape: (n_books, latent_dim)

# SVD for users
svd_users = TruncatedSVD(
    n_components=min(latent_dim, min(n_users, n_books) - 1),
    random_state=42
)
user_factors = svd_users.fit_transform(R)    # shape: (n_users, latent_dim)

print("item_factors.shape", item_factors.shape, "user_factors.shape", user_factors.shape)


# ------------------ Averages ------------------
user_avg = ratings.groupby('user_id')['rating'].mean().to_dict()
book_avg = ratings.groupby('book_id')['rating'].mean().to_dict()

# ------------------ User Content Profiles ------------------
books_idx_map = {b: i for i, b in enumerate(books['book_id'].values)}
user_profiles = defaultdict(lambda: sp.csr_matrix((1, book_tfidf.shape[1])))

for uid, group in ratings.groupby('user_id'):
    liked_books = group[group['rating'] >= 4]['book_id'].values
    if len(liked_books) > 0:
        vecs = [book_tfidf[books_idx_map[b]] for b in liked_books if b in books_idx_map]
        if len(vecs) > 0:
            stacked = sp.vstack(vecs)
            mean_vec = stacked.mean(axis=0)
            user_profiles[uid] = sp.csr_matrix(mean_vec)

# ------------------ Build Features ------------------
feature_list = []
labels = []

for idx, row in ratings.iterrows():
    u = row['user_id']
    b = row['book_id']

    ua = user_avg.get(u, 0.0)
    ba = book_avg.get(b, 0.0)

    if u in user2idx:
        user_vec = user_factors[user2idx[u]]
    else:
        user_vec = np.zeros(item_factors.shape[1])

    if b in book2idx:
        book_vec = item_factors[book2idx[b]]
    else:
        book_vec = np.zeros(item_factors.shape[1])

    user_profile_vec = user_profiles[u]
    if (b in books_idx_map) and user_profile_vec.nnz > 0:
        sim = cosine_similarity(user_profile_vec, book_tfidf[books_idx_map[b]])[0, 0]
    else:
        sim = 0.0

    features = np.hstack([[ua, ba, sim], user_vec, book_vec])
    feature_list.append(features)
    labels.append(row['like'])

X = np.vstack(feature_list)
y = np.array(labels)
print("Feature matrix shape:", X.shape)

# ------------------ Train/Test Split ------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training logistic regression...")
clf = LogisticRegression(max_iter=200, solver='lbfgs', class_weight='balanced')
clf.fit(X_train, y_train)
print("Training completed.")

# ------------------ Evaluation ------------------
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
auc = roc_auc_score(y_test, y_proba)

print("Evaluation metrics on test set:")
print(f"Accuracy: {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall: {rec:.4f}")
print(f"ROC AUC: {auc:.4f}")

# ------------------ Save Artifacts ------------------
# Save models individually so they can be loaded exactly in recommend_api.py
joblib.dump(svd_items, "svd_items.joblib")
joblib.dump(svd_users, "svd_users.joblib")
joblib.dump(tfv, "tfidf_vectorizer.joblib")
joblib.dump(clf, "log_reg_model.joblib")  

# Save mappings
joblib.dump(book2idx, "book2idx.joblib")
joblib.dump(user2idx, "user2idx.joblib")


conn = sqlite3.connect("recommender.db")
books[['book_id', 'title', 'authors', 'genres', 'description']].to_sql("books", conn, if_exists='replace', index=False)

item_df = pd.DataFrame(item_factors, index=book_ids)
item_df.index.name = 'book_id'
item_df.reset_index(inplace=True)
item_df.columns = ['book_id'] + [f'latent_{i}' for i in range(item_factors.shape[1])]
item_df.to_sql("book_latent", conn, if_exists='replace', index=False)

user_avg_df = pd.DataFrame(list(user_avg.items()), columns=['user_id', 'user_avg'])
user_avg_df.to_sql("user_avg", conn, if_exists='replace', index=False)
book_avg_df = pd.DataFrame(list(book_avg.items()), columns=['book_id', 'book_avg'])
book_avg_df.to_sql("book_avg", conn, if_exists='replace', index=False)

conn.close()
print("Artifacts saved: joblib models and recommender.db")
