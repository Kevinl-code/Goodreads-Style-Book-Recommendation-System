# file: recommend_api.py
import sqlite3
import numpy as np
import joblib
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity

# load artifacts
clf = joblib.load("log_reg_model.joblib")
svd_items = joblib.load("svd_items.joblib")
svd_users = joblib.load("svd_users.joblib")
tfv = joblib.load("tfidf_vectorizer.joblib")
log_reg = joblib.load("log_reg_model.joblib")
book2idx = joblib.load("book2idx.joblib")
user2idx = joblib.load("user2idx.joblib")


def predict_like(user_id, book_id):
    conn = sqlite3.connect("recommender.db")
    cur = conn.cursor()
    # fetch user_avg and book_avg
    row = cur.execute("SELECT user_avg FROM user_avg WHERE user_id=?", (user_id,)).fetchone()
    ua = float(row[0]) if row else 0.0
    brow = cur.execute("SELECT book_avg FROM book_avg WHERE book_id=?", (book_id,)).fetchone()
    ba = float(brow[0]) if brow else 0.0
    # latent vectors
    user_vec = np.zeros(svd_users.n_components)
    book_vec = np.zeros(svd_items.n_components)
    if user_id in user2idx:
        user_vec = svd_users.transform(np.zeros((1, svd_users.n_components)))  # placeholder if needed
        # ideally stored user_factors; for demo we set zeros if missing
    if book_id in book2idx:
        # load item latent from DB
        q = "SELECT " + ", ".join([f"latent_{i}" for i in range(svd_items.n_components)]) + " FROM book_latent WHERE book_id=?"
        r = cur.execute(q, (book_id,)).fetchone()
        if r:
            book_vec = np.array(r)
    # content similarity — try to construct user_profile from DB (we didn't persist it fully); use zero if missing
    sim = 0.0
    # Build features vector consistent with training: [ua, ba, sim] + user_vec + book_vec
    feat = np.hstack([[ua, ba, sim], user_vec.flatten(), book_vec.flatten()]).reshape(1, -1)
    proba = clf.predict_proba(feat)[0,1]
    conn.close()
    return proba

# For Top-N: compute score for candidate books and return top k
def recommend_top_n(user_id, candidate_book_ids, k=10):
    # naive approach: compute predict_like for each candidate (can be optimized by vectorizing)
    scores = []
    for b in candidate_book_ids:
        p = predict_like(user_id, b)
        scores.append((b, p))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:k]
