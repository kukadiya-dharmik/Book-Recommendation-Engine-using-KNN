import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix

# ---------------------------------------------------
# Load datasets
# ---------------------------------------------------
books = pd.read_csv(
    "https://cdn.freecodecamp.org/project-data/book-recommendation/books.csv",
    encoding="ISO-8859-1"
)

ratings = pd.read_csv(
    "https://cdn.freecodecamp.org/project-data/book-recommendation/ratings.csv",
    encoding="ISO-8859-1"
)

# ---------------------------------------------------
# Filter active users and popular books
# ---------------------------------------------------
user_counts = ratings['user_id'].value_counts()
book_counts = ratings['isbn'].value_counts()

ratings = ratings[
    ratings['user_id'].isin(user_counts[user_counts >= 200].index) &
    ratings['isbn'].isin(book_counts[book_counts >= 100].index)
]

# ---------------------------------------------------
# Create book-user matrix
# ---------------------------------------------------
book_user_matrix = ratings.pivot_table(
    index='isbn',
    columns='user_id',
    values='rating'
).fillna(0)

# Convert to sparse matrix
book_user_sparse = csr_matrix(book_user_matrix.values)

# ---------------------------------------------------
# Train KNN model
# ---------------------------------------------------
knn = NearestNeighbors(
    metric='cosine',
    algorithm='brute'
)

knn.fit(book_user_sparse)

# ---------------------------------------------------
# Recommendation function
# ---------------------------------------------------
def get_recommends(book_title):
    # Get ISBN of the book
    book = books[books['title'] == book_title]
    if book.empty:
        return []

    isbn = book.iloc[0]['isbn']

    if isbn not in book_user_matrix.index:
        return []

    book_idx = book_user_matrix.index.get_loc(isbn)

    distances, indices = knn.kneighbors(
        book_user_matrix.iloc[book_idx].values.reshape(1, -1),
        n_neighbors=6
    )

    recommendations = []
    for i in range(1, len(distances[0])):
        rec_isbn = book_user_matrix.index[indices[0][i]]
        rec_title = books[books['isbn'] == rec_isbn]['title'].values[0]
        recommendations.append([rec_title, distances[0][i]])

    return recommendations

# ---------------------------------------------------
# Example usage
# ---------------------------------------------------
if __name__ == "__main__":
    book_name = "The Queen of the Damned (Vampire Chronicles (Paperback))"
    recs = get_recommends(book_name)

    print(f"Recommendations for '{book_name}':\n")
    for rec in recs:
        print(rec)
