from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load built-in dataset
newsgroups = fetch_20newsgroups(subset='train')
data = newsgroups.data[:1000]  # limit for speed

# Convert text to vectors
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(data)

# Compute similarity matrix
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Recommendation function
def get_recommendations(index, top_n=5):
    sim_scores = list(enumerate(cosine_sim[index]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Skip itself (index 0)
    sim_scores = sim_scores[1:top_n+1]

    recommended_indices = [i[0] for i in sim_scores]
    return [data[i] for i in recommended_indices]