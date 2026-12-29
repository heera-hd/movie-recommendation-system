# Movie recommendation system using TF-IDF and cosine similarity
# Run: python recommend.py "Inception"
import math
import os
import sys
from collections import Counter
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))

MOVIES = [
    ("Inception", "sci-fi thriller dream mind action"),
    ("Interstellar", "sci-fi space time adventure drama"),
    ("The Dark Knight", "action crime superhero thriller"),
    ("Avengers Endgame", "action superhero adventure marvel"),
    ("Titanic", "romance drama ship love"),
    ("La La Land", "romance music drama love"),
    ("Toy Story", "animation family comedy adventure"),
    ("Finding Nemo", "animation family adventure ocean"),
    ("The Conjuring", "horror thriller ghost scary"),
    ("A Quiet Place", "horror thriller survival scary"),
    ("3 Idiots", "comedy drama college friendship"),
    ("Dangal", "drama sports wrestling family"),
    ("Baahubali", "action drama epic war kingdom"),
    ("Coco", "animation family music adventure"),
    ("Shutter Island", "thriller mystery mind twist"),
    ("Gravity", "sci-fi space survival thriller"),
]


def build_vectors(movies):  # converting tags to TF-IDF numbers
    docs = [tags.split() for _, tags in movies]
    vocab = sorted({w for doc in docs for w in doc})
    df_count = Counter(w for doc in docs for w in set(doc))
    n = len(docs)
    vectors = []
    for doc in docs:
        tf = Counter(doc)
        vec = [tf.get(w, 0) * math.log((n + 1) / (df_count[w] + 1)) for w in vocab]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


def recommend(title, movies, vectors, top_n=5):
    titles = [t for t, _ in movies]
    if title not in titles:
        return None
    i = titles.index(title)
    scores = sorted(
        ((sum(a * b for a, b in zip(vectors[i], vectors[j])), titles[j])
         for j in range(len(movies)) if j != i),
        reverse=True)
    return [(t, round(s, 3)) for s, t in scores[:top_n]]


def main():
    os.makedirs(os.path.join(BASE, "data"), exist_ok=True)
    os.makedirs(os.path.join(BASE, "outputs"), exist_ok=True)
    pd.DataFrame(MOVIES, columns=["title", "tags"]).to_csv(
        os.path.join(BASE, "data", "movies.csv"), index=False)
    vectors = build_vectors(MOVIES)
    queries = [sys.argv[1]] if len(sys.argv) > 1 else ["Inception", "Titanic", "Toy Story"]
    lines = []
    for q in queries:
        recs = recommend(q, MOVIES, vectors)
        if recs is None:
            lines.append(f"'{q}' not found. Available: {', '.join(t for t, _ in MOVIES)}")
        else:
            lines.append(f"Because you liked '{q}', you may like:")
            lines += [f"  - {t} (similarity {s})" for t, s in recs]
    output = "\n".join(lines)
    with open(os.path.join(BASE, "outputs", "recommendations.txt"), "w") as f:
        f.write(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
