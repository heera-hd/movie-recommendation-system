# Movie Recommendation System

By Heera H.D

This is a simple movie recommendation project. If you give one movie name, it suggests 5 similar movies.

I took 16 movies and wrote tags for each movie, like genre and keywords. For example, Inception has tags like sci-fi, thriller, dream and action. Then I converted the tags into numbers using TF-IDF and compared movies using cosine similarity. Movies with similar tags get recommended.

This is called content-based filtering. Apps like Netflix also use similar ideas, but with much more data.

## Tools used
Python, pandas

## How to run
```
pip install -r requirements.txt
python recommend.py
```

To try a specific movie:
```
python recommend.py "Inception"
```

Movie data is in `data/movies.csv` and the output is saved in `outputs/recommendations.txt`.

## What I learned
I learned how TF-IDF works, what cosine similarity means, and how recommendation systems suggest items based on similarity. Coding TF-IDF myself (without a ready-made library) helped me understand it better.

In future I want to add more movies and try recommendations based on user ratings.
