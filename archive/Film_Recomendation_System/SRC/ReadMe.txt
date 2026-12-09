MOVIE RECOMMENDATION SYSTEM
===========================

Overview
--------
A content-based movie recommendation system built in Python using the TMDB
5000 Movies and Credits datasets. The model uses natural language processing,
Bag of Words vectorisation and cosine similarity to rank related movies.

How it works
------------
1. Load and merge movie and credits datasets using Pandas.
2. Remove missing values and duplicate rows, and reset row indices.
3. Extract movie overviews, genres, keywords, top three cast members and directors.
4. Combine these features into tags, lowercase the text and apply Porter stemming.
5. Use CountVectorizer to create word-frequency vectors with up to 5,000 features,
   excluding English stop words.
6. Calculate pairwise cosine similarity between movie vectors.
7. Rank movies by similarity and display the five closest recommendations.

Cosine similarity = (A dot B) / (||A|| * ||B||)
For non-negative, nonzero word-count vectors, scores range from 0 to 1.
A higher score indicates greater similarity in the selected features, not a
probability that a user will enjoy the movie.

Technologies
------------
Python, Pandas, NLTK, Scikit-learn, Jupyter Notebook, pathlib and ast.

Repository structure
--------------------
MovieRecommendationSystem/
  README.txt
  archive/
    Film_Recomendation_System/
      Data/
        tmdb_5000_movies.csv
        tmdb_5000_credits.csv
      SRC/
        MovieRecommendationModel.ipynb

Installation and usage
----------------------
From the repository root, create a virtual environment:

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install pandas nltk scikit-learn jupyterlab
    cd archive/Film_Recomendation_System/SRC
    jupyter lab MovieRecommendationModel.ipynb

Ensure both CSV files are present in the Data directory. Run the notebook cells
in order, then call:

    recommend("Avatar")

Implementation notes
--------------------
In the reviewed notebook, the feature-extraction assignments must be moved
outside the director() function so that they execute. Restart the kernel and
run all cells after correcting this. The reviewed notebook prints movie titles;
use print(f"{Movies.iloc[i].title} - {score:.4f}") to display scores as well.
The complete pipeline has not been independently execution-tested in this review.

Limitations and future improvements
-----------------------------------
- Bag of Words does not capture semantic meaning or word order.
- Recommendations are based on movie content, not individual user preferences.
- The full pairwise similarity matrix requires quadratic memory.
- Exact title matching does not handle missing titles or ambiguous duplicates.
- Explicitly exclude the query movie rather than assuming it is ranked first.
- Future work: TF-IDF, semantic embeddings, on-demand similarity, and evaluation
  using relevance judgements or user interaction data.