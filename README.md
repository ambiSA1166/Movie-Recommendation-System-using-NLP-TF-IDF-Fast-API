# 🎬 Movie Recommendation System
 
A content-based movie recommender built with TF-IDF and cosine similarity, served by a FastAPI backend with a Streamlit interface. Posters, search and movie details come from TMDB.

**👉 [Live API documentation](https://movie-recommendation-system-using-nlp-tf-ewle.onrender.com/docs)** (may take a while to wake up on first load)

**👉 [Live APP](https://movie-recommendation-system-using-nlp-tf-idf-fast-api-mwa6bg8e.streamlit.app/)** (may take a while to wake up on first load)


## Features
 
- Search movies by keyword
- Home feed: trending, popular, top rated, now playing and upcoming
- Movie details with poster, backdrop, genres and overview
- Similar movies from the TF-IDF model
- Genre-based recommendations from TMDB
 
## How it works
 
1. Each movie’s overview, genres and tagline are combined into one text field.
2. The text is lowercased, cleaned, stripped of stop words and lemmatized.
3. TF-IDF (unigrams and bigrams, up to 50,000 features) turns it into vectors.
4. Cosine similarity finds the closest movies.
 
The model covers about 45,000 movies.
 
## Tech stack
 
Python, pandas, scikit-learn, NLTK, FastAPI, Streamlit, TMDB API, Render
 
## Project structure
 
| File | Purpose |
|---|---|
| `TMDB_Movie.ipynb` | Data cleaning and model building |
| `main.py` | FastAPI backend |
| `app.py` | Streamlit frontend |
| `df.pkl`, `indices.pkl`, `tfidf.pkl`, `tfidf_matrix.pkl` | Saved data and model |
| `requirements.txt` | Dependencies |
 
## Run locally
 
```bash
git clone https://github.com/ambiSA1166/Movie-Recommendation-System-using-NLP-TF-IDF-Fast-API.git
cd Movie-Recommendation-System-using-NLP-TF-IDF-Fast-API
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
 
Create a `.env` file with your [TMDB API key](https://www.themoviedb.org/settings/api):
 
```
TMDB_API_KEY=your_key_here
```
 
Start the API:
 
```bash
uvicorn main:app --reload
```
 
In a second terminal, start the UI:
 
```bash
streamlit run app.py
```
 
`app.py` uses the hosted API by default. To use your local one, set `API_BASE = "http://127.0.0.1:8000"`.
 
## API endpoints
 
| Endpoint | Description |
|---|---|
| `GET /health` | Health check |
| `GET /home?category=popular` | Home feed |
| `GET /tmdb/search?query=batman` | Keyword search |
| `GET /movie/id/{tmdb_id}` | Movie details |
| `GET /movie/search?query=Jumanji` | Details and recommendations |
| `GET /recommend/tfidf?title=Jumanji` | TF-IDF recommendations |
| `GET /recommend/genre?tmdb_id=862` | Genre recommendations |
 
Interactive documentation is available at `/docs`.
 
## Future improvements
 
- Sentence embeddings in place of TF-IDF
- Re-ranking by rating and vote count
- Collaborative filtering
 
