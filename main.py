import asyncio
import os
import pickle
from contextlib import asynccontextmanager
from typing import Optional, List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()
TMDB_API_KEY = os.getenv("TMDB_API_KEY")

TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMG_500 = "https://image.tmdb.org/t/p/w500"

if not TMDB_API_KEY:
    raise RuntimeError("TMDB_API_KEY missing. Put it in .env as TMDB_API_KEY=xxxx")

# PICKLE GLOBALS
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DF_PATH = os.path.join(BASE_DIR, "df.pkl")
INDICES_PATH = os.path.join(BASE_DIR, "indices.pkl")
TFIDF_MATRIX_PATH = os.path.join(BASE_DIR, "tfidf_matrix.pkl")
TFIDF_PATH = os.path.join(BASE_DIR, "tfidf.pkl")

df: Optional[pd.DataFrame] = None
indices_obj: Any = None
tfidf_matrix: Any = None
tfidf_obj: Any = None

TITLE_TO_IDX: Optional[Dict[str, int]] = None


# STARTUP: LOAD PICKLES
def load_pickles():
    global df, indices_obj, tfidf_matrix, tfidf_obj, TITLE_TO_IDX

    with open(DF_PATH, "rb") as f:
        df = pickle.load(f)

    with open(INDICES_PATH, "rb") as f:
        indices_obj = pickle.load(f)

    # usually a scipy sparse matrix
    with open(TFIDF_MATRIX_PATH, "rb") as f:
        tfidf_matrix = pickle.load(f)

    # vectorizer (optional, not used directly here)
    with open(TFIDF_PATH, "rb") as f:
        tfidf_obj = pickle.load(f)

    TITLE_TO_IDX = build_title_to_idx_map(indices_obj)

    if df is None or "title" not in df.columns:
        raise RuntimeError("df.pkl must contain a DataFrame with a 'title' column")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_pickles()
    yield


# FASTAPI APP
app = FastAPI(title="Movie Recommender API", version="1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for local streamlit
    allow_credentials=False,  # credentials must not be combined with "*"
    allow_methods=["*"],
    allow_headers=["*"],
)


# MODELS
class TMDBMovieCard(BaseModel):
    tmdb_id: int
    title: str
    poster_url: Optional[str] = None
    release_date: Optional[str] = None
    vote_average: Optional[float] = None


class TMDBMovieDetails(BaseModel):
    tmdb_id: int
    title: str
    overview: Optional[str] = None
    release_date: Optional[str] = None
    poster_url: Optional[str] = None
    backdrop_url: Optional[str] = None
    genres: List[dict] = []


class TFIDFRecItem(BaseModel):
    title: str
    score: float
    tmdb: Optional[TMDBMovieCard] = None


class SearchBundleResponse(BaseModel):
    query: str
    movie_details: TMDBMovieDetails
    tfidf_recommendations: List[TFIDFRecItem]
    genre_recommendations: List[TMDBMovieCard]


# UTILS
def _norm_title(t: str) -> str:
    return str(t).strip().lower()


def make_img_url(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    return f"{TMDB_IMG_500}{path}"


async def tmdb_get(path: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Safe TMDB GET:
    - Network errors -> 502
    - TMDB 404 -> 404
    - Other TMDB API errors -> 502 with detail
    """
    q = dict(params)
    q["api_key"] = TMDB_API_KEY

    try:
        async with httpx.AsyncClient(timeout=20) as client:
            r = await client.get(f"{TMDB_BASE}{path}", params=q)
    except httpx.RequestError as e:
        # only the error type: the full message could expose the URL and API key
        raise HTTPException(
            status_code=502, detail=f"TMDB request error: {type(e).__name__}"
        )

    if r.status_code == 404:
        raise HTTPException(status_code=404, detail="Not found on TMDB")
    if r.status_code != 200:
        raise HTTPException(
            status_code=502, detail=f"TMDB error {r.status_code}: {r.text}"
        )

    return r.json()


def to_card(m: dict, fallback_title: str = "") -> TMDBMovieCard:
    return TMDBMovieCard(
        tmdb_id=int(m["id"]),
        title=m.get("title") or m.get("name") or fallback_title,
        poster_url=make_img_url(m.get("poster_path")),
        release_date=m.get("release_date"),
        vote_average=m.get("vote_average"),
    )


def tmdb_cards_from_results(
    results: List[dict], limit: int = 20
) -> List[TMDBMovieCard]:
    return [to_card(m) for m in (results or [])[:limit]]


async def tmdb_movie_details(movie_id: int) -> TMDBMovieDetails:
    data = await tmdb_get(f"/movie/{movie_id}", {"language": "en-US"})
    return TMDBMovieDetails(
        tmdb_id=int(data["id"]),
        title=data.get("title") or "",
        overview=data.get("overview"),
        release_date=data.get("release_date"),
        poster_url=make_img_url(data.get("poster_path")),
        backdrop_url=make_img_url(data.get("backdrop_path")),
        genres=data.get("genres", []) or [],
    )


async def tmdb_search_movies(query: str, page: int = 1) -> Dict[str, Any]:
    """Raw TMDB response for keyword search (multiple results)."""
    return await tmdb_get(
        "/search/movie",
        {
            "query": query,
            "include_adult": "false",
            "language": "en-US",
            "page": page,
        },
    )


async def tmdb_search_first(query: str) -> Optional[dict]:
    data = await tmdb_search_movies(query=query, page=1)
    results = data.get("results", [])
    return results[0] if results else None


async def genre_cards(
    details: TMDBMovieDetails, limit: int
) -> List[TMDBMovieCard]:
    """Popular movies from the first genre, excluding the movie itself."""
    if not details.genres:
        return []

    discover = await tmdb_get(
        "/discover/movie",
        {
            "with_genres": details.genres[0]["id"],
            "include_adult": "false",
            "language": "en-US",
            "sort_by": "popularity.desc",
            "page": 1,
        },
    )
    # filter before slicing so the limit is still filled
    results = [
        m for m in discover.get("results", []) if m["id"] != details.tmdb_id
    ]
    return tmdb_cards_from_results(results, limit=limit)


# TF-IDF HELPERS
def build_title_to_idx_map(indices: Any) -> Dict[str, int]:
    """indices.pkl can be a dict or a pandas Series (index=title, value=index)."""
    try:
        return {_norm_title(k): int(v) for k, v in indices.items()}
    except AttributeError:
        raise RuntimeError(
            "indices.pkl must be dict or pandas Series-like (with .items())"
        )


def get_local_idx_by_title(title: str) -> int:
    if TITLE_TO_IDX is None:
        raise HTTPException(status_code=500, detail="TF-IDF index map not initialized")
    key = _norm_title(title)
    if key in TITLE_TO_IDX:
        return TITLE_TO_IDX[key]
    raise HTTPException(
        status_code=404, detail=f"Title not found in local dataset: '{title}'"
    )


def tfidf_recommend_titles(
    query_title: str, top_n: int = 10
) -> List[Tuple[str, float]]:
    """Returns (title, score) pairs using cosine similarity on the TF-IDF matrix."""
    if df is None or tfidf_matrix is None:
        raise HTTPException(status_code=500, detail="TF-IDF resources not loaded")

    idx = get_local_idx_by_title(query_title)

    # rows are L2-normalized by TfidfVectorizer's default, so dot product = cosine
    qv = tfidf_matrix[idx]
    scores = (tfidf_matrix @ qv.T).toarray().ravel()
    order = np.argsort(-scores)

    out: List[Tuple[str, float]] = []
    for i in order:
        i = int(i)
        if i == idx or i >= len(df):
            continue
        out.append((str(df.iloc[i]["title"]), float(scores[i])))
        if len(out) >= top_n:
            break
    return out


async def attach_tmdb_card_by_title(title: str) -> Optional[TMDBMovieCard]:
    """Fetch a poster card for a local title. Returns None on any failure."""
    try:
        m = await tmdb_search_first(title)
        return to_card(m, fallback_title=title) if m else None
    except Exception:
        return None


# ROUTES
@app.get("/health")
def health():
    return {"status": "ok"}


# HOME FEED (TMDB)
@app.get("/home", response_model=List[TMDBMovieCard])
async def home(
    category: str = Query("popular"),
    limit: int = Query(24, ge=1, le=50),
):
    """
    category: trending, popular, top_rated, upcoming, now_playing
    """
    if category == "trending":
        path = "/trending/movie/day"
    elif category in {"popular", "top_rated", "upcoming", "now_playing"}:
        path = f"/movie/{category}"
    else:
        raise HTTPException(status_code=400, detail="Invalid category")

    # TMDB returns 20 per page, so fetch more pages for larger limits
    results: List[dict] = []
    for page in range(1, (limit - 1) // 20 + 2):
        data = await tmdb_get(path, {"language": "en-US", "page": page})
        results.extend(data.get("results", []))

    unique = list({m["id"]: m for m in results}.values())
    return tmdb_cards_from_results(unique, limit=limit)


# TMDB KEYWORD SEARCH (MULTIPLE RESULTS)
@app.get("/tmdb/search")
async def tmdb_search(
    query: str = Query(..., min_length=1),
    page: int = Query(1, ge=1, le=10),
):
    """Returns the raw TMDB shape with a 'results' list."""
    return await tmdb_search_movies(query=query, page=page)


# MOVIE DETAILS
@app.get("/movie/id/{tmdb_id}", response_model=TMDBMovieDetails)
async def movie_details_route(tmdb_id: int):
    return await tmdb_movie_details(tmdb_id)


# GENRE RECOMMENDATIONS
@app.get("/recommend/genre", response_model=List[TMDBMovieCard])
async def recommend_genre(
    tmdb_id: int = Query(...),
    limit: int = Query(18, ge=1, le=50),
):
    details = await tmdb_movie_details(tmdb_id)
    return await genre_cards(details, limit)


# TF-IDF ONLY (debug/useful)
@app.get("/recommend/tfidf")
def recommend_tfidf(
    title: str = Query(..., min_length=1),
    top_n: int = Query(10, ge=1, le=50),
):
    recs = tfidf_recommend_titles(title, top_n=top_n)
    return [{"title": t, "score": s} for t, s in recs]


# BUNDLE: details + TF-IDF recs + genre recs
@app.get("/movie/search", response_model=SearchBundleResponse)
async def search_bundle(
    query: str = Query(..., min_length=1),
    tfidf_top_n: int = Query(12, ge=1, le=30),
    genre_limit: int = Query(12, ge=1, le=30),
):
    """Uses the best TMDB match. For multiple matches, use /tmdb/search."""
    best = await tmdb_search_first(query)
    if not best:
        raise HTTPException(
            status_code=404, detail=f"No TMDB movie found for query: {query}"
        )

    details = await tmdb_movie_details(int(best["id"]))

    # try the TMDB title first, then the user's query
    recs: List[Tuple[str, float]] = []
    for candidate in (details.title, query):
        try:
            recs = tfidf_recommend_titles(candidate, top_n=tfidf_top_n)
            break
        except HTTPException:
            continue

    # fetch posters concurrently
    cards = await asyncio.gather(*(attach_tmdb_card_by_title(t) for t, _ in recs))
    tfidf_items = [
        TFIDFRecItem(title=t, score=s, tmdb=c) for (t, s), c in zip(recs, cards)
    ]

    return SearchBundleResponse(
        query=query,
        movie_details=details,
        tfidf_recommendations=tfidf_items,
        genre_recommendations=await genre_cards(details, genre_limit),
    )