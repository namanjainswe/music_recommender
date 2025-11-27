# music_recommender_streamlit.py
# Full updated Spotify-style Music Recommender
# - Left: search results table (multi-field search)
# - Right: selected song card + Spotify embed + recommendations + feature radar
# - No audio-range sliders
#
# Requirements:
# pip install streamlit pandas numpy scikit-learn plotly requests

import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.express as px
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

# -------------------- Configuration --------------------
AUDIO_FEATURES = [
    "danceability", "energy", "valence", "tempo",
    "acousticness", "speechiness", "loudness",
]

st.set_page_config(page_title="🎧 Music Recommender", layout="wide")

# -------------------- Utility & Caching --------------------
@st.cache_data
def load_csv(buf):
    """Load CSV from file-like object or path and lowercase column names."""
    df = pd.read_csv(buf, low_memory=False)
    df.columns = [c.lower() for c in df.columns]
    return df

@st.cache_data
def prepare_feature_matrix(df, features=AUDIO_FEATURES):
    """
    Build a scaled feature matrix from available audio features in df.
    Returns: (matrix, present_features)
    """
    present = [f for f in features if f in df.columns]
    if not present:
        return np.empty((len(df), 0)), []
    feat_df = df[present].apply(pd.to_numeric, errors="coerce")
    feat_df = feat_df.fillna(feat_df.median())
    scaler = MinMaxScaler()
    matrix = scaler.fit_transform(feat_df)
    return matrix, present

@st.cache_data(show_spinner=False)
def fetch_spotify_oembed_thumbnail(track_id):
    """
    Use Spotify oEmbed endpoint to get thumbnail for a track.
    Accepts raw id, spotify:uri, or full URL.
    Returns thumbnail URL or None.
    """
    if not isinstance(track_id, str) or not track_id.strip():
        return None
    tid = track_id.strip()
    # normalize uri/url to id
    if tid.startswith("spotify:"):
        tid = tid.split(":")[-1]
    if tid.startswith("http"):
        tid = tid.rstrip("/").split("/")[-1]
    oembed = f"https://open.spotify.com/oembed?url=https://open.spotify.com/track/{tid}"
    try:
        r = requests.get(oembed, timeout=4)
        if r.status_code == 200:
            j = r.json()
            return j.get("thumbnail_url")
    except Exception:
        return None
    return None

def get_spotify_embed_iframe(track_id, width=350, height=80):
    """Return HTML iframe string for Spotify embed of a track id/uri/url."""
    if not isinstance(track_id, str) or not track_id.strip():
        return ""
    tid = track_id.strip()
    if tid.startswith("spotify:"):
        tid = tid.split(":")[-1]
    if tid.startswith("http"):
        tid = tid.rstrip("/").split("/")[-1]
    return (
        f'<iframe src="https://open.spotify.com/embed/track/{tid}" '
        f'width="{width}" height="{height}" frameborder="0" allowtransparency="true" allow="encrypted-media"></iframe>'
    )

def detect_genre_column(df):
    """Return a plausible genre column name or None."""
    for cand in ["genre", "genres", "track_genre", "top_genre"]:
        if cand in df.columns:
            return cand
    for c in df.columns:
        if "genre" in c:
            return c
    return None

# -------------------- Styling --------------------
st.markdown(
    """
    <style>
    body { background-color: #000; color: #fff; }
    .spotify-card { background: linear-gradient(180deg,#071013, #061011); border-radius: 10px; padding: 12px; margin-bottom: 12px; }
    .spotify-small { color: #bdbdbd; font-size: 13px; }
    .spotify-green { color: #1DB954; font-weight: 700; }
    table.dataframe td, table.dataframe th { color: #fff; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🎧 Music Recommender App")
st.write("Upload your Spotify features CSV (must contain `track_id` column). Search across fields, select a seed, and get recommendations.")

# -------------------- Upload --------------------
uploaded = st.file_uploader("Upload CSV (Spotify dataset)", type=["csv"])
if uploaded is None:
    st.stop()

# load df
df = load_csv(uploaded)

# ensure lowercased columns already handled by load_csv
cols = df.columns.tolist()

# -------------------- Sanity checks --------------------
if "track_id" not in df.columns and "trackuri" not in df.columns and "id" not in df.columns:
    st.error("No track identifier found. Please include a column named `track_id`, `id`, or `trackuri` containing Spotify track IDs/URIs/URLs.")
    st.write("Columns found:", cols)
    st.stop()

# pick the best identifier column available
if "track_id" in df.columns:
    TRACK_ID_COL = "track_id"
elif "trackuri" in df.columns:
    TRACK_ID_COL = "trackuri"
elif "id" in df.columns:
    TRACK_ID_COL = "id"
else:
    TRACK_ID_COL = "track_id"  # fallback (will error earlier)

# prepare feature matrix (for recommendations)
feature_matrix, present_features = prepare_feature_matrix(df)

# -------------------- Sidebar: Filters & Search --------------------
st.sidebar.header("Filters & Search")

# Artist filter (if available)
if "artist_name" in df.columns:
    artists = sorted(df["artist_name"].dropna().unique().tolist())
    selected_artist = st.sidebar.selectbox("Artist (optional)", ["(all)"] + artists)
else:
    selected_artist = "(all)"

# Genre filter (auto-detect)
genre_col = detect_genre_column(df)
if genre_col:
    genres = sorted(df[genre_col].dropna().unique().tolist())
    selected_genre = st.sidebar.selectbox("Genre (optional)", ["(all)"] + genres)
else:
    selected_genre = "(all)"

st.sidebar.markdown("---")
st.sidebar.subheader("Search")
search_text = st.sidebar.text_input("Type to search (track, artist, genre, album, id)")

# determine which search columns exist and use them
search_cols_order = ["track_name", "artist_name", "genre", "album_name", TRACK_ID_COL]
search_cols = [c for c in search_cols_order if c in df.columns]

# apply filters first
filtered = df.copy()
if selected_artist != "(all)" and "artist_name" in df.columns:
    filtered = filtered[filtered["artist_name"] == selected_artist]
if selected_genre != "(all)" and genre_col:
    filtered = filtered[filtered[genre_col].astype(str).str.contains(selected_genre, case=False, na=False)]

# apply search across present search columns
if search_text and search_cols:
    mask = pd.Series(False, index=filtered.index)
    for c in search_cols:
        mask |= filtered[c].astype(str).str.contains(search_text, case=False, na=False)
    search_results = filtered[mask].copy()
else:
    search_results = filtered.copy()

# cap displayed results for performance
MAX_RESULTS_DISPLAY = 1000
search_results_display = search_results.head(MAX_RESULTS_DISPLAY)

# -------------------- Left + Right Layout --------------------
col_left, col_right = st.columns([1.6, 2.4])

with col_left:
    st.subheader("Search Results")
    # show a friendly subset of columns for the table
    display_cols = []
    for c in ["track_name", "artist_name", "album_name", genre_col, "popularity", "duration_ms", TRACK_ID_COL]:
        if c and c in search_results_display.columns:
            display_cols.append(c)
    if not display_cols:
        # fallback: show first 6 columns
        display_cols = list(search_results_display.columns[:6])
    st.dataframe(search_results_display[display_cols].reset_index(drop=True), use_container_width=True)

    st.markdown("**Select a song from results**")
    # Build mapping of label -> original index for selection
    selection_options = []
    selection_indices = []
    for i, row in search_results_display.iterrows():
        t = row.get("track_name") or row.get("title") or "Unknown Track"
        a = row.get("artist_name") or row.get("artist") or "Unknown Artist"
        lbl = f"{t} — {a} [{i}]"
        selection_options.append(lbl)
        selection_indices.append(i)

    if selection_options:
        sel_label = st.selectbox("Choose a track as seed", options=["(none)"] + selection_options)
        if sel_label != "(none)":
            # extract index from selection to find original index
            sel_pos = selection_options.index(sel_label)
            seed_idx = int(selection_indices[sel_pos])
        else:
            seed_idx = None
    else:
        st.info("No results to select.")
        seed_idx = None

with col_right:
    st.subheader("Selected Track & Recommendations")
    if seed_idx is None:
        st.info("Pick a seed track from the left table (or use search) to get recommendations.")
    else:
        # show selected track card
        seed_row = df.loc[seed_idx]
        title = seed_row.get("track_name") or seed_row.get("title") or "Unknown"
        artist = seed_row.get("artist_name") or seed_row.get("artist") or "Unknown"
        album = seed_row.get("album_name") if "album_name" in seed_row else None
        tid_val = seed_row.get(TRACK_ID_COL, "")

        st.markdown("<div class='spotify-card'>", unsafe_allow_html=True)
        # two columns inside card for thumbnail + details
        c1, c2 = st.columns([1, 3])
        with c1:
            thumb = fetch_spotify_oembed_thumbnail(str(tid_val))
            if thumb:
                st.image(thumb, width=140)
            else:
                st.markdown("<div style='width:140px;height:140px;background:#121212;border-radius:8px;display:flex;align-items:center;justify-content:center;color:#666'>No image</div>", unsafe_allow_html=True)
        with c2:
            st.markdown(f"### {title}")
            st.markdown(f"**{artist}**")
            if album:
                st.markdown(f"*Album:* {album}")
            if "popularity" in seed_row and pd.notna(seed_row.get("popularity")):
                try:
                    st.markdown(f"<span class='spotify-small'>Popularity: <span class='spotify-green'>{int(seed_row.get('popularity'))}</span></span>", unsafe_allow_html=True)
                except Exception:
                    pass
            # embed player under details
            iframe_html = get_spotify_embed_iframe(str(tid_val), width=320, height=80)
            if iframe_html:
                st.markdown(iframe_html, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # compute recommendations based on feature_matrix, if available
        if feature_matrix.size == 0:
            st.warning("No audio features available in this dataset; cannot compute feature-based recommendations.")
        else:
            # similarity across full dataset
            seed_vec = feature_matrix[seed_idx:seed_idx+1]
            sims = cosine_similarity(seed_vec, feature_matrix)[0]
            sims[seed_idx] = -1  # exclude self
            top_k = st.slider("How many recommendations to show", min_value=5, max_value=30, value=10) if "top_k_selected" not in st.session_state else st.session_state["top_k_selected"]
            # Using numpy argsort (descending)
            top_idx = np.argsort(sims)[::-1][:top_k]
            recs = df.iloc[top_idx].copy()
            recs["similarity"] = sims[top_idx]

            st.markdown("### Recommendations")
            # show compact list first
            cols_for_table = [c for c in ["track_name", "artist_name", "popularity", "duration_ms", "similarity"] if c in recs.columns]
            st.dataframe(recs[cols_for_table].reset_index(drop=True), use_container_width=True)

            st.markdown("### Recommendation Cards")
            # show large cards
            for _, r in recs.reset_index().iterrows():
                tid = r.get(TRACK_ID_COL) or ""
                title_r = r.get("track_name") or r.get("title") or "Unknown"
                artist_r = r.get("artist_name") or r.get("artist") or "Unknown"
                pop = r.get("popularity", None)
                sim_score = r.get("similarity", None)

                st.markdown("<div class='spotify-card'>", unsafe_allow_html=True)
                rc1, rc2 = st.columns([1, 4])
                with rc1:
                    thumb_u = fetch_spotify_oembed_thumbnail(str(tid))
                    if thumb_u:
                        st.image(thumb_u, width=100)
                    else:
                        st.markdown("<div style='width:100px;height:100px;background:#121212;border-radius:8px;display:flex;align-items:center;justify-content:center;color:#666'>No image</div>", unsafe_allow_html=True)
                with rc2:
                    st.markdown(f"#### {title_r}")
                    st.markdown(f"**{artist_r}**")
                    if pop is not None and not pd.isna(pop):
                        try:
                            st.markdown(f"<span class='spotify-small'>Popularity: <span class='spotify-green'>{int(pop)}</span></span>", unsafe_allow_html=True)
                        except Exception:
                            pass
                    if sim_score is not None:
                        st.markdown(f"<div class='spotify-small'>Similarity: {sim_score:.3f}</div>", unsafe_allow_html=True)
                    # small embed
                    iframe = get_spotify_embed_iframe(str(tid), width=300, height=80)
                    if iframe:
                        st.markdown(iframe, unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

        # Feature radar for seed
        if present_features:
            st.markdown("### Seed Track Feature Profile")
            vals = []
            for f in present_features:
                try:
                    vals.append(float(seed_row.get(f, np.nan)))
                except Exception:
                    vals.append(np.nan)
            radar_df = pd.DataFrame({"feature": present_features, "value": vals})
            fig = px.line_polar(radar_df, r="value", theta="feature", line_close=True)
            fig.update_traces(fill="toself")
            st.plotly_chart(fig, use_container_width=True)

# -------------------- Footer --------------------
st.markdown("---")
st.markdown("Notes: thumbnails and player embeds use Spotify public endpoints (oEmbed and embed). If a thumbnail or embed doesn't appear, the track ID may not be a valid Spotify track identifier.")
