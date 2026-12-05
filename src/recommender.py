import numpy as np
import pandas as pd


def build_history_tables(history_pairs, item_metadata):
    history = history_pairs.merge(
        item_metadata, on="spotify_id", how="inner", validate="many_to_one"
    )

    users = history.groupby("user_id").agg(
        valence_sum=("valence", "sum"),
        arousal_sum=("arousal", "sum"),
        user_unique_songs=("spotify_id", "nunique"),
        user_total_plays=("play_count", "sum"),
    ).reset_index()

    genres = history.groupby(["user_id", "genre"], as_index=False).agg(
        user_genre_plays=("play_count", "sum")
    )
    artists = history.groupby(["user_id", "msd_artist_id"], as_index=False).agg(
        user_artist_plays=("play_count", "sum")
    )
    targets = history[
        ["user_id", "spotify_id", "play_count"]
    ].rename(columns={"play_count": "target_play_count"})

    return {
        "users": users,
        "genres": genres,
        "artists": artists,
        "targets": targets,
    }


def build_feature_rows(candidate_pairs, history_tables, item_metadata):
    rows = candidate_pairs[["user_id", "spotify_id"]].copy()
    rows["_row_order"] = np.arange(len(rows))

    rows = rows.merge(
        item_metadata, on="spotify_id", how="inner", validate="many_to_one"
    )
    rows = rows.merge(
        history_tables["users"], on="user_id", how="left", validate="many_to_one"
    )
    rows = rows.merge(
        history_tables["genres"],
        on=["user_id", "genre"],
        how="left",
        validate="many_to_one",
    )
    rows = rows.merge(
        history_tables["artists"],
        on=["user_id", "msd_artist_id"],
        how="left",
        validate="many_to_one",
    )
    rows = rows.merge(
        history_tables["targets"],
        on=["user_id", "spotify_id"],
        how="left",
        validate="many_to_one",
    )

    target_in_history = rows["target_play_count"].notna()
    target_plays = rows["target_play_count"].fillna(0)

    rows["user_unique_songs"] = (
        rows["user_unique_songs"].fillna(0) - target_in_history.astype(int)
    )
    rows["valence_sum"] = rows["valence_sum"].fillna(0) - np.where(
        target_in_history, rows["valence"], 0
    )
    rows["arousal_sum"] = rows["arousal_sum"].fillna(0) - np.where(
        target_in_history, rows["arousal"], 0
    )
    rows["user_total_plays"] = rows["user_total_plays"].fillna(0) - target_plays

    profile_songs = rows["user_unique_songs"].clip(lower=1)
    rows["user_avg_valence"] = rows["valence_sum"] / profile_songs
    rows["user_avg_arousal"] = rows["arousal_sum"] / profile_songs

    rows["user_genre_plays"] = rows["user_genre_plays"].fillna(0) - target_plays
    rows["user_artist_plays"] = rows["user_artist_plays"].fillna(0) - target_plays
    profile_plays = rows["user_total_plays"].clip(lower=1)
    rows["user_genre_share"] = rows["user_genre_plays"] / profile_plays
    rows["user_artist_share"] = rows["user_artist_plays"] / profile_plays

    rows["genre"] = rows["genre"].fillna("unknown")
    return rows.sort_values("_row_order").drop(columns="_row_order")


def recommend_for_mood(
    user_id,
    model,
    feature_columns,
    history_pairs,
    item_metadata,
    unseen_music_ids,
    target_valence,
    target_arousal,
    k=10,
    mood_weight=0.30,
):
    if not 0 <= target_valence <= 1 or not 0 <= target_arousal <= 1:
        raise ValueError("Valence and arousal targets must be between 0 and 1.")
    if not 0 <= mood_weight <= 1:
        raise ValueError("mood_weight must be between 0 and 1.")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")

    user_history = history_pairs[history_pairs["user_id"] == user_id]
    if user_history.empty:
        raise ValueError(f"No known history for user {user_id!r}.")

    seen_ids = set(user_history["spotify_id"])
    candidate_ids = np.setdiff1d(unseen_music_ids, np.asarray(list(seen_ids)))
    if len(candidate_ids) == 0:
        raise ValueError("No unseen catalog songs are available for this user.")

    history_tables = build_history_tables(user_history, item_metadata)
    candidate_pairs = pd.DataFrame({
        "user_id": user_id,
        "spotify_id": candidate_ids,
    })
    features = build_feature_rows(candidate_pairs, history_tables, item_metadata)

    if len(features) != len(candidate_pairs):
        raise ValueError("Some candidates could not be matched to item metadata.")

    scores = model.predict_proba(features[feature_columns])[:, 1]
    recommendations = features.copy()
    recommendations["score"] = scores

    score_range = scores.max() - scores.min()
    if score_range == 0:
        recommendations["model_score_scaled"] = 0.5
    else:
        recommendations["model_score_scaled"] = (scores - scores.min()) / score_range

    valence_delta = recommendations["valence"].to_numpy() - target_valence
    arousal_delta = recommendations["arousal"].to_numpy() - target_arousal
    distance = np.sqrt(valence_delta**2 + arousal_delta**2) / np.sqrt(2)
    recommendations["mood_similarity"] = 1 - distance

    recommendations["combined_score"] = (
        (1 - mood_weight) * recommendations["model_score_scaled"]
        + mood_weight * recommendations["mood_similarity"]
    )
    recommendations["spotify_url"] = (
        "https://open.spotify.com/track/"
        + recommendations["spotify_id"].astype(str)
    )

    return recommendations.sort_values(
        ["combined_score", "score"], ascending=False, kind="mergesort"
    ).head(k).reset_index(drop=True)