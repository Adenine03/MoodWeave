"""Shared identifier and catalog handling for Kaggle cohort selection."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Set, Tuple

import pandas as pd


def normalize_cohort_ids(values: pd.Series) -> pd.Series:
    """Strip cohort identifiers and mark empty values as missing."""
    normalized = values.astype("string").str.strip()
    return normalized.mask(normalized.eq(""), pd.NA)


def read_shared_track_catalog(
    music_info_path: Path,
    moodweave_music_path: Path,
) -> Tuple[Dict[str, str], Set[str], int]:
    """Read the Kaggle track mapping and derive the shared Spotify catalog."""
    music_info = pd.read_csv(
        music_info_path,
        usecols=["track_id", "spotify_id"],
        dtype={"track_id": "string", "spotify_id": "string"},
        encoding="utf-8-sig",
    )
    for column in ["track_id", "spotify_id"]:
        music_info[column] = normalize_cohort_ids(music_info[column])
    if music_info[["track_id", "spotify_id"]].isna().any().any():
        raise ValueError("Music Info contains missing track or Spotify IDs.")

    mapping_counts = music_info.groupby("track_id")["spotify_id"].nunique()
    if mapping_counts.gt(1).any():
        raise ValueError(
            "A Kaggle track ID maps to multiple Spotify IDs; "
            "resolve the mapping before evaluation."
        )
    track_to_spotify = (
        music_info.drop_duplicates("track_id")
        .set_index("track_id")["spotify_id"]
        .to_dict()
    )

    moodweave_music = pd.read_csv(
        moodweave_music_path,
        usecols=["spotify_id"],
        dtype={"spotify_id": "string"},
        encoding="utf-8-sig",
    )
    moodweave_music_ids = normalize_cohort_ids(moodweave_music["spotify_id"])
    if moodweave_music_ids.isna().any():
        raise ValueError("MoodWeave catalog contains missing Spotify IDs.")

    shared_ids = set(track_to_spotify.values()) & set(moodweave_music_ids)
    return track_to_spotify, shared_ids, len(music_info)
