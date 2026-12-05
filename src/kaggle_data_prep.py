"""Build separate Kaggle training and development datasets."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import pandas as pd

from src.kaggle_cohort_utils import normalize_cohort_ids


AUDIO_FEATURES = [
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "time_signature",
]
NUMERIC_METADATA = AUDIO_FEATURES + ["year", "duration_ms"]
TEXT_METADATA = ["name", "artist", "tags", "genre"]
CATALOG_COLUMNS = ["spotify_id"] + TEXT_METADATA + NUMERIC_METADATA
TRAINING_COLUMNS = ["user_id", "spotify_id", "play_count", "source"]


def _read_ids(path: Path, column: str, *, require_unique: bool = True) -> Set[str]:
    values = pd.read_csv(
        path, usecols=[column], dtype={column: "string"}
    )[column]
    values = normalize_cohort_ids(values)
    if values.isna().any() or values.eq("").any():
        raise ValueError(f"{path.name} contains missing or empty {column} values.")
    if require_unique and values.duplicated().any():
        raise ValueError(f"{path.name} contains duplicate {column} values.")
    return set(values)


def _clean_text(values: pd.Series) -> pd.Series:
    cleaned = values.astype("string").str.strip()
    missing = cleaned.isna() | cleaned.str.lower().isin(
        ["", "nan", "none", "null", "n/a"]
    )
    return cleaned.mask(missing, pd.NA)


def build_kaggle_catalog(
    music_info_path: Path,
) -> Tuple[pd.DataFrame, Dict[str, str], int]:
    """Canonicalize Kaggle metadata by Spotify ID and preserve track mapping."""
    columns = ["track_id", "spotify_id"] + TEXT_METADATA + NUMERIC_METADATA
    music_info = pd.read_csv(
        music_info_path,
        usecols=columns,
        dtype={"track_id": "string", "spotify_id": "string"},
        encoding="utf-8-sig",
    )
    for column in ["track_id", "spotify_id"]:
        music_info[column] = normalize_cohort_ids(music_info[column])
    if music_info[["track_id", "spotify_id"]].isna().any().any():
        raise ValueError("Music Info contains missing track or Spotify IDs.")

    for column in TEXT_METADATA:
        music_info[column] = _clean_text(music_info[column])
    for column in NUMERIC_METADATA:
        music_info[column] = pd.to_numeric(music_info[column], errors="coerce")

    track_mapping_counts = music_info.groupby("track_id")["spotify_id"].nunique()
    ambiguous_track_ids = set(track_mapping_counts[track_mapping_counts > 1].index)
    if ambiguous_track_ids:
        raise ValueError(
            f"{len(ambiguous_track_ids)} Kaggle track IDs map to multiple "
            "Spotify IDs."
        )
    track_to_spotify = (
        music_info.drop_duplicates("track_id")
        .set_index("track_id")["spotify_id"]
        .to_dict()
    )

    records = []
    ordered = music_info.sort_values(
        ["spotify_id", "track_id"], kind="mergesort"
    )
    for spotify_id, group in ordered.groupby("spotify_id", sort=False):
        record = {"spotify_id": spotify_id}
        for column in NUMERIC_METADATA:
            if group[column].nunique(dropna=False) > 1:
                raise ValueError(
                    f"Conflicting {column} values for Spotify ID {spotify_id!r}."
                )
            record[column] = group[column].iloc[0]
        for column in ["name", "artist"]:
            nonmissing = group[column].dropna()
            record[column] = nonmissing.iloc[0] if not nonmissing.empty else pd.NA

        tags = {
            token.strip().casefold()
            for value in group["tags"].dropna()
            for token in value.split(",")
            if token.strip()
        }
        genres = set(group["genre"].dropna().astype(str).str.strip())
        record["tags"] = ", ".join(sorted(tags)) if tags else pd.NA
        record["genre"] = (
            " | ".join(sorted(genres, key=str.casefold)) if genres else pd.NA
        )
        records.append(record)

    catalog = pd.DataFrame.from_records(records, columns=CATALOG_COLUMNS)
    if catalog["spotify_id"].duplicated().any():
        raise AssertionError("Canonical catalog contains duplicate Spotify IDs.")
    alias_rows = len(music_info) - len(catalog)
    return catalog, track_to_spotify, alias_rows


def _append_csv(path: Path, frame: pd.DataFrame) -> None:
    if frame.empty:
        return
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def prepare_kaggle_datasets(
    music_info_path: Path,
    listening_history_path: Path,
    moodweave_music_path: Path,
    moodweave_visible_path: Path,
    cohort_dir: Path,
    output_dir: Path,
    expected_candidate_count: Optional[int] = 589,
    expected_training_kaggle_rows: Optional[int] = 6_212_708,
    expected_legacy_rows: Optional[int] = 110_953,
) -> Dict[str, object]:
    """Build training data and separate dev context/target files.

    Only the prepared training IDs and development assignments are loaded.
    Final-cohort IDs are neither read from a lock file nor exported.
    """
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(
            f"{output_dir} already exists. Review its manifest before rebuilding."
        )

    cohort_dir = Path(cohort_dir)
    training_users = _read_ids(cohort_dir / "training_user_ids.csv", "user_id")
    assignments = pd.read_csv(
        cohort_dir / "development_assignments.csv",
        dtype={"user_id": "string", "spotify_id": "string", "role": "string"},
    )
    cohort_manifest = json.loads(
        (cohort_dir / "manifest.json").read_text(encoding="utf-8")
    )
    required_assignments = {"user_id", "spotify_id", "role"}
    if not required_assignments.issubset(assignments.columns):
        raise ValueError("Development assignments have an unexpected schema.")
    for column in ["user_id", "spotify_id"]:
        assignments[column] = normalize_cohort_ids(assignments[column])
    assignments["role"] = _clean_text(assignments["role"])
    if assignments[list(required_assignments)].isna().any().any():
        raise ValueError("Development assignments contain missing values.")
    if assignments.duplicated(["user_id", "spotify_id"]).any():
        raise ValueError("Development assignments contain duplicate user-track rows.")
    if not set(assignments["role"]).issubset({"context", "target"}):
        raise ValueError("Development assignments contain an unknown role.")

    role_counts = assignments.groupby(["user_id", "role"]).size().unstack(fill_value=0)
    if (
        "context" not in role_counts
        or "target" not in role_counts
        or not role_counts["context"].eq(2).all()
        or not role_counts["target"].eq(1).all()
    ):
        raise ValueError("Each development user must have two contexts and one target.")
    development_users = set(assignments["user_id"])
    if training_users & development_users:
        raise ValueError("Training and development user IDs overlap.")
    if len(training_users) != cohort_manifest.get("training_user_count"):
        raise ValueError("Training ID count does not match the cohort manifest.")
    if len(development_users) != cohort_manifest.get("development_user_count"):
        raise ValueError("Development ID count does not match the cohort manifest.")
    for overlap_key in [
        "training_development_overlap",
        "training_final_overlap",
        "development_final_overlap",
    ]:
        if cohort_manifest.get(overlap_key) != 0:
            raise ValueError(f"Cohort manifest reports nonzero {overlap_key}.")

    visible = pd.read_csv(
        moodweave_visible_path,
        usecols=["user_id", "spotify_id", "play_count"],
        dtype={"user_id": "string", "spotify_id": "string"},
    )
    visible["user_id"] = normalize_cohort_ids(visible["user_id"])
    visible["spotify_id"] = normalize_cohort_ids(visible["spotify_id"])
    if visible[["user_id", "spotify_id"]].isna().any().any():
        raise ValueError("MoodWeave visible history contains missing IDs.")
    existing_users = set(visible["user_id"])
    if existing_users & training_users or existing_users & development_users:
        raise ValueError("A MoodWeave user appears in a new Kaggle cohort.")

    catalog, track_to_spotify, alias_rows = build_kaggle_catalog(music_info_path)
    catalog_ids = set(catalog["spotify_id"])
    moodweave_catalog_ids = _read_ids(
        moodweave_music_path, "spotify_id", require_unique=False
    )
    candidate_ids = catalog_ids & moodweave_catalog_ids
    if expected_candidate_count is not None and len(candidate_ids) != expected_candidate_count:
        raise ValueError(
            f"Expected {expected_candidate_count} shared candidates, found "
            f"{len(candidate_ids)}."
        )
    candidate_catalog = catalog[catalog["spotify_id"].isin(candidate_ids)].copy()
    if candidate_catalog[AUDIO_FEATURES].isna().any().any():
        raise ValueError("A shared evaluation candidate is missing an audio feature.")

    role_by_pair = {
        (row.user_id, row.spotify_id): row.role
        for row in assignments.itertuples(index=False)
    }
    found_development_pairs = set()
    development_context_play_counts: Dict[Tuple[str, str], float] = {}
    kaggle_training_rows = 0
    history_rows_scanned = 0
    kaggle_training_users_seen: Set[str] = set()
    kaggle_training_tracks_seen: Set[str] = set()

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=".kaggle-datasets-", dir=str(output_dir.parent))
    )
    try:
        catalog.to_csv(staging_dir / "kaggle_catalog_features.csv", index=False)
        candidate_catalog.to_csv(
            staging_dir / "shared_candidate_catalog.csv", index=False
        )

        eligible_users = training_users | development_users
        training_path = staging_dir / "training_interactions.csv"
        for chunk in pd.read_csv(
            listening_history_path,
            usecols=["track_id", "user_id", "playcount"],
            dtype={"track_id": "string", "user_id": "string"},
            encoding="utf-8-sig",
            chunksize=400_000,
        ):
            history_rows_scanned += len(chunk)
            chunk["user_id"] = normalize_cohort_ids(chunk["user_id"])
            active = chunk[chunk["user_id"].isin(eligible_users)].copy()
            if active.empty:
                continue
            active["track_id"] = normalize_cohort_ids(active["track_id"])
            if active["track_id"].isna().any():
                raise ValueError("Eligible Kaggle history has missing track IDs.")
            active["spotify_id"] = active["track_id"].map(track_to_spotify)
            if active["spotify_id"].isna().any():
                raise ValueError("Eligible Kaggle history has unmapped track IDs.")
            active["play_count"] = pd.to_numeric(
                active["playcount"], errors="coerce"
            )
            if active["play_count"].isna().any() or (active["play_count"] <= 0).any():
                raise ValueError("Eligible Kaggle playcounts must be positive numbers.")

            training_mask = active["user_id"].isin(training_users)
            training_rows = active.loc[
                training_mask, ["user_id", "spotify_id", "play_count"]
            ].copy()
            if not training_rows.empty:
                training_rows["source"] = "kaggle"
                training_rows = training_rows[TRAINING_COLUMNS]
                _append_csv(training_path, training_rows)
                kaggle_training_rows += len(training_rows)
                kaggle_training_users_seen.update(training_rows["user_id"].unique())
                kaggle_training_tracks_seen.update(training_rows["spotify_id"].unique())

            development_rows = active.loc[
                ~training_mask, ["user_id", "spotify_id", "play_count"]
            ]
            for user_id, spotify_id, play_count in development_rows.itertuples(
                index=False, name=None
            ):
                pair = (user_id, spotify_id)
                role = role_by_pair.get(pair)
                if role is None:
                    continue
                found_development_pairs.add(pair)
                if role == "context":
                    development_context_play_counts[pair] = (
                        development_context_play_counts.get(pair, 0)
                        + play_count
                    )

        if kaggle_training_rows == 0:
            raise ValueError("No Kaggle training interactions matched training IDs.")
        if expected_training_kaggle_rows is not None and (
            kaggle_training_rows != expected_training_kaggle_rows
        ):
            raise ValueError(
                f"Expected {expected_training_kaggle_rows:,} Kaggle training rows, "
                f"found {kaggle_training_rows:,}."
            )
        if found_development_pairs != set(role_by_pair):
            missing = len(set(role_by_pair) - found_development_pairs)
            raise ValueError(
                f"{missing} development assignments have no matching history row."
            )
        if kaggle_training_users_seen & development_users:
            raise AssertionError("Development user history entered training output.")

        visible["play_count"] = pd.to_numeric(
            visible["play_count"], errors="coerce"
        )
        if visible["play_count"].isna().any() or (visible["play_count"] <= 0).any():
            raise ValueError("MoodWeave visible play counts must be positive numbers.")
        visible_pairs = (
            visible.groupby(["user_id", "spotify_id"], as_index=False)
            .agg(play_count=("play_count", "sum"))
        )
        legacy_pairs = visible_pairs[
            visible_pairs["spotify_id"].isin(catalog_ids)
        ].copy()
        legacy_pairs["source"] = "moodweave_visible"
        legacy_pairs = legacy_pairs[TRAINING_COLUMNS]
        if set(legacy_pairs["user_id"]) & (
            training_users | development_users
        ):
            raise ValueError("Legacy interactions overlap a new Kaggle cohort.")
        _append_csv(training_path, legacy_pairs)

        context_rows = [
            {
                "user_id": user_id,
                "spotify_id": spotify_id,
                "play_count": play_count,
            }
            for (user_id, spotify_id), play_count
            in sorted(development_context_play_counts.items())
        ]
        context_frame = pd.DataFrame(
            context_rows, columns=["user_id", "spotify_id", "play_count"]
        )
        target_frame = assignments.loc[
            assignments["role"].eq("target"), ["user_id", "spotify_id"]
        ].sort_values(["user_id", "spotify_id"], kind="mergesort")
        context_frame.to_csv(staging_dir / "development_context.csv", index=False)
        target_frame.to_csv(staging_dir / "development_targets.csv", index=False)

        if len(context_frame) != 2 * len(development_users):
            raise ValueError("Development context output has an unexpected row count.")
        if len(target_frame) != len(development_users):
            raise ValueError("Development target output has an unexpected row count.")
        context_pair_set = set(
            zip(context_frame["user_id"], context_frame["spotify_id"])
        )
        target_pair_set = set(
            zip(target_frame["user_id"], target_frame["spotify_id"])
        )
        if context_pair_set & target_pair_set:
            raise AssertionError("A development target appears in context history.")
        if (
            expected_legacy_rows is not None
            and len(legacy_pairs) != expected_legacy_rows
        ):
            raise ValueError(
                f"Expected {expected_legacy_rows:,} mapped legacy pairs, "
                f"found {len(legacy_pairs):,}."
            )

        metadata_missing_counts = {
            column: int(catalog[column].isna().sum())
            for column in TEXT_METADATA + NUMERIC_METADATA
        }
        manifest = {
            "catalog_items": len(catalog),
            "candidate_items": len(candidate_catalog),
            "music_info_alias_rows_collapsed": alias_rows,
            "history_rows_scanned": history_rows_scanned,
            "kaggle_training_rows": kaggle_training_rows,
            "kaggle_training_users_with_interactions": len(
                kaggle_training_users_seen
            ),
            "kaggle_training_tracks_with_interactions": len(
                kaggle_training_tracks_seen
            ),
            "legacy_training_pairs": len(legacy_pairs),
            "legacy_training_users": int(legacy_pairs["user_id"].nunique()),
            "training_interaction_rows_total": (
                kaggle_training_rows + len(legacy_pairs)
            ),
            "development_context_rows": len(context_frame),
            "development_target_rows": len(target_frame),
            "audio_feature_missing_counts": {
                column: metadata_missing_counts[column] for column in AUDIO_FEATURES
            },
            "text_feature_missing_counts": {
                column: metadata_missing_counts[column]
                for column in TEXT_METADATA
            },
            "models_trained": False,
            "final_cohort_scored": False,
        }
        (staging_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staging_dir.replace(output_dir)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

    return manifest
