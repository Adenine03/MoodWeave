"""Prepare user-disjoint Kaggle cohorts without fitting or scoring models."""

from __future__ import annotations

import json
import shutil
import tempfile
from hashlib import sha256
from pathlib import Path
from typing import Dict, Mapping, Optional, Set

import pandas as pd

from src.kaggle_cohort_utils import normalize_cohort_ids, read_shared_track_catalog


MIN_FINAL_SHARED_TRACKS = 4


def partition_users(
    kaggle_users: Set[str],
    existing_moodweave_users: Set[str],
    shared_tracks_by_user: Mapping[str, Set[str]],
) -> Dict[str, Set[str]]:
    """Partition new Kaggle users by their support in the shared catalog."""
    new_users = set(kaggle_users) - set(existing_moodweave_users)
    development = {
        user_id
        for user_id, tracks in shared_tracks_by_user.items()
        if user_id in new_users and len(tracks) == 3
    }
    final = {
        user_id
        for user_id, tracks in shared_tracks_by_user.items()
        if user_id in new_users and len(tracks) >= MIN_FINAL_SHARED_TRACKS
    }
    training = new_users - development - final

    cohorts = {
        "training": training,
        "development": development,
        "final": final,
    }
    cohort_names = list(cohorts)
    for index, first_name in enumerate(cohort_names):
        for second_name in cohort_names[index + 1 :]:
            overlap = cohorts[first_name] & cohorts[second_name]
            if overlap:
                raise AssertionError(
                    f"{first_name} and {second_name} cohorts overlap "
                    f"for {len(overlap)} users."
                )
    return cohorts


def assign_development_contexts(
    shared_tracks_by_user: Mapping[str, Set[str]],
    development_users: Set[str],
    seed: int = 42,
) -> pd.DataFrame:
    """Choose two context tracks and one target deterministically per dev user."""
    rows = []
    for user_id in sorted(development_users):
        tracks = shared_tracks_by_user.get(user_id, set())
        if len(tracks) != 3:
            raise ValueError(
                f"Development user {user_id!r} must have exactly three "
                "distinct shared-catalog tracks."
            )

        ranked_tracks = sorted(
            tracks,
            key=lambda track_id: sha256(
                f"{seed}\0{user_id}\0{track_id}".encode("utf-8")
            ).hexdigest(),
        )
        for track_id in ranked_tracks[:2]:
            rows.append(
                {"user_id": user_id, "spotify_id": track_id, "role": "context"}
            )
        rows.append(
            {"user_id": user_id, "spotify_id": ranked_tracks[2], "role": "target"}
        )

    assignments = pd.DataFrame(rows, columns=["user_id", "spotify_id", "role"])
    if not assignments.empty:
        assignments = assignments.sort_values(
            ["user_id", "role", "spotify_id"], kind="mergesort"
        ).reset_index(drop=True)
    return assignments


def _read_ids(path: Path, column: str) -> Set[str]:
    values = pd.read_csv(
        path, usecols=[column], dtype={column: "string"}
    )[column]
    values = normalize_cohort_ids(values)
    if values.isna().any() or values.eq("").any():
        raise ValueError(f"{path.name} contains missing or empty {column} values.")
    return set(values)


def _validate_existing_outputs(output_dir: Path, payloads: Mapping[str, bytes]) -> None:
    if not output_dir.exists():
        return
    if not output_dir.is_dir():
        raise FileExistsError(f"Expected output directory, found a file: {output_dir}")
    if any(not (output_dir / name).is_file() for name in payloads):
        raise FileExistsError(
            f"{output_dir} already exists but does not contain all expected "
            "development artifacts."
        )
    for name, content in payloads.items():
        if (output_dir / name).read_bytes() != content:
            raise FileExistsError(
                f"Existing cohort artifact differs: {output_dir / name}. "
                "Review the source data before creating a new lock."
            )


def _persist_outputs(output_dir: Path, payloads: Mapping[str, bytes]) -> None:
    _validate_existing_outputs(output_dir, payloads)
    if output_dir.exists():
        return

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=".kaggle-cohorts-", dir=str(output_dir.parent))
    )
    try:
        for name, content in payloads.items():
            (staging_dir / name).write_bytes(content)
        staging_dir.replace(output_dir)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)


def prepare_kaggle_cohorts(
    music_info_path: Path,
    listening_history_path: Path,
    moodweave_music_path: Path,
    moodweave_visible_path: Path,
    output_dir: Path,
    seed: int = 42,
    expected_candidate_count: Optional[int] = 589,
    expected_history_rows: Optional[int] = 9_711_301,
    expected_development_users: Optional[int] = 2_364,
    expected_final_users: Optional[int] = 511,
) -> Dict[str, object]:
    """Prepare development artifacts while excluding final users from training."""
    output_dir = Path(output_dir).resolve()

    track_to_spotify, candidate_ids, _ = read_shared_track_catalog(
        music_info_path, moodweave_music_path
    )
    if expected_candidate_count is not None and len(candidate_ids) != expected_candidate_count:
        raise ValueError(
            f"Expected {expected_candidate_count} shared candidates, found "
            f"{len(candidate_ids)}. Review the catalog before continuing."
        )

    existing_users = _read_ids(moodweave_visible_path, "user_id")
    kaggle_users: Set[str] = set()
    shared_tracks_by_user: Dict[str, Set[str]] = {}
    history_rows = 0
    unmapped_history_rows = 0

    for chunk in pd.read_csv(
        listening_history_path,
        usecols=["track_id", "user_id"],
        dtype={"track_id": "string", "user_id": "string"},
        encoding="utf-8-sig",
        chunksize=400_000,
    ):
        history_rows += len(chunk)
        for column in ["track_id", "user_id"]:
            chunk[column] = normalize_cohort_ids(chunk[column])
        if chunk[["track_id", "user_id"]].isna().any().any():
            raise ValueError("Listening history contains missing track or user IDs.")

        kaggle_users.update(chunk["user_id"].unique())
        spotify_ids = chunk["track_id"].map(track_to_spotify)
        unmapped_history_rows += int(spotify_ids.isna().sum())
        eligible_rows = (
            ~chunk["user_id"].isin(existing_users)
        ) & spotify_ids.isin(candidate_ids)
        selected = pd.DataFrame(
            {
                "user_id": chunk.loc[eligible_rows, "user_id"],
                "spotify_id": spotify_ids.loc[eligible_rows],
            }
        ).drop_duplicates()
        for user_id, spotify_id in selected.itertuples(index=False, name=None):
            shared_tracks_by_user.setdefault(user_id, set()).add(spotify_id)

    if unmapped_history_rows:
        raise ValueError(
            f"{unmapped_history_rows} listening-history rows have no unambiguous "
            "Music Info mapping."
        )
    if expected_history_rows is not None and history_rows != expected_history_rows:
        raise ValueError(
            f"Expected {expected_history_rows:,} history rows, found "
            f"{history_rows:,}. Review the source data before continuing."
        )

    cohorts = partition_users(kaggle_users, existing_users, shared_tracks_by_user)
    development_assignments = assign_development_contexts(
        shared_tracks_by_user, cohorts["development"], seed=seed
    )

    if (
        expected_development_users is not None
        and len(cohorts["development"]) != expected_development_users
    ):
        raise ValueError(
            f"Expected {expected_development_users:,} development users, found "
            f"{len(cohorts['development']):,}. Review the source data before "
            "creating a lock."
        )
    if (
        expected_final_users is not None
        and len(cohorts["final"]) != expected_final_users
    ):
        raise ValueError(
            f"Expected {expected_final_users:,} final users, found "
            f"{len(cohorts['final']):,}. Review the source data before creating "
            "a lock."
        )

    new_users = kaggle_users - existing_users
    zero_shared_training_users = (
        cohorts["training"] - set(shared_tracks_by_user)
    )
    manifest = {
        "seed": seed,
        "candidate_catalog_size": len(candidate_ids),
        "kaggle_history_rows": history_rows,
        "kaggle_user_count": len(kaggle_users),
        "existing_moodweave_user_count": len(existing_users),
        "kaggle_users_overlapping_moodweave": len(kaggle_users & existing_users),
        "new_kaggle_user_count": len(new_users),
        "training_user_count": len(cohorts["training"]),
        "training_users_without_shared_catalog_history": len(
            zero_shared_training_users
        ),
        "development_user_count": len(cohorts["development"]),
        "development_context_tracks_per_user": 2,
        "development_targets_per_user": 1,
        "development_assignment_rows": len(development_assignments),
        "final_user_count": len(cohorts["final"]),
        "final_users_have_target_assignments": False,
        "training_development_overlap": 0,
        "training_final_overlap": 0,
        "development_final_overlap": 0,
        "existing_users_development_overlap": len(
            existing_users & cohorts["development"]
        ),
        "existing_users_final_overlap": len(existing_users & cohorts["final"]),
        "unmapped_history_rows": unmapped_history_rows,
        "models_trained": False,
        "final_cohort_scored": False,
    }

    payloads = {
        "training_user_ids.csv": pd.DataFrame(
            {"user_id": sorted(cohorts["training"])}
        ).to_csv(index=False).encode("utf-8"),
        "development_assignments.csv": development_assignments.to_csv(
            index=False
        ).encode("utf-8"),
        "manifest.json": (
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
    }
    _validate_existing_outputs(output_dir, payloads)
    _persist_outputs(output_dir, payloads)
    return manifest
