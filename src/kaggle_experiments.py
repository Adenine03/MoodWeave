"""Compare staged Kaggle recommender experiments on the fixed dev cohort."""

from __future__ import annotations

import hashlib
import hmac
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from src.kaggle_data_prep import AUDIO_FEATURES
from src.recommender import (
    build_feature_rows as build_frozen_feature_rows,
    build_history_tables as build_frozen_history_tables,
)


ITEM_NUMERIC_FEATURES = AUDIO_FEATURES + ["year", "duration_ms"]
PROFILE_FEATURES = (
    [f"user_avg_{feature}" for feature in AUDIO_FEATURES]
    + [f"user_absdiff_{feature}" for feature in AUDIO_FEATURES]
)
BASE_HISTORY_FEATURES = ["artist_play_share", "genre_play_share"]
INTERACTION_FEATURES = [
    "log_artist_plays",
    "log_artist_tracks",
    "log_genre_plays",
    "log_genre_tracks",
    "log_item_popularity",
    "log_user_total_plays",
    "log_user_unique_tracks",
    "has_user_history",
]

E1_FEATURES = ITEM_NUMERIC_FEATURES + BASE_HISTORY_FEATURES
E2_FEATURES = E1_FEATURES + PROFILE_FEATURES
E3_FEATURES = E2_FEATURES + INTERACTION_FEATURES
EXPERIMENT_FEATURES = {
    "E1 Audio features": E1_FEATURES,
    "E2 + User preferences": E2_FEATURES,
    "E3 + Interaction features": E3_FEATURES,
}
AVAILABLE_EXPERIMENTS = list(EXPERIMENT_FEATURES) + ["E4 + LightGBM"]
BASELINE_NAMES = [
    "B0 Global popularity",
    "B1 Personalized artist/genre",
    "B2 Deterministic random",
]

POSITIVE_SAMPLE_CAP = 100_000
NEGATIVES_PER_POSITIVE = 1
TRAIN_SEED = 42
EVALUATION_K = 10
DEVELOPMENT_BATCH_USERS = 64
CONTEXT3_PROTOCOL_VERSION = "moodweave-context3-v1"
CONTEXT3_INTEGRITY_VERSION = "moodweave-context3-integrity-v1"
CONTEXT3_INTEGRITY_FILENAME = "integrity_manifest.json"
CONTEXT3_FINAL_INTEGRITY_VERSION = "moodweave-context3-final-integrity-v2"
CONTEXT3_FINAL_INTEGRITY_FILENAME = "final_integrity_manifest_v2.json"
CONTEXT3_INTEGRITY_ARTIFACTS = (
    "cohorts/manifest.json",
    "cohorts/training_user_ids.csv",
    "cohorts/training_episode_user_ids.csv",
    "cohorts/development_user_ids.csv",
    "cohorts/development_assignments.csv",
    "datasets/manifest.json",
    "datasets/shared_candidate_catalog.csv",
    "datasets/kaggle_catalog_features.csv",
    "datasets/training_context.csv",
    "datasets/training_targets.csv",
    "datasets/training_examples.csv",
    "datasets/training_item_popularity.csv",
    "datasets/development_context.csv",
    "datasets/development_targets.csv",
)
CONTEXT3_FINAL_INTEGRITY_ARTIFACTS = (
    *CONTEXT3_INTEGRITY_ARTIFACTS,
    "datasets/training_interactions.csv",
)
CONTEXT3_FINAL_RUNTIME_INPUTS = (
    "music_info_catalog",
    "listening_history",
    "moodweave_visible_users",
    "moodweave_music_catalog",
)
CONTEXT3_RUNTIME_INPUTS = (
    "frozen_model_bundle",
    "moodweave_music_catalog",
)


def _clean_text(values: pd.Series) -> pd.Series:
    cleaned = values.astype("string").str.strip()
    missing = cleaned.isna() | cleaned.str.lower().isin(
        ["", "nan", "none", "null", "n/a"]
    )
    return cleaned.mask(missing, pd.NA)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _context3_root(datasets_dir: Path) -> Path:
    datasets_dir = Path(datasets_dir).resolve()
    if datasets_dir.name != "datasets" or datasets_dir.parent.name != "context3_v1":
        raise ValueError("The integrity manifest requires the context3_v1 datasets directory.")
    return datasets_dir.parent


def _candidate_catalog_sha256(candidate_ids: Sequence[str]) -> str:
    return hashlib.sha256(
        ("\n".join(sorted(candidate_ids)) + "\n").encode("utf-8")
    ).hexdigest()


def _read_and_validate_context3_manifests(root: Path) -> Tuple[Dict[str, object], str]:
    dataset_manifest = json.loads(
        (root / "datasets" / "manifest.json").read_text(encoding="utf-8")
    )
    cohort_manifest = json.loads(
        (root / "cohorts" / "manifest.json").read_text(encoding="utf-8")
    )
    if not isinstance(dataset_manifest, dict) or not isinstance(cohort_manifest, dict):
        raise ValueError("The context3_v1 manifests must be JSON objects.")
    if (
        dataset_manifest.get("protocol_version") != CONTEXT3_PROTOCOL_VERSION
        or cohort_manifest.get("protocol_version") != CONTEXT3_PROTOCOL_VERSION
    ):
        raise ValueError("The context3_v1 manifest protocol is invalid.")

    candidate_frame = pd.read_csv(
        root / "datasets" / "shared_candidate_catalog.csv",
        usecols=["spotify_id"],
        dtype={"spotify_id": "string"},
    )
    candidate_ids = _clean_text(candidate_frame["spotify_id"])
    if (
        candidate_ids.isna().any()
        or candidate_ids.duplicated().any()
        or len(candidate_ids) != 589
    ):
        raise ValueError("The context3_v1 candidate catalog is invalid.")
    candidate_digest = _candidate_catalog_sha256(candidate_ids.tolist())
    if (
        dataset_manifest.get("candidate_catalog_size") != 589
        or cohort_manifest.get("candidate_catalog_size") != 589
        or dataset_manifest.get("candidate_catalog_sha256") != candidate_digest
        or cohort_manifest.get("candidate_catalog_sha256") != candidate_digest
    ):
        raise ValueError("The context3_v1 catalog manifests do not match the catalog.")

    shared_keys = (
        "protocol_version",
        "seed",
        "candidate_catalog_size",
        "candidate_catalog_sha256",
        "training_user_count",
        "training_episode_user_count",
        "training_positive_pairs",
        "development_user_count",
        "development_positive_pairs",
        "final_user_count",
        "final_membership_read",
        "training_development_overlap",
        "training_final_overlap",
        "development_final_overlap",
    )
    if any(dataset_manifest.get(key) != cohort_manifest.get(key) for key in shared_keys):
        raise ValueError("The context3_v1 cohort and dataset manifests disagree.")
    if (
        dataset_manifest.get("development_users_in_training_aggregates") is not False
        or dataset_manifest.get("final_membership_read") is not False
        or any(
            int(cohort_manifest.get(key, -1)) != 0
            for key in (
                "training_development_overlap",
                "training_final_overlap",
                "development_final_overlap",
            )
        )
    ):
        raise ValueError("The context3_v1 manifests do not confirm cohort isolation.")
    return dataset_manifest, candidate_digest


def _validate_final_integrity_scope(
    integrity_manifest_filename: str,
    integrity_manifest_version: str,
    artifact_names: Optional[Sequence[str]],
    runtime_input_paths: Optional[Mapping[str, Path]],
) -> None:
    is_final_schema = (
        integrity_manifest_filename == CONTEXT3_FINAL_INTEGRITY_FILENAME
        or integrity_manifest_version == CONTEXT3_FINAL_INTEGRITY_VERSION
    )
    if not is_final_schema:
        return
    if (
        integrity_manifest_filename != CONTEXT3_FINAL_INTEGRITY_FILENAME
        or integrity_manifest_version != CONTEXT3_FINAL_INTEGRITY_VERSION
        or tuple(artifact_names or ()) != CONTEXT3_FINAL_INTEGRITY_ARTIFACTS
        or runtime_input_paths is None
        or set(runtime_input_paths) != set(CONTEXT3_FINAL_RUNTIME_INPUTS)
    ):
        raise ValueError("The final integrity schema requires complete non-lock inputs.")


def initialize_context3_integrity_manifest(
    datasets_dir: Path,
    moodweave_music_path: Optional[Path] = None,
    frozen_model_path: Optional[Path] = None,
    *,
    integrity_manifest_filename: str = CONTEXT3_INTEGRITY_FILENAME,
    integrity_manifest_version: str = CONTEXT3_INTEGRITY_VERSION,
    artifact_names: Optional[Sequence[str]] = None,
    runtime_input_paths: Optional[Mapping[str, Path]] = None,
) -> str:
    """Create a write-once SHA-256 sidecar; comparison never creates it implicitly."""
    _validate_final_integrity_scope(
        integrity_manifest_filename,
        integrity_manifest_version,
        artifact_names,
        runtime_input_paths,
    )
    root = _context3_root(datasets_dir)
    if Path(integrity_manifest_filename).name != integrity_manifest_filename:
        raise ValueError("The integrity manifest filename must be a basename.")
    sidecar_path = root / integrity_manifest_filename
    if sidecar_path.exists():
        raise FileExistsError("The context3_v1 integrity sidecar already exists.")
    dataset_manifest, candidate_digest = _read_and_validate_context3_manifests(root)

    required_artifacts = tuple(
        CONTEXT3_INTEGRITY_ARTIFACTS
        if artifact_names is None
        else artifact_names
    )
    artifact_hashes = {}
    for relative_name in required_artifacts:
        artifact_path = root.joinpath(*relative_name.split("/"))
        if not artifact_path.is_file():
            raise FileNotFoundError("A required context3_v1 integrity artifact is missing.")
        artifact_hashes[relative_name] = _sha256_file(artifact_path)

    if runtime_input_paths is None:
        if moodweave_music_path is None or frozen_model_path is None:
            raise ValueError("All required context3_v1 runtime inputs must be supplied.")
        runtime_paths = {
            "frozen_model_bundle": Path(frozen_model_path),
            "moodweave_music_catalog": Path(moodweave_music_path),
        }
    else:
        runtime_paths = {
            name: Path(path) for name, path in runtime_input_paths.items()
        }
    if not runtime_paths:
        raise ValueError("The integrity runtime inputs must have unique names.")
    runtime_hashes = {}
    for logical_name, runtime_path in runtime_paths.items():
        if not runtime_path.is_file():
            raise FileNotFoundError("A required context3_v1 runtime input is missing.")
        runtime_hashes[logical_name] = _sha256_file(runtime_path)

    integrity_manifest = {
        "integrity_manifest_version": integrity_manifest_version,
        "protocol_version": dataset_manifest["protocol_version"],
        "candidate_catalog_sha256": candidate_digest,
        "artifacts": artifact_hashes,
        "runtime_inputs": runtime_hashes,
    }
    manifest_bytes = (
        json.dumps(integrity_manifest, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    try:
        with sidecar_path.open("xb") as destination:
            destination.write(manifest_bytes)
            destination.flush()
    except FileExistsError:
        raise FileExistsError("The context3_v1 integrity sidecar already exists.")
    return hashlib.sha256(manifest_bytes).hexdigest()


def initialize_context3_final_integrity_manifest(
    datasets_dir: Path,
    runtime_input_paths: Mapping[str, Path],
) -> str:
    """Explicitly create a write-once final-input sidecar outside the runner."""
    if set(runtime_input_paths) != set(CONTEXT3_FINAL_RUNTIME_INPUTS):
        raise ValueError("The final integrity runtime inputs are incomplete.")
    return initialize_context3_integrity_manifest(
        datasets_dir,
        integrity_manifest_filename=CONTEXT3_FINAL_INTEGRITY_FILENAME,
        integrity_manifest_version=CONTEXT3_FINAL_INTEGRITY_VERSION,
        artifact_names=CONTEXT3_FINAL_INTEGRITY_ARTIFACTS,
        runtime_input_paths=runtime_input_paths,
    )


def verify_context3_integrity(
    datasets_dir: Path,
    moodweave_music_path: Optional[Path] = None,
    frozen_model_path: Optional[Path] = None,
    *,
    integrity_manifest_filename: str = CONTEXT3_INTEGRITY_FILENAME,
    integrity_manifest_version: str = CONTEXT3_INTEGRITY_VERSION,
    artifact_names: Optional[Sequence[str]] = None,
    runtime_input_paths: Optional[Mapping[str, Path]] = None,
) -> str:
    """Verify every prepared/runtime input and return the sidecar's SHA-256."""
    _validate_final_integrity_scope(
        integrity_manifest_filename,
        integrity_manifest_version,
        artifact_names,
        runtime_input_paths,
    )
    root = _context3_root(datasets_dir)
    if Path(integrity_manifest_filename).name != integrity_manifest_filename:
        raise ValueError("The integrity manifest filename must be a basename.")
    sidecar_path = root / integrity_manifest_filename
    if not sidecar_path.is_file():
        raise FileNotFoundError("The required context3_v1 integrity sidecar is missing.")
    sidecar_bytes = sidecar_path.read_bytes()
    integrity_manifest = json.loads(sidecar_bytes.decode("utf-8"))
    if not isinstance(integrity_manifest, dict):
        raise ValueError("The context3_v1 integrity sidecar is invalid.")
    if (
        integrity_manifest.get("integrity_manifest_version")
        != integrity_manifest_version
        or integrity_manifest.get("protocol_version") != CONTEXT3_PROTOCOL_VERSION
    ):
        raise ValueError("The context3_v1 integrity sidecar has an unsupported version.")

    required_artifacts = tuple(
        CONTEXT3_INTEGRITY_ARTIFACTS
        if artifact_names is None
        else artifact_names
    )
    if runtime_input_paths is None:
        if moodweave_music_path is None or frozen_model_path is None:
            raise ValueError("All required context3_v1 runtime inputs must be supplied.")
        runtime_paths = {
            "frozen_model_bundle": Path(frozen_model_path),
            "moodweave_music_catalog": Path(moodweave_music_path),
        }
    else:
        runtime_paths = {
            name: Path(path) for name, path in runtime_input_paths.items()
        }
    artifact_hashes = integrity_manifest.get("artifacts")
    runtime_hashes = integrity_manifest.get("runtime_inputs")
    if (
        not isinstance(artifact_hashes, dict)
        or set(artifact_hashes) != set(required_artifacts)
        or not isinstance(runtime_hashes, dict)
        or set(runtime_hashes) != set(runtime_paths)
    ):
        raise ValueError("The context3_v1 integrity sidecar is incomplete.")

    for relative_name, expected_digest in artifact_hashes.items():
        if (
            not isinstance(expected_digest, str)
            or len(expected_digest) != 64
            or any(character not in "0123456789abcdef" for character in expected_digest)
        ):
            raise ValueError("The context3_v1 integrity sidecar contains an invalid digest.")
        artifact_path = root.joinpath(*relative_name.split("/"))
        if not artifact_path.is_file() or not hmac.compare_digest(
            _sha256_file(artifact_path), expected_digest
        ):
            raise ValueError("A protected context3_v1 artifact failed integrity verification.")

    for logical_name, runtime_path in runtime_paths.items():
        expected_digest = runtime_hashes[logical_name]
        if (
            not isinstance(expected_digest, str)
            or len(expected_digest) != 64
            or any(character not in "0123456789abcdef" for character in expected_digest)
            or not runtime_path.is_file()
            or not hmac.compare_digest(_sha256_file(runtime_path), expected_digest)
        ):
            raise ValueError("A protected context3_v1 runtime input failed integrity verification.")

    dataset_manifest, candidate_digest = _read_and_validate_context3_manifests(root)
    if (
        integrity_manifest.get("candidate_catalog_sha256") != candidate_digest
        or dataset_manifest.get("protocol_version")
        != integrity_manifest.get("protocol_version")
    ):
        raise ValueError("The context3_v1 integrity sidecar does not match its catalog.")
    return hashlib.sha256(sidecar_bytes).hexdigest()


def _read_catalog(path: Path) -> pd.DataFrame:
    catalog = pd.read_csv(
        path,
        dtype={"spotify_id": "string"},
        encoding="utf-8-sig",
    )
    required = {"spotify_id", "artist", "genre", *ITEM_NUMERIC_FEATURES}
    if not required.issubset(catalog.columns):
        missing = sorted(required - set(catalog.columns))
        raise ValueError(f"Kaggle catalog is missing columns: {missing}")
    catalog["spotify_id"] = _clean_text(catalog["spotify_id"])
    if catalog["spotify_id"].isna().any():
        raise ValueError("Kaggle catalog contains missing Spotify IDs.")
    if catalog["spotify_id"].duplicated().any():
        raise ValueError("Kaggle catalog must contain one row per Spotify ID.")
    for column in ["artist", "genre"]:
        catalog[column] = _clean_text(catalog[column])
    for column in ITEM_NUMERIC_FEATURES:
        catalog[column] = pd.to_numeric(catalog[column], errors="coerce")
    return catalog.sort_values("spotify_id", kind="mergesort").reset_index(drop=True)


def _read_frozen_metadata(path: Path, candidate_ids: Sequence[str]) -> pd.DataFrame:
    metadata = pd.read_csv(
        path,
        usecols=["spotify_id", "genre", "valence", "arousal", "msd_artist_id"],
        dtype={"spotify_id": "string", "msd_artist_id": "string"},
        encoding="utf-8-sig",
    )
    metadata["spotify_id"] = _clean_text(metadata["spotify_id"])
    metadata = metadata[metadata["spotify_id"].isin(candidate_ids)].copy()
    if metadata["spotify_id"].isna().any():
        raise ValueError("MoodWeave metadata contains missing Spotify IDs.")
    for column in ["genre", "msd_artist_id"]:
        metadata[column] = _clean_text(metadata[column])
    for column in ["valence", "arousal"]:
        metadata[column] = pd.to_numeric(metadata[column], errors="coerce")

    for column in ["genre", "valence", "arousal", "msd_artist_id"]:
        conflicts = metadata.groupby("spotify_id")[column].nunique(dropna=False)
        if conflicts.gt(1).any():
            raise ValueError(
                f"MoodWeave metadata has conflicting {column} values for shared candidates."
            )
    metadata = metadata.drop_duplicates("spotify_id", keep="first")
    if set(metadata["spotify_id"]) != set(candidate_ids):
        raise ValueError("Some shared candidates lack MoodWeave metadata for E0.")
    return metadata.reset_index(drop=True)


def prepare_training_sample(
    training_interactions: pd.DataFrame,
    catalog_ids: Sequence[str],
    positive_cap: int = POSITIVE_SAMPLE_CAP,
    negatives_per_positive: int = NEGATIVES_PER_POSITIVE,
    seed: int = TRAIN_SEED,
) -> Dict[str, object]:
    """Sample positive pairs and unseen pseudo-negatives from training users only."""
    required = {"user_id", "spotify_id", "play_count"}
    if not required.issubset(training_interactions.columns):
        raise ValueError("Training interactions have an unexpected schema.")
    if positive_cap < 1 or negatives_per_positive < 1:
        raise ValueError("Sample cap and negative ratio must be positive integers.")
    if training_interactions.empty:
        raise ValueError("Training interactions are empty.")

    training = training_interactions[["user_id", "spotify_id", "play_count"]].copy()
    training["user_id"] = _clean_text(training["user_id"])
    training["spotify_id"] = _clean_text(training["spotify_id"])
    training["play_count"] = pd.to_numeric(training["play_count"], errors="coerce")
    if training[["user_id", "spotify_id"]].isna().any().any():
        raise ValueError("Training interactions contain missing IDs.")
    if training["play_count"].isna().any() or training["play_count"].le(0).any():
        raise ValueError("Training play counts must be positive numbers.")

    catalog_ids = np.asarray(sorted(set(catalog_ids)), dtype=object)
    if len(catalog_ids) < 2:
        raise ValueError("At least two catalog items are required for negatives.")
    item_code_by_id = {spotify_id: code for code, spotify_id in enumerate(catalog_ids)}

    training["user_id"] = training["user_id"].astype("category")
    training["spotify_id"] = training["spotify_id"].astype("category")
    user_categories = training["user_id"].cat.categories
    user_codes = training["user_id"].cat.codes.to_numpy(dtype=np.int64)
    spotify_categories = training["spotify_id"].cat.categories
    category_item_codes = np.fromiter(
        (item_code_by_id.get(str(spotify_id), -1) for spotify_id in spotify_categories),
        dtype=np.int64,
        count=len(spotify_categories),
    )
    item_codes = category_item_codes[
        training["spotify_id"].cat.codes.to_numpy(dtype=np.int64)
    ]
    if (item_codes < 0).any():
        raise ValueError("A training interaction is outside the Kaggle catalog.")

    pair_codes = user_codes * len(catalog_ids) + item_codes
    known_pair_codes = np.unique(pair_codes)
    rng = np.random.default_rng(seed)
    sampled_indices = rng.choice(
        len(training), size=min(positive_cap, len(training)), replace=False
    )
    sampled_pair_codes = pair_codes[sampled_indices]
    _, first_positions = np.unique(sampled_pair_codes, return_index=True)
    sampled_indices = sampled_indices[np.sort(first_positions)]
    sampled_user_codes = user_codes[sampled_indices]
    sampled_item_codes = item_codes[sampled_indices]
    selected_user_codes = np.unique(sampled_user_codes)

    selected_history_mask = np.isin(user_codes, selected_user_codes)
    selected_history = training.loc[
        selected_history_mask, ["user_id", "spotify_id", "play_count"]
    ]
    history_pairs = (
        selected_history.groupby(
            ["user_id", "spotify_id"], observed=True, as_index=False
        )
        .agg(play_count=("play_count", "sum"))
        .astype({"user_id": "string", "spotify_id": "string"})
    )
    positive_pairs = pd.DataFrame(
        {
            "user_id": user_categories.take(sampled_user_codes).astype("string"),
            "spotify_id": catalog_ids[sampled_item_codes],
        }
    ).merge(
        history_pairs,
        on=["user_id", "spotify_id"],
        how="left",
        validate="one_to_one",
    )
    if positive_pairs["play_count"].isna().any():
        raise AssertionError("A sampled positive is missing from training history.")
    positive_pairs = positive_pairs.rename(
        columns={"play_count": "target_play_count"}
    )

    negative_user_codes = np.repeat(sampled_user_codes, negatives_per_positive)
    negative_item_codes = rng.integers(
        0, len(catalog_ids), size=len(negative_user_codes), dtype=np.int64
    )
    for _ in range(100):
        negative_pair_codes = (
            negative_user_codes * len(catalog_ids) + negative_item_codes
        )
        known_positions = np.searchsorted(known_pair_codes, negative_pair_codes)
        within_catalog = known_positions < len(known_pair_codes)
        seen = np.zeros(len(negative_pair_codes), dtype=bool)
        seen[within_catalog] = (
            known_pair_codes[known_positions[within_catalog]]
            == negative_pair_codes[within_catalog]
        )
        _, first_negative_positions = np.unique(
            negative_pair_codes, return_index=True
        )
        duplicate = np.ones(len(negative_pair_codes), dtype=bool)
        duplicate[first_negative_positions] = False
        invalid = seen | duplicate
        if not invalid.any():
            break
        negative_item_codes[invalid] = rng.integers(
            0, len(catalog_ids), size=int(invalid.sum()), dtype=np.int64
        )
    else:
        raise ValueError("Could not sample unique unseen pseudo-negative pairs.")

    negative_pairs = pd.DataFrame(
        {
            "user_id": user_categories.take(negative_user_codes).astype("string"),
            "spotify_id": catalog_ids[negative_item_codes],
            "target_play_count": 0.0,
        }
    )
    positive_pairs["label"] = 1
    negative_pairs["label"] = 0
    examples = pd.concat([positive_pairs, negative_pairs], ignore_index=True)
    if examples["label"].nunique() != 2:
        raise ValueError("Training sample must contain positives and negatives.")
    if examples.duplicated(["user_id", "spotify_id"]).any():
        raise AssertionError("Training examples contain duplicate user-item pairs.")

    return {
        "history_pairs": history_pairs,
        "training_examples": examples,
        "positive_rows": len(positive_pairs),
        "negative_rows": len(negative_pairs),
        "training_users": int(history_pairs["user_id"].nunique()),
    }


def build_history_tables(
    history_pairs: pd.DataFrame, catalog: pd.DataFrame
) -> Dict[str, pd.DataFrame]:
    """Aggregate user profiles and artist/genre interactions from allowed history."""
    history = history_pairs[["user_id", "spotify_id", "play_count"]].copy()
    history["user_id"] = _clean_text(history["user_id"])
    history["spotify_id"] = _clean_text(history["spotify_id"])
    history["play_count"] = pd.to_numeric(history["play_count"], errors="coerce")
    if history[["user_id", "spotify_id"]].isna().any().any():
        raise ValueError("History contains missing user or Spotify IDs.")
    if history["play_count"].isna().any() or history["play_count"].le(0).any():
        raise ValueError("History play counts must be positive numbers.")
    if history.duplicated(["user_id", "spotify_id"]).any():
        history = (
            history.groupby(["user_id", "spotify_id"], as_index=False, sort=False)
            .agg(play_count=("play_count", "sum"))
        )

    item_columns = ["spotify_id", "artist", "genre"] + ITEM_NUMERIC_FEATURES
    enriched = history.merge(
        catalog[item_columns],
        on="spotify_id",
        how="left",
        validate="many_to_one",
    )
    if enriched["artist"].isna().all() or enriched[ITEM_NUMERIC_FEATURES].isna().all().all():
        raise ValueError("History could not be matched to usable catalog metadata.")
    for feature in AUDIO_FEATURES:
        enriched[f"_weighted_{feature}"] = (
            enriched[feature].fillna(0) * enriched["play_count"]
        )
        enriched[f"_weight_{feature}"] = (
            enriched[feature].notna().astype(float) * enriched["play_count"]
        )

    user_aggregations = {
        "user_total_plays": ("play_count", "sum"),
        "user_unique_tracks": ("spotify_id", "nunique"),
    }
    for feature in AUDIO_FEATURES:
        user_aggregations[f"audio_sum_{feature}"] = (
            f"_weighted_{feature}",
            "sum",
        )
        user_aggregations[f"audio_weight_{feature}"] = (
            f"_weight_{feature}",
            "sum",
        )
    users = enriched.groupby("user_id", as_index=False).agg(**user_aggregations)

    artist_history = (
        enriched.dropna(subset=["artist"])
        .groupby(["user_id", "artist"], as_index=False)
        .agg(
            artist_plays=("play_count", "sum"),
            artist_tracks=("spotify_id", "nunique"),
        )
    )
    genre_history = (
        enriched.dropna(subset=["genre"])
        .groupby(["user_id", "genre"], as_index=False)
        .agg(
            genre_plays=("play_count", "sum"),
            genre_tracks=("spotify_id", "nunique"),
        )
    )
    return {
        "users": users,
        "artists": artist_history,
        "genres": genre_history,
    }


def build_feature_rows(
    pairs: pd.DataFrame,
    history_tables: Mapping[str, pd.DataFrame],
    catalog: pd.DataFrame,
    item_popularity: pd.DataFrame,
) -> pd.DataFrame:
    """Build E1-E3 numeric features, removing positive targets from user history."""
    frame = pairs[["user_id", "spotify_id"]].copy()
    frame["user_id"] = _clean_text(frame["user_id"])
    frame["spotify_id"] = _clean_text(frame["spotify_id"])
    if "target_play_count" in pairs:
        frame["target_play_count"] = pd.to_numeric(
            pairs["target_play_count"], errors="coerce"
        ).fillna(0)
    else:
        frame["target_play_count"] = 0.0
    if "history_target_play_count" in pairs:
        frame["history_target_play_count"] = pd.to_numeric(
            pairs["history_target_play_count"], errors="coerce"
        ).fillna(0)
    else:
        frame["history_target_play_count"] = frame["target_play_count"]
    if frame[["user_id", "spotify_id"]].isna().any().any():
        raise ValueError("Feature pairs contain missing user or Spotify IDs.")

    item_columns = ["spotify_id", "artist", "genre"] + ITEM_NUMERIC_FEATURES
    frame["_row_order"] = np.arange(len(frame))
    frame = frame.merge(
        catalog[item_columns],
        on="spotify_id",
        how="left",
        validate="many_to_one",
    )
    if frame["artist"].isna().all() and frame["genre"].isna().all():
        raise ValueError("Feature pairs could not be matched to catalog metadata.")
    frame = frame.merge(
        history_tables["users"], on="user_id", how="left", validate="many_to_one"
    )

    target_plays = frame["target_play_count"].clip(lower=0)
    history_target_plays = frame["history_target_play_count"].clip(lower=0)
    profile_total_plays = frame["user_total_plays"].fillna(0)
    frame["user_total_plays_after_target"] = (
        profile_total_plays - history_target_plays
    ).clip(lower=0)
    frame["user_unique_tracks_after_target"] = (
        frame["user_unique_tracks"].fillna(0)
        - history_target_plays.gt(0).astype(int)
    ).clip(lower=0)
    frame["log_user_total_plays"] = np.log1p(
        frame["user_total_plays_after_target"]
    )
    frame["log_user_unique_tracks"] = np.log1p(
        frame["user_unique_tracks_after_target"]
    )
    frame["has_user_history"] = (
        frame["user_unique_tracks_after_target"].gt(0).astype(float)
    )

    for feature in AUDIO_FEATURES:
        candidate_value = frame[feature]
        target_feature_plays = history_target_plays.where(
            candidate_value.notna(), 0
        )
        remaining_sum = (
            frame[f"audio_sum_{feature}"].fillna(0)
            - candidate_value.fillna(0) * target_feature_plays
        )
        remaining_weight = (
            frame[f"audio_weight_{feature}"].fillna(0) - target_feature_plays
        ).clip(lower=0)
        average = np.divide(
            remaining_sum,
            remaining_weight,
            out=np.zeros(len(frame), dtype=float),
            where=remaining_weight.to_numpy() > 0,
        )
        frame[f"user_avg_{feature}"] = average
        frame[f"user_absdiff_{feature}"] = (
            candidate_value - frame[f"user_avg_{feature}"]
        ).abs()

    frame = frame.merge(
        history_tables["artists"],
        on=["user_id", "artist"],
        how="left",
        validate="many_to_one",
    )
    frame = frame.merge(
        history_tables["genres"],
        on=["user_id", "genre"],
        how="left",
        validate="many_to_one",
    )
    history_target_is_positive = history_target_plays.gt(0)
    artist_plays = (
        frame["artist_plays"].fillna(0) - history_target_plays
    ).clip(lower=0)
    genre_plays = (
        frame["genre_plays"].fillna(0) - history_target_plays
    ).clip(lower=0)
    artist_tracks = (
        frame["artist_tracks"].fillna(0)
        - history_target_is_positive.astype(int)
    ).clip(lower=0)
    genre_tracks = (
        frame["genre_tracks"].fillna(0)
        - history_target_is_positive.astype(int)
    ).clip(lower=0)
    frame["log_artist_plays"] = np.log1p(artist_plays)
    frame["artist_play_share"] = np.divide(
        artist_plays,
        frame["user_total_plays_after_target"],
        out=np.zeros(len(frame), dtype=float),
        where=frame["user_total_plays_after_target"].to_numpy() > 0,
    )
    frame["log_artist_tracks"] = np.log1p(artist_tracks)
    frame["log_genre_plays"] = np.log1p(genre_plays)
    frame["genre_play_share"] = np.divide(
        genre_plays,
        frame["user_total_plays_after_target"],
        out=np.zeros(len(frame), dtype=float),
        where=frame["user_total_plays_after_target"].to_numpy() > 0,
    )
    frame["log_genre_tracks"] = np.log1p(genre_tracks)

    frame = frame.merge(
        item_popularity,
        on="spotify_id",
        how="left",
        validate="many_to_one",
    )
    frame["log_item_popularity"] = np.log1p(
        (
            frame["item_total_plays"].fillna(0) - target_plays
        ).clip(lower=0)
    )
    return (
        frame.sort_values("_row_order", kind="mergesort")
        .drop(columns=["_row_order"])
        .reset_index(drop=True)
    )


def build_context_feature_rows(
    pairs: pd.DataFrame,
    contexts: pd.DataFrame,
    catalog: pd.DataFrame,
    item_popularity: pd.DataFrame,
    context_tracks_per_user: int = 3,
) -> pd.DataFrame:
    """Build features from context only, retaining target exclusion for popularity."""
    required = {"user_id", "spotify_id", "play_count"}
    if not required.issubset(contexts.columns):
        raise ValueError("Context history has an unexpected schema.")
    context_user_ids = _clean_text(contexts["user_id"])
    context_item_ids = _clean_text(contexts["spotify_id"])
    if context_user_ids.isna().any() or context_item_ids.isna().any():
        raise ValueError("Context history contains missing IDs.")
    if context_tracks_per_user < 1:
        raise ValueError("Context track count must be positive.")
    if pd.DataFrame(
        {"user_id": context_user_ids, "spotify_id": context_item_ids}
    ).duplicated().any():
        raise ValueError("Context history contains duplicate user-track pairs.")
    context_counts = context_user_ids.value_counts()
    if not context_counts.eq(context_tracks_per_user).all():
        raise ValueError("Every context user must have the required number of tracks.")
    pair_user_ids = _clean_text(pairs["user_id"])
    if pair_user_ids.isna().any() or not set(pair_user_ids).issubset(
        set(context_user_ids)
    ):
        raise ValueError("Feature pairs include a user without context history.")

    history = contexts[["user_id", "spotify_id", "play_count"]].copy()
    history_tables = build_history_tables(history, catalog)
    context_pairs = pairs.copy()
    context_pairs["history_target_play_count"] = 0.0
    return build_feature_rows(
        context_pairs, history_tables, catalog, item_popularity
    )


def build_development_candidates(
    users: Sequence[str],
    context: pd.DataFrame,
    candidate_ids: Sequence[str],
) -> pd.DataFrame:
    """Create fixed-catalog candidates while excluding each user's three contexts."""
    candidate_values = _clean_text(pd.Series(candidate_ids, dtype="string"))
    user_values = _clean_text(pd.Series(users, dtype="string"))
    if candidate_values.isna().any() or user_values.isna().any():
        raise ValueError("Candidate and development user IDs must be valid.")
    candidate_ids = sorted(candidate_values.tolist())
    if not candidate_ids or len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Candidate IDs must be non-empty and unique.")
    users = sorted(user_values.unique())
    if not users:
        raise ValueError("At least one development user is required.")
    context = context[["user_id", "spotify_id"]].copy()
    context["user_id"] = _clean_text(context["user_id"])
    context["spotify_id"] = _clean_text(context["spotify_id"])
    if context[["user_id", "spotify_id"]].isna().any().any():
        raise ValueError("Development context contains missing IDs.")
    if context.duplicated(["user_id", "spotify_id"]).any():
        raise ValueError("Development context contains duplicate user-track pairs.")
    context_counts = context.groupby("user_id").size()
    if (
        not context_counts.eq(3).all()
        or set(context_counts.index) != set(users)
        or not set(context["spotify_id"]).issubset(candidate_ids)
    ):
        raise ValueError(
            "Each development user must have exactly three catalog contexts."
        )
    seen_by_user = context.groupby("user_id")["spotify_id"].apply(set).to_dict()
    rows = []
    for user_id in users:
        seen = seen_by_user.get(user_id, set())
        rows.extend(
            {"user_id": user_id, "spotify_id": spotify_id}
            for spotify_id in candidate_ids
            if spotify_id not in seen
        )
    return pd.DataFrame(rows, columns=["user_id", "spotify_id"])


def ranking_metrics(
    ranked_ids: Sequence[str],
    target_ids: Union[Sequence[str], Set[str], str],
    k: int = EVALUATION_K,
) -> Dict[str, float]:
    """Return binary-relevance top-k metrics for one user's held-out targets."""
    if k < 1:
        raise ValueError("k must be positive.")
    if isinstance(target_ids, str):
        target_set = {target_ids}
    else:
        target_list = list(target_ids)
        target_set = set(target_list)
        if len(target_set) != len(target_list):
            raise ValueError("Held-out targets must be unique.")
    if not target_set:
        raise ValueError("At least one held-out target is required.")
    top_k = list(ranked_ids[:k])
    hits = sum(item_id in target_set for item_id in top_k)
    ideal_hits = min(len(target_set), k)
    dcg = sum(
        1.0 / np.log2(rank + 1)
        for rank, item_id in enumerate(top_k, start=1)
        if item_id in target_set
    )
    ideal_dcg = sum(
        1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1)
    )
    return {
        f"Precision@{k}": hits / k,
        f"Recall@{k}": hits / len(target_set),
        f"Hit Rate@{k}": float(hits > 0),
        f"NDCG@{k}": dcg / ideal_dcg,
    }


def _context_match_group(artist_play_share: float, genre_play_share: float) -> str:
    artist_match = artist_play_share > 0
    genre_match = genre_play_share > 0
    if artist_match and genre_match:
        return "Artist + genre"
    if artist_match:
        return "Artist only"
    if genre_match:
        return "Genre only"
    return "Neither"


def baseline_scores(
    user_id: str,
    feature_rows: pd.DataFrame,
    popularity_scale: float,
    seed: int = TRAIN_SEED,
) -> Dict[str, np.ndarray]:
    """Score one user's candidates with simple, training-safe controls."""
    if popularity_scale <= 0:
        raise ValueError("Popularity scale must be positive.")
    global_popularity = (
        np.log1p(feature_rows["item_total_plays"].fillna(0).clip(lower=0))
        .to_numpy(dtype=float)
        / popularity_scale
    )
    personalized = (
        feature_rows["artist_play_share"].to_numpy(dtype=float)
        + feature_rows["genre_play_share"].to_numpy(dtype=float)
        + 0.01 * global_popularity
    )
    user_seed = int.from_bytes(
        hashlib.blake2b(str(user_id).encode("utf-8"), digest_size=8).digest(),
        byteorder="little",
    )
    random_scores = np.random.default_rng(user_seed ^ seed).random(len(feature_rows))
    return {
        "B0 Global popularity": global_popularity,
        "B1 Personalized artist/genre": personalized,
        "B2 Deterministic random": random_scores,
    }


def _make_hgb_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            learning_rate=0.08,
            random_state=TRAIN_SEED,
        ),
    )


def _make_lightgbm_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=TRAIN_SEED,
            n_jobs=-1,
            verbosity=-1,
        ),
    )


def resolve_experiments(
    experiments: Optional[Sequence[str]] = None,
) -> List[str]:
    selected = list(AVAILABLE_EXPERIMENTS if experiments is None else experiments)
    if not selected:
        raise ValueError("Select at least one experiment to fit.")
    if len(set(selected)) != len(selected):
        raise ValueError("Experiment names must not be repeated.")
    unknown = sorted(set(selected) - set(AVAILABLE_EXPERIMENTS))
    if unknown:
        raise ValueError(f"Unknown experiment names: {unknown}")
    return selected


def _score_development(
    models: Mapping[str, object],
    feature_columns: Mapping[str, Sequence[str]],
    frozen_model: object,
    frozen_feature_columns: Sequence[str],
    context: pd.DataFrame,
    targets: pd.DataFrame,
    candidate_ids: Sequence[str],
    catalog: pd.DataFrame,
    frozen_metadata: pd.DataFrame,
    item_popularity: pd.DataFrame,
    development_batch_users: int = DEVELOPMENT_BATCH_USERS,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    users = sorted(targets["user_id"].unique())
    target_by_user = (
        targets.groupby("user_id")["spotify_id"].agg(list).map(set).to_dict()
    )
    candidate_ids = sorted(set(candidate_ids))
    model_names = ["E0 Frozen MoodWeave"] + BASELINE_NAMES + list(models)
    popularity_scale = float(
        np.log1p(item_popularity["item_total_plays"].fillna(0).clip(lower=0)).max()
    )
    if popularity_scale <= 0:
        raise ValueError("Training interactions did not produce usable popularity scores.")
    metric_sums = {
        name: {
            f"Precision@{EVALUATION_K}": 0.0,
            f"Recall@{EVALUATION_K}": 0.0,
            f"Hit Rate@{EVALUATION_K}": 0.0,
            f"NDCG@{EVALUATION_K}": 0.0,
        }
        for name in model_names
    }
    group_metric_sums: Dict[str, Dict[str, Dict[str, float]]] = {}
    group_user_counts: Dict[str, int] = {}
    user_metric_rows: List[Dict[str, object]] = []

    for start in range(0, len(users), development_batch_users):
        batch_users = users[start : start + development_batch_users]
        batch_context = context[context["user_id"].isin(batch_users)]
        candidate_pairs = build_development_candidates(
            batch_users, batch_context, candidate_ids
        )
        if candidate_pairs.empty:
            raise ValueError("A development batch has no candidate pairs.")
        candidate_counts = candidate_pairs.groupby("user_id").size()
        if not candidate_counts.eq(len(candidate_ids) - 3).all():
            raise AssertionError(
                "A development user has an unexpected candidate count."
            )

        learned_features = build_context_feature_rows(
            candidate_pairs,
            batch_context,
            catalog,
            item_popularity,
            context_tracks_per_user=3,
        )
        if len(learned_features) != len(candidate_pairs):
            raise ValueError("Some development candidates lack Kaggle features.")
        feature_pair_values = (
            learned_features[["user_id", "spotify_id"]]
            .astype("string")
            .to_numpy(dtype=object)
        )
        candidate_pair_values = (
            candidate_pairs[["user_id", "spotify_id"]]
            .astype("string")
            .to_numpy(dtype=object)
        )
        if not np.array_equal(feature_pair_values, candidate_pair_values):
            raise AssertionError("Feature construction changed candidate row order.")

        frozen_history = build_frozen_history_tables(batch_context, frozen_metadata)
        frozen_features = build_frozen_feature_rows(
            candidate_pairs, frozen_history, frozen_metadata
        )
        if len(frozen_features) != len(candidate_pairs):
            raise ValueError("Some development candidates lack frozen-model features.")

        group_indices = candidate_pairs.groupby("user_id", sort=False).indices
        baseline_arrays = {
            name: np.empty(len(candidate_pairs), dtype=float)
            for name in BASELINE_NAMES
        }
        for user_id, positions in group_indices.items():
            user_baselines = baseline_scores(
                user_id,
                learned_features.iloc[positions],
                popularity_scale,
            )
            for name, scores in user_baselines.items():
                baseline_arrays[name][positions] = scores

        scored: Dict[str, np.ndarray] = {
            "E0 Frozen MoodWeave": frozen_model.predict_proba(
                frozen_features[list(frozen_feature_columns)]
            )[:, 1]
        }
        scored.update(baseline_arrays)
        for name, model in models.items():
            scored[name] = model.predict_proba(
                learned_features[list(feature_columns[name])]
            )[:, 1]

        candidate_values = candidate_pairs["spotify_id"].to_numpy()
        for user_id, positions in group_indices.items():
            ordered_ids = candidate_values[positions]
            target_ids = target_by_user[user_id]
            user_targets = learned_features.iloc[positions].loc[
                lambda rows: rows["spotify_id"].isin(target_ids)
            ]
            if set(user_targets["spotify_id"]) != target_ids:
                raise ValueError(
                    "A development target is absent from candidate features."
                )
            target_groups = {
                _context_match_group(
                    float(row.artist_play_share), float(row.genre_play_share)
                )
                for row in user_targets.itertuples()
            }
            context_group = (
                next(iter(target_groups)) if len(target_groups) == 1 else "Mixed"
            )
            group_user_counts[context_group] = (
                group_user_counts.get(context_group, 0) + 1
            )
            group_totals = group_metric_sums.setdefault(
                context_group,
                {
                    name: {
                        f"Precision@{EVALUATION_K}": 0.0,
                        f"Recall@{EVALUATION_K}": 0.0,
                        f"Hit Rate@{EVALUATION_K}": 0.0,
                        f"NDCG@{EVALUATION_K}": 0.0,
                    }
                    for name in model_names
                },
            )
            for name in model_names:
                scores = scored[name][positions]
                order = np.lexsort((ordered_ids, -scores))
                ranked_ids = ordered_ids[order[:EVALUATION_K]]
                metrics = ranking_metrics(ranked_ids, target_ids)
                user_metric_rows.append(
                    {
                        "user_id": str(user_id),
                        "Target context match": context_group,
                        "Experiment": name,
                        **metrics,
                    }
                )
                for metric_name, value in metrics.items():
                    metric_sums[name][metric_name] += value
                    group_totals[name][metric_name] += value

    result_rows = []
    n_users = len(users)
    for name in model_names:
        result_rows.append(
            {
                "Experiment": name,
                **{
                    metric: total / n_users
                    for metric, total in metric_sums[name].items()
                },
                "Users": n_users,
            }
        )
    group_rows = []
    for group_name, group_users in sorted(group_user_counts.items()):
        for name in model_names:
            group_rows.append(
                {
                    "Target context match": group_name,
                    "Experiment": name,
                    **{
                        metric: total / group_users
                        for metric, total in group_metric_sums[group_name][
                            name
                        ].items()
                    },
                    "Users": group_users,
                }
            )
    return (
        pd.DataFrame(result_rows).set_index("Experiment"),
        pd.DataFrame(group_rows),
        pd.DataFrame(user_metric_rows),
    )


def run_comparison(
    datasets_dir: Path,
    moodweave_music_path: Path,
    frozen_model_path: Path,
    output_dir: Path,
    positive_cap: int = POSITIVE_SAMPLE_CAP,
    negatives_per_positive: int = NEGATIVES_PER_POSITIVE,
    seed: int = TRAIN_SEED,
    experiments: Optional[Sequence[str]] = None,
    context_override: Optional[pd.DataFrame] = None,
    targets_override: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Fit selected experiments on the prepared context3_v1 split.

    Optional context and target overrides must be provided together and must
    preserve the prepared development assignments exactly.
    """
    datasets_dir = Path(datasets_dir)
    integrity_manifest_sha256 = verify_context3_integrity(
        datasets_dir,
        moodweave_music_path,
        frozen_model_path,
    )
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(
            f"{output_dir} already exists. Review its manifest before rerunning."
        )
    selected_experiments = resolve_experiments(experiments)
    dataset_manifest_path = datasets_dir / "manifest.json"
    if not dataset_manifest_path.is_file():
        raise FileNotFoundError("The context3_v1 dataset manifest is required.")
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    if (
        not isinstance(dataset_manifest, dict)
        or dataset_manifest.get("protocol_version") != CONTEXT3_PROTOCOL_VERSION
    ):
        raise ValueError("run_comparison requires moodweave-context3-v1 artifacts.")
    if dataset_manifest.get("development_users_in_training_aggregates") is not False:
        raise ValueError("The context3_v1 manifest does not confirm development exclusion.")
    if int(dataset_manifest.get("seed", -1)) != seed:
        raise ValueError("The run seed must match the prepared context3_v1 seed.")
    if int(dataset_manifest.get("negatives_per_positive", -1)) != negatives_per_positive:
        raise ValueError("The negative ratio must match the prepared context3_v1 examples.")
    if positive_cap != POSITIVE_SAMPLE_CAP:
        raise ValueError("context3_v1 training examples cannot be capped or resampled.")

    catalog = _read_catalog(datasets_dir / "kaggle_catalog_features.csv")
    candidate_catalog = pd.read_csv(
        datasets_dir / "shared_candidate_catalog.csv",
        dtype={"spotify_id": "string"},
    )
    candidate_values = _clean_text(candidate_catalog["spotify_id"])
    if candidate_values.isna().any() or candidate_values.duplicated().any():
        raise ValueError("The shared candidate catalog must contain unique valid IDs.")
    candidate_ids = sorted(candidate_values.tolist())
    if len(candidate_ids) != 589:
        raise ValueError(f"Expected 589 shared candidates, found {len(candidate_ids)}.")
    if int(dataset_manifest.get("candidate_catalog_size", -1)) != len(candidate_ids):
        raise ValueError(
            "The candidate catalog size does not match the context3_v1 manifest."
        )
    if not set(candidate_ids).issubset(set(catalog["spotify_id"])):
        raise ValueError("The shared candidate catalog is absent from Kaggle metadata.")
    catalog_digest = _candidate_catalog_sha256(candidate_ids)
    if dataset_manifest.get("candidate_catalog_sha256") != catalog_digest:
        raise ValueError("The context3_v1 candidate catalog digest does not match.")

    cohorts_dir = datasets_dir.parent / "cohorts"
    cohort_training_users = pd.read_csv(
        cohorts_dir / "training_user_ids.csv", dtype={"user_id": "string"}
    )["user_id"]
    cohort_episode_users = pd.read_csv(
        cohorts_dir / "training_episode_user_ids.csv", dtype={"user_id": "string"}
    )["user_id"]
    cohort_development_users = pd.read_csv(
        cohorts_dir / "development_user_ids.csv", dtype={"user_id": "string"}
    )["user_id"]
    for values, label in [
        (cohort_training_users, "training cohort"),
        (cohort_episode_users, "training episode cohort"),
        (cohort_development_users, "development cohort"),
    ]:
        normalized = _clean_text(values)
        if normalized.isna().any() or normalized.duplicated().any():
            raise ValueError(f"The context3_v1 {label} has invalid or duplicate IDs.")
    cohort_training_users = set(_clean_text(cohort_training_users))
    cohort_episode_users = set(_clean_text(cohort_episode_users))
    cohort_development_users = set(_clean_text(cohort_development_users))
    if cohort_training_users & cohort_development_users:
        raise ValueError("The prepared training and development cohorts overlap.")
    if cohort_episode_users - cohort_training_users:
        raise ValueError("A training episode user is absent from the training cohort.")
    if (
        len(cohort_episode_users)
        != int(dataset_manifest.get("training_episode_user_count", -1))
        or len(cohort_development_users)
        != int(dataset_manifest.get("development_user_count", -1))
        or len(cohort_training_users)
        != int(dataset_manifest.get("training_user_count", -1))
    ):
        raise ValueError("Prepared cohort IDs do not match the context3_v1 manifest.")

    training_context = pd.read_csv(
        datasets_dir / "training_context.csv",
        dtype={"user_id": "string", "spotify_id": "string"},
    )
    training_targets = pd.read_csv(
        datasets_dir / "training_targets.csv",
        dtype={"user_id": "string", "spotify_id": "string"},
    )
    training_examples = pd.read_csv(
        datasets_dir / "training_examples.csv",
        dtype={"user_id": "string", "spotify_id": "string"},
    )
    item_popularity = pd.read_csv(
        datasets_dir / "training_item_popularity.csv",
        dtype={"spotify_id": "string"},
    )
    development_context = pd.read_csv(
        datasets_dir / "development_context.csv",
        dtype={"user_id": "string", "spotify_id": "string"},
    )
    prepared_development_targets = pd.read_csv(
        datasets_dir / "development_targets.csv",
        dtype={"user_id": "string", "spotify_id": "string"},
    )
    for frame, label in [
        (training_context, "training context"),
        (training_targets, "training targets"),
        (training_examples, "training examples"),
        (development_context, "development context"),
        (prepared_development_targets, "development targets"),
    ]:
        required = {"user_id", "spotify_id"}
        if not required.issubset(frame.columns):
            raise ValueError(f"The context3_v1 {label} has an unexpected schema.")
        frame["user_id"] = _clean_text(frame["user_id"])
        frame["spotify_id"] = _clean_text(frame["spotify_id"])
        if frame[["user_id", "spotify_id"]].isna().any().any():
            raise ValueError(f"The context3_v1 {label} has missing IDs.")
    if "play_count" not in training_context or "play_count" not in training_targets:
        raise ValueError("The context3_v1 training histories lack play counts.")
    for frame, label in [
        (training_context, "training context"),
        (training_targets, "training targets"),
    ]:
        frame["play_count"] = pd.to_numeric(frame["play_count"], errors="coerce")
        if (
            frame["play_count"].isna().any()
            or not np.isfinite(frame["play_count"]).all()
            or frame["play_count"].le(0).any()
        ):
            raise ValueError(f"The context3_v1 {label} has invalid play counts.")
        if frame.duplicated(["user_id", "spotify_id"]).any():
            raise ValueError(f"The context3_v1 {label} has duplicate pairs.")
    if "label" not in training_examples:
        raise ValueError("The context3_v1 training examples lack labels.")
    training_examples["label"] = pd.to_numeric(
        training_examples["label"], errors="coerce"
    )
    for column in ["target_play_count", "history_target_play_count"]:
        if column not in training_examples:
            raise ValueError(f"The context3_v1 training examples lack {column}.")
        training_examples[column] = pd.to_numeric(
            training_examples[column], errors="coerce"
        )
    if (
        training_examples["label"].isna().any()
        or not set(training_examples["label"].unique()).issubset({0, 1})
        or training_examples[
            ["target_play_count", "history_target_play_count"]
        ].isna().any().any()
        or not np.isfinite(
            training_examples[
                ["target_play_count", "history_target_play_count"]
            ].to_numpy(dtype=float)
        ).all()
    ):
        raise ValueError("The context3_v1 training examples contain invalid values.")
    if training_examples.duplicated(["user_id", "spotify_id"]).any():
        raise ValueError("The context3_v1 training examples contain duplicate pairs.")

    for frame, label in [
        (training_context, "training context"),
        (training_targets, "training targets"),
        (training_examples, "training examples"),
        (development_context, "development context"),
        (prepared_development_targets, "development targets"),
    ]:
        if not set(frame["spotify_id"]).issubset(candidate_ids):
            raise ValueError(f"The context3_v1 {label} contains a non-catalog track.")
    training_context_counts = training_context.groupby("user_id").size()
    if (
        not training_context_counts.eq(3).all()
        or set(training_context_counts.index) != cohort_episode_users
        or not set(training_targets["user_id"]) == cohort_episode_users
        or len(training_context) != int(dataset_manifest["training_context_rows"])
    ):
        raise ValueError(
            "Training episodes must have exactly three contexts and targets."
        )
    if cohort_episode_users & cohort_development_users:
        raise ValueError("Training episode users overlap development users.")
    context_train_pairs = set(
        zip(training_context["user_id"], training_context["spotify_id"])
    )
    target_train_pairs = set(
        zip(training_targets["user_id"], training_targets["spotify_id"])
    )
    if context_train_pairs & target_train_pairs:
        raise ValueError("A training target appears in context history.")
    positive_examples = training_examples.loc[training_examples["label"].eq(1)]
    negative_examples = training_examples.loc[training_examples["label"].eq(0)]
    if set(training_examples["user_id"]) != cohort_episode_users:
        raise ValueError("Training examples do not cover the prepared episode users.")
    positive_train_pairs = set(
        zip(positive_examples["user_id"], positive_examples["spotify_id"])
    )
    if positive_train_pairs != target_train_pairs:
        raise ValueError("Training positives do not match all prepared training targets.")
    negative_pairs = set(
        zip(negative_examples["user_id"], negative_examples["spotify_id"])
    )
    if negative_pairs & (context_train_pairs | target_train_pairs):
        raise ValueError("A training negative is an observed context or positive.")
    if (
        not training_examples["history_target_play_count"].eq(0).all()
        or not positive_examples["target_play_count"].gt(0).all()
        or not negative_examples["target_play_count"].eq(0).all()
    ):
        raise ValueError("Training examples do not preserve context-only history.")
    target_counts = training_targets.set_index(
        ["user_id", "spotify_id"]
    )["play_count"]
    positive_counts = positive_examples.set_index(
        ["user_id", "spotify_id"]
    )["target_play_count"]
    sorted_positive_counts = positive_counts.sort_index()
    sorted_target_counts = target_counts.sort_index()
    if (
        not sorted_positive_counts.index.equals(sorted_target_counts.index)
        or not np.allclose(
            sorted_positive_counts.to_numpy(dtype=float),
            sorted_target_counts.to_numpy(dtype=float),
        )
    ):
        raise ValueError("Prepared training target counts do not match training examples.")
    if (
        len(positive_examples) != int(dataset_manifest["training_positive_pairs"])
        or len(negative_examples) != int(dataset_manifest["training_negative_pairs"])
        or len(training_targets) != int(dataset_manifest["training_target_rows"])
        or len(positive_examples) == 0
        or len(negative_examples) == 0
    ):
        raise ValueError("Training examples do not match the context3_v1 manifest.")
    positive_counts_by_user = positive_examples.groupby("user_id").size()
    negative_counts_by_user = negative_examples.groupby("user_id").size()
    if (
        not positive_counts_by_user.index.equals(negative_counts_by_user.index)
        or not negative_counts_by_user.eq(
            positive_counts_by_user * negatives_per_positive
        ).all()
    ):
        raise ValueError("Training negatives do not match the prepared ratio.")

    if not {"spotify_id", "item_total_plays"}.issubset(item_popularity.columns):
        raise ValueError("The context3_v1 popularity aggregate has an unexpected schema.")
    item_popularity["spotify_id"] = _clean_text(item_popularity["spotify_id"])
    item_popularity["item_total_plays"] = pd.to_numeric(
        item_popularity["item_total_plays"], errors="coerce"
    )
    if (
        item_popularity["spotify_id"].isna().any()
        or item_popularity["spotify_id"].duplicated().any()
        or set(item_popularity["spotify_id"]) != set(candidate_ids)
        or item_popularity["item_total_plays"].isna().any()
        or not np.isfinite(item_popularity["item_total_plays"]).all()
        or item_popularity["item_total_plays"].lt(0).any()
    ):
        raise ValueError("The context3_v1 popularity aggregate is invalid.")
    if "play_count" not in development_context:
        raise ValueError("The context3_v1 development context lacks play counts.")
    development_context["play_count"] = pd.to_numeric(
        development_context["play_count"], errors="coerce"
    )
    if (
        development_context["play_count"].isna().any()
        or not np.isfinite(development_context["play_count"]).all()
        or development_context["play_count"].le(0).any()
    ):
        raise ValueError("The context3_v1 development context has invalid play counts.")

    if context_override is None and targets_override is None:
        context = development_context.copy()
        targets = prepared_development_targets.copy()
    elif context_override is not None and targets_override is not None:
        context = context_override.copy()
        targets = targets_override.copy()
    else:
        raise ValueError(
            "Development context and target overrides must be provided together."
        )

    for frame, name in [(context, "context"), (targets, "targets")]:
        required_columns = {"user_id", "spotify_id"}
        if name == "context":
            required_columns.add("play_count")
        if not required_columns.issubset(frame.columns):
            missing = sorted(required_columns - set(frame.columns))
            raise ValueError(
                f"Development {name} is missing columns: {missing}."
            )
        frame["user_id"] = _clean_text(frame["user_id"])
        frame["spotify_id"] = _clean_text(frame["spotify_id"])
        if frame[["user_id", "spotify_id"]].isna().any().any():
            raise ValueError(f"Development {name} contains missing IDs.")
    if (
        set(zip(context["user_id"], context["spotify_id"]))
        != set(zip(development_context["user_id"], development_context["spotify_id"]))
        or set(zip(targets["user_id"], targets["spotify_id"]))
        != set(
            zip(
                prepared_development_targets["user_id"],
                prepared_development_targets["spotify_id"],
            )
        )
    ):
        raise ValueError("Development overrides must preserve the prepared assignments.")
    context_counts = context.groupby("user_id").size()
    target_counts = targets.groupby("user_id").size()
    development_users = sorted(targets["user_id"].unique())
    if (
        len(development_users) == 0
        or not context_counts.reindex(development_users, fill_value=0).eq(3).all()
        or not target_counts.reindex(development_users, fill_value=0).gt(0).all()
        or set(context["user_id"]) != set(development_users)
        or set(development_users) != cohort_development_users
        or len(context) != int(dataset_manifest["development_context_rows"])
        or len(targets) != int(dataset_manifest["development_target_rows"])
    ):
        raise ValueError(
            "Development data must match the three-context cohort assignments."
        )
    if context.duplicated(["user_id", "spotify_id"]).any() or targets.duplicated(
        ["user_id", "spotify_id"]
    ).any():
        raise ValueError("Development assignments contain duplicate pairs.")
    context_pairs = set(zip(context["user_id"], context["spotify_id"]))
    target_pairs = set(zip(targets["user_id"], targets["spotify_id"]))
    if context_pairs & target_pairs:
        raise ValueError("A development target appears in context history.")
    if not (set(context["spotify_id"]) | set(targets["spotify_id"])).issubset(
        set(candidate_ids)
    ):
        raise ValueError("Development tracks must belong to the fixed candidate catalog.")
    if set(development_users) & cohort_training_users:
        raise ValueError("A development user appears in the prepared training cohort.")
    development_context_counts = context.groupby("user_id").size()
    if not development_context_counts.eq(3).all():
        raise ValueError("Every development user must have exactly three contexts.")
    if int(dataset_manifest["development_candidate_pairs_per_user"]) != 586:
        raise ValueError("The context3_v1 manifest does not specify 586 candidates per user.")
    if (
        int(dataset_manifest["development_candidate_pairs"])
        != len(development_users) * 586
    ):
        raise ValueError(
            "The context3_v1 candidate count does not match its development cohort."
        )

    print("Building training features from prepared three-track contexts...")
    training_features = build_context_feature_rows(
        training_examples,
        training_context,
        catalog,
        item_popularity,
        context_tracks_per_user=3,
    )
    if len(training_features) != len(training_examples):
        raise ValueError("Some sampled training examples lack catalog features.")
    labels = training_examples["label"].to_numpy(dtype=np.int8)

    models = {}
    fit_seconds = {}
    for name in selected_experiments:
        columns = (
            EXPERIMENT_FEATURES[name]
            if name in EXPERIMENT_FEATURES
            else E3_FEATURES
        )
        print(f"Fitting {name}...")
        model = (
            _make_lightgbm_pipeline()
            if name == "E4 + LightGBM"
            else _make_hgb_pipeline()
        )
        started = time.perf_counter()
        model.fit(training_features[list(columns)], labels)
        fit_seconds[name] = time.perf_counter() - started
        models[name] = model

    artifact_bytes = Path(frozen_model_path).read_bytes()
    frozen_bundle = joblib.load(frozen_model_path)
    if not isinstance(frozen_bundle, dict) or not {
        "model",
        "feature_columns",
        "selected_model",
    }.issubset(frozen_bundle):
        raise ValueError("Frozen MoodWeave model bundle has an unexpected schema.")
    frozen_model = frozen_bundle["model"]
    frozen_feature_columns = list(frozen_bundle["feature_columns"])
    if list(getattr(frozen_model, "feature_names_in_", [])) != frozen_feature_columns:
        raise ValueError("Frozen model feature names do not match its saved bundle.")
    frozen_metadata = _read_frozen_metadata(moodweave_music_path, candidate_ids)
    print(
        "Scoring all development users against the fixed 589-track candidate set..."
    )
    results, context_group_metrics, user_metrics = _score_development(
        models=models,
        feature_columns={
            name: (
                EXPERIMENT_FEATURES[name]
                if name in EXPERIMENT_FEATURES
                else E3_FEATURES
            )
            for name in models
        },
        frozen_model=frozen_model,
        frozen_feature_columns=frozen_feature_columns,
        context=context,
        targets=targets,
        candidate_ids=candidate_ids,
        catalog=catalog,
        frozen_metadata=frozen_metadata,
        item_popularity=item_popularity,
    )
    fit_seconds_by_experiment = {
        "E0 Frozen MoodWeave": 0.0,
        **{name: 0.0 for name in BASELINE_NAMES},
        **fit_seconds,
    }
    results.insert(
        0,
        "Fit seconds",
        [fit_seconds_by_experiment[name] for name in results.index],
    )

    manifest: Dict[str, object] = {
        "protocol_version": dataset_manifest["protocol_version"],
        "development_users": len(development_users),
        "candidate_items": len(candidate_ids),
        "candidate_catalog_sha256": catalog_digest,
        "integrity_manifest_sha256": integrity_manifest_sha256,
        "candidate_items_per_development_user": 586,
        "context_tracks_per_user": 3,
        "targets_per_user": "all remaining observed tracks",
        "positive_training_cap": None,
        "positive_training_rows": len(positive_examples),
        "negative_training_rows": len(negative_examples),
        "negatives_per_positive": negatives_per_positive,
        "training_episode_users": len(cohort_episode_users),
        "training_population_users": len(cohort_training_users),
        "training_population_interaction_rows": int(
            dataset_manifest["training_interaction_rows"]
        ),
        "training_seed": int(dataset_manifest["seed"]),
        "development_positive_pairs": len(targets),
        "evaluation_k": EVALUATION_K,
        "experiments_fitted": selected_experiments,
        "baseline_controls": BASELINE_NAMES,
        "user_metrics_file": "user_metrics.csv",
        "frozen_model_name": frozen_bundle["selected_model"],
        "frozen_model_sha256": hashlib.sha256(artifact_bytes).hexdigest(),
        "models_saved": False,
        "final_cohort_scored": False,
        "final_lock_read": False,
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=".kaggle-comparison-", dir=str(output_dir.parent))
    )
    try:
        results.to_csv(staging_dir / "development_metrics.csv")
        context_group_metrics.to_csv(
            staging_dir / "context_group_metrics.csv", index=False
        )
        user_metrics.to_csv(staging_dir / "user_metrics.csv", index=False)
        (staging_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staging_dir.replace(output_dir)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
    return results, manifest
