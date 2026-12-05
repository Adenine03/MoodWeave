"""One-time, aggregate-only evaluation for the locked Kaggle final cohort."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.kaggle_cohorts import MIN_FINAL_SHARED_TRACKS
from src.kaggle_cohort_utils import normalize_cohort_ids, read_shared_track_catalog
from src.kaggle_context3_prep import assign_contexts_and_targets
from src.kaggle_experiments import (
    _candidate_catalog_sha256,
    _context3_root,
    CONTEXT3_FINAL_INTEGRITY_ARTIFACTS,
    CONTEXT3_FINAL_INTEGRITY_FILENAME,
    CONTEXT3_FINAL_INTEGRITY_VERSION,
    CONTEXT3_FINAL_RUNTIME_INPUTS,
    CONTEXT3_PROTOCOL_VERSION,
    initialize_context3_final_integrity_manifest,
    E1_FEATURES,
    E2_FEATURES,
    EVALUATION_K,
    _make_hgb_pipeline,
    _read_catalog,
    _clean_text,
    build_development_candidates,
    build_context_feature_rows,
    verify_context3_integrity,
)


E1_NAME = "E1 Audio features"
E2_NAME = "E2 + User preferences"
FINAL_CONTEXT_TRACKS = 3
FINAL_COHORT_USER_COUNT = 511
FINAL_COHORT_FILES = (
    "manifest.json",
    "training_user_ids.csv",
    "training_episode_user_ids.csv",
    "development_user_ids.csv",
    "development_assignments.csv",
)


def _normalize_user_ids(values: pd.Series, label: str) -> pd.Series:
    normalized = normalize_cohort_ids(values)
    invalid = normalized.isna() | normalized.str.casefold().isin(
        {"nan", "none", "null", "n/a"}
    )
    if invalid.any():
        raise ValueError(f"{label} contains malformed or missing user IDs.")
    return normalized


def _read_id_set(path: Path, column: str, *, allow_duplicates: bool = True) -> Set[str]:
    values = pd.read_csv(
        path, usecols=[column], dtype={column: "string"}
    )[column]
    values = _normalize_user_ids(values, path.name)
    if not allow_duplicates and values.duplicated().any():
        raise ValueError(f"{path.name} contains duplicate {column} values.")
    return set(values)


def _validate_external_lock_path(path: Path) -> Path:
    lock_path = Path(path).expanduser().resolve()
    repository_root = Path(__file__).resolve().parents[1]
    if lock_path == repository_root or repository_root in lock_path.parents:
        raise ValueError("The final cohort lock must be outside the repository.")
    if not lock_path.is_file():
        raise FileNotFoundError("The configured external final cohort lock is missing.")
    return lock_path


def _read_final_cohort_lock(path: Path) -> Dict[str, int]:
    lock_path = _validate_external_lock_path(path)
    try:
        lock = pd.read_csv(
            lock_path,
            usecols=["user_id", "matched_shared_track_count"],
            dtype={"user_id": "string"},
            encoding="utf-8-sig",
        )
    except (OSError, UnicodeError, ValueError, pd.errors.ParserError):
        raise ValueError(
            "Could not read the configured external final cohort lock."
        ) from None
    lock["user_id"] = normalize_cohort_ids(lock["user_id"])
    if lock["user_id"].isna().any():
        raise ValueError("The final cohort lock contains missing user IDs.")
    lock["user_id"] = _normalize_user_ids(lock["user_id"], "Final cohort lock")
    if lock["user_id"].duplicated().any():
        raise ValueError("The final cohort lock contains duplicate user IDs.")
    if len(lock) != FINAL_COHORT_USER_COUNT:
        raise ValueError(
            "The final cohort lock must contain exactly "
            f"{FINAL_COHORT_USER_COUNT} unique users."
        )

    counts = pd.to_numeric(lock["matched_shared_track_count"], errors="coerce")
    if (
        counts.isna().any()
        or not np.isfinite(counts.to_numpy(dtype=np.float64)).all()
        or not np.equal(counts, np.floor(counts)).all()
        or counts.lt(FINAL_CONTEXT_TRACKS + 1).any()
    ):
        raise ValueError(
            "The final cohort lock contains invalid matched-track counts."
        )
    return dict(zip(lock["user_id"], counts.astype("int64")))


def _verify_final_cohort_lock(
    path: Path,
    tracks_by_user: Mapping[str, Mapping[str, int]],
) -> Dict[str, object]:
    locked_counts = _read_final_cohort_lock(path)
    locked_users = set(locked_counts)
    reconstructed_users = set(tracks_by_user)
    missing_users = locked_users - reconstructed_users
    extra_users = reconstructed_users - locked_users
    count_mismatches = sum(
        locked_counts[user_id] != len(tracks_by_user[user_id])
        for user_id in locked_users & reconstructed_users
    )
    if missing_users or extra_users or count_mismatches:
        raise ValueError(
            "Final cohort lock verification failed: "
            f"{len(missing_users)} missing users, {len(extra_users)} extra users, "
            f"{count_mismatches} matched-track count mismatches."
        )
    return {
        "final_lock_verified": True,
        "final_lock_user_count": len(locked_users),
        "final_lock_count_mismatches": 0,
    }


def assign_final_contexts_and_targets(
    track_plays_by_user: Mapping[str, Mapping[str, int]],
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Choose three deterministic context tracks and use the rest as positives."""
    normalized_tracks: Dict[str, Dict[str, int]] = {}
    for raw_user_id, track_plays in track_plays_by_user.items():
        user_id = _normalize_user_ids(
            pd.Series([raw_user_id], dtype="string"), "Final cohort"
        ).iloc[0]
        if user_id in normalized_tracks:
            raise ValueError("Final cohort contains duplicate normalized user IDs.")
        normalized_tracks[user_id] = {}
        for raw_spotify_id, play_count in track_plays.items():
            spotify_id = _clean_text(pd.Series([raw_spotify_id], dtype="string")).iloc[0]
            if pd.isna(spotify_id) or play_count <= 0:
                raise ValueError("Final tracks need IDs and positive play counts.")
            normalized_spotify_id = str(spotify_id)
            if normalized_spotify_id in normalized_tracks[user_id]:
                raise ValueError("Final tracks contain duplicate normalized IDs.")
            normalized_tracks[user_id][normalized_spotify_id] = int(play_count)

    contexts, targets = assign_contexts_and_targets(
        normalized_tracks,
        users=normalized_tracks,
        seed=seed,
    )
    if not contexts.groupby("user_id").size().eq(FINAL_CONTEXT_TRACKS).all():
        raise ValueError("Every final user must have exactly three contexts.")
    return contexts, targets[["user_id", "spotify_id"]].copy()


def multi_target_ranking_metrics(
    ranked_ids: Sequence[str],
    target_ids: Set[str],
    k: int = EVALUATION_K,
) -> Dict[str, float]:
    """Compute binary-relevance top-k metrics for one user's held-out targets."""
    if k < 1:
        raise ValueError("k must be positive.")
    if not target_ids:
        raise ValueError("At least one held-out target is required.")

    top_k = list(ranked_ids[:k])
    hits = sum(spotify_id in target_ids for spotify_id in top_k)
    hit_rate = float(hits > 0)
    ideal_hits = min(len(target_ids), k)
    dcg = sum(
        1.0 / np.log2(rank + 1)
        for rank, spotify_id in enumerate(top_k, start=1)
        if spotify_id in target_ids
    )
    ideal_dcg = sum(
        1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1)
    )
    return {
        f"Precision@{k}": hits / k,
        f"Recall@{k}": hits / len(target_ids),
        f"Hit Rate@{k}": hit_rate,
        f"NDCG@{k}": dcg / ideal_dcg,
    }


def _collect_final_track_plays(
    track_to_spotify: Mapping[str, str],
    listening_history_path: Path,
    candidate_ids: Set[str],
    protected_user_ids: Set[str],
    expected_final_users: int,
    expected_history_rows: Optional[int] = None,
) -> Dict[str, Dict[str, int]]:
    tracks_by_user: Dict[str, Dict[str, int]] = {}
    history_rows = 0

    with pd.read_csv(
        listening_history_path,
        usecols=["track_id", "user_id", "playcount"],
        dtype={"track_id": "string", "user_id": "string"},
        encoding="utf-8-sig",
        chunksize=400_000,
        keep_default_na=False,
        skip_blank_lines=False,
    ) as history_chunks:
        for chunk in history_chunks:
            history_rows += len(chunk)
            chunk["track_id"] = _clean_text(chunk["track_id"])
            chunk["user_id"] = _normalize_user_ids(
                chunk["user_id"], "Listening history"
            )
            if chunk[["track_id", "user_id"]].isna().any().any():
                raise ValueError("Listening history contains missing IDs.")

            spotify_ids = chunk["track_id"].map(track_to_spotify)
            if spotify_ids.isna().any():
                raise ValueError("Listening history contains unmapped Kaggle track IDs.")
            final_rows = (
                ~chunk["user_id"].isin(protected_user_ids)
            ) & spotify_ids.isin(candidate_ids)
            if not final_rows.any():
                continue

            selected = pd.DataFrame(
                {
                    "user_id": chunk.loc[final_rows, "user_id"],
                    "spotify_id": spotify_ids.loc[final_rows],
                    "play_count": pd.to_numeric(
                        chunk.loc[final_rows, "playcount"], errors="coerce"
                    ),
                }
            )
            if (
                selected["play_count"].isna().any()
                or selected["play_count"].le(0).any()
                or not np.equal(
                    selected["play_count"], np.floor(selected["play_count"])
                ).all()
            ):
                raise ValueError("Final-cohort play counts must be positive integers.")
            pair_totals = selected.groupby(
                ["user_id", "spotify_id"], as_index=False, sort=False
            ).agg(play_count=("play_count", "sum"))
            for user_id, spotify_id, play_count in pair_totals.itertuples(
                index=False, name=None
            ):
                user_tracks = tracks_by_user.setdefault(user_id, {})
                user_tracks[spotify_id] = (
                    user_tracks.get(spotify_id, 0) + int(play_count)
                )

    if expected_history_rows is not None and history_rows != expected_history_rows:
        raise ValueError(
            f"Expected {expected_history_rows:,} history rows, found "
            f"{history_rows:,}."
        )
    eligible_tracks_by_user = {
        user_id: tracks
        for user_id, tracks in tracks_by_user.items()
        if len(tracks) >= MIN_FINAL_SHARED_TRACKS
    }
    if len(eligible_tracks_by_user) != expected_final_users:
        raise ValueError(
            f"Expected {expected_final_users:,} final users, found "
            f"{len(eligible_tracks_by_user):,}. Review the cohort artifacts."
        )
    return eligible_tracks_by_user


def _validate_training_interactions(
    path: Path,
    permitted_training_users: Set[str],
    development_users: Set[str],
    final_users: Set[str],
    expected_rows: int,
) -> None:
    if permitted_training_users & development_users:
        raise ValueError("Permitted training and development cohorts overlap.")
    if permitted_training_users & final_users:
        raise ValueError("Permitted training and final cohorts overlap.")
    if development_users & final_users:
        raise ValueError("Development and final cohorts overlap.")

    rows = 0
    forbidden_users = development_users | final_users
    with pd.read_csv(
        path,
        usecols=["user_id"],
        dtype={"user_id": "string"},
        encoding="utf-8-sig",
        chunksize=400_000,
        keep_default_na=False,
        skip_blank_lines=False,
    ) as interaction_chunks:
        for chunk in interaction_chunks:
            rows += len(chunk)
            user_ids = _normalize_user_ids(chunk["user_id"], "Training interactions")
            observed_users = set(user_ids)
            if observed_users & forbidden_users:
                raise ValueError(
                    "Training interactions contain development or final users."
                )
            if not observed_users.issubset(permitted_training_users):
                raise ValueError(
                    "Training interactions contain users outside the permitted population."
                )
    if rows != expected_rows:
        raise ValueError(
            "Training interactions do not match their data manifest row count."
        )


def _build_final_candidate_features(
    candidate_pairs: pd.DataFrame,
    contexts: pd.DataFrame,
    catalog: pd.DataFrame,
    training_popularity: pd.DataFrame,
) -> pd.DataFrame:
    candidates_per_user = candidate_pairs.groupby("user_id").size()
    if not candidates_per_user.eq(586).all():
        raise ValueError("Every final user must have exactly 586 candidates.")
    return build_context_feature_rows(
        candidate_pairs,
        contexts,
        catalog,
        training_popularity,
        context_tracks_per_user=FINAL_CONTEXT_TRACKS,
    )


def _rank_final_candidates(
    models: Mapping[str, object],
    model_features: Mapping[str, Sequence[str]],
    candidate_pairs: pd.DataFrame,
    candidate_features: pd.DataFrame,
) -> Dict[str, Dict[str, Sequence[str]]]:
    ranked_by_model: Dict[str, Dict[str, Sequence[str]]] = {
        name: {} for name in models
    }
    candidate_values = candidate_pairs["spotify_id"].to_numpy(dtype=object)
    for user_id, positions in candidate_pairs.groupby(
        "user_id", sort=False
    ).indices.items():
        user_ids_in_candidates = candidate_values[positions]
        for name, model in models.items():
            probabilities = model.predict_proba(
                candidate_features.iloc[positions][model_features[name]]
            )
            if (
                probabilities.ndim != 2
                or probabilities.shape != (len(positions), 2)
                or not np.isfinite(probabilities).all()
                or (probabilities < 0).any()
                or (probabilities > 1).any()
            ):
                raise ValueError(f"{name} returned invalid candidate scores.")
            scores = probabilities[:, 1]
            order = np.lexsort((user_ids_in_candidates, -scores))
            ranked_by_model[name][user_id] = user_ids_in_candidates[order].tolist()
    return ranked_by_model


def _final_runtime_input_paths(
    music_info_path: Path,
    listening_history_path: Path,
    moodweave_visible_path: Path,
    moodweave_music_path: Path,
) -> Dict[str, Path]:
    paths = {
        "music_info_catalog": Path(music_info_path),
        "listening_history": Path(listening_history_path),
        "moodweave_visible_users": Path(moodweave_visible_path),
        "moodweave_music_catalog": Path(moodweave_music_path),
    }
    if set(paths) != set(CONTEXT3_FINAL_RUNTIME_INPUTS):
        raise ValueError("The final integrity runtime inputs are incomplete.")
    return paths


def _validate_final_cohorts_dir(
    datasets_dir: Path, cohorts_dir: Path
) -> Tuple[Path, Path]:
    root = _context3_root(datasets_dir)
    canonical_datasets_dir = root / "datasets"
    canonical_cohorts_dir = root / "cohorts"
    supplied_cohorts_dir = Path(cohorts_dir)
    supplied_absolute = supplied_cohorts_dir.absolute()
    supplied_resolved = supplied_cohorts_dir.resolve()
    canonical_absolute = canonical_cohorts_dir.absolute()
    canonical_resolved = canonical_cohorts_dir.resolve()

    if supplied_absolute != supplied_resolved:
        raise ValueError("The cohort directory must not use symlinked paths.")
    if canonical_absolute != canonical_resolved:
        raise ValueError("The integrity-covered cohort directory must not use symlinks.")
    if supplied_resolved != canonical_resolved:
        raise ValueError(
            "The cohort directory must be the integrity-covered context3_v1 directory."
        )

    required_artifacts = {
        f"cohorts/{filename}" for filename in FINAL_COHORT_FILES
    }
    if not required_artifacts.issubset(CONTEXT3_FINAL_INTEGRITY_ARTIFACTS):
        raise RuntimeError(
            "A cohort input read by the final runner is not integrity-covered."
        )
    for filename in FINAL_COHORT_FILES:
        artifact_path = canonical_cohorts_dir / filename
        if artifact_path.absolute() != artifact_path.resolve():
            raise ValueError("Integrity-covered cohort files must not use symlinks.")

    return canonical_datasets_dir, canonical_cohorts_dir


def initialize_final_integrity_manifest(
    datasets_dir: Path,
    music_info_path: Path,
    listening_history_path: Path,
    moodweave_visible_path: Path,
    moodweave_music_path: Path,
) -> str:
    """Create the final-input sidecar without inspecting the final cohort lock."""
    return initialize_context3_final_integrity_manifest(
        datasets_dir,
        _final_runtime_input_paths(
            music_info_path,
            listening_history_path,
            moodweave_visible_path,
            moodweave_music_path,
        ),
    )


def _paired_user_bootstrap(
    user_metrics: pd.DataFrame,
    primary_model: str,
    secondary_model: str,
    metrics: Sequence[str],
    bootstrap_samples: int,
    seed: int,
) -> pd.DataFrame:
    user_ids = np.sort(user_metrics["user_id"].unique())
    if len(user_ids) == 0:
        raise ValueError("No final users were scored.")
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0, len(user_ids), size=(bootstrap_samples, len(user_ids)), dtype=np.int32
    )
    rows = []

    for metric in metrics:
        paired = user_metrics.pivot(
            index="user_id", columns="Experiment", values=metric
        ).reindex(index=user_ids, columns=[primary_model, secondary_model])
        if paired.isna().any().any():
            raise ValueError(f"Missing paired final-user values for {metric}.")
        differences = (paired[secondary_model] - paired[primary_model]).to_numpy()
        sampled_means = differences[indices].mean(axis=1)
        lower, upper = np.quantile(sampled_means, [0.025, 0.975])
        rows.append(
            {
                "Users": len(user_ids),
                "Metric": metric,
                "Comparison": f"{secondary_model} minus {primary_model}",
                "Observed difference": differences.mean(),
                "95% CI lower": lower,
                "95% CI upper": upper,
            }
        )
    return pd.DataFrame(rows)


def run_final_evaluation(
    datasets_dir: Path,
    cohorts_dir: Path,
    music_info_path: Path,
    listening_history_path: Path,
    moodweave_visible_path: Path,
    moodweave_music_path: Path,
    output_dir: Path,
    *,
    final_cohort_lock_path: Path,
    confirm_final_evaluation: bool = False,
    seed: int = 42,
    bootstrap_samples: int = 10_000,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Score the locked final cohort once and persist aggregate metrics only."""
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(
            f"{output_dir} already exists. The final evaluation is write-once."
        )
    if confirm_final_evaluation is not True:
        raise PermissionError(
            "Set confirm_final_evaluation=True only when the one-time final "
            "evaluation is approved."
        )
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive.")
    datasets_dir, cohorts_dir = _validate_final_cohorts_dir(
        datasets_dir, cohorts_dir
    )
    runtime_input_paths = _final_runtime_input_paths(
        music_info_path,
        listening_history_path,
        moodweave_visible_path,
        moodweave_music_path,
    )
    integrity_manifest_sha256 = verify_context3_integrity(
        datasets_dir,
        integrity_manifest_filename=CONTEXT3_FINAL_INTEGRITY_FILENAME,
        integrity_manifest_version=CONTEXT3_FINAL_INTEGRITY_VERSION,
        artifact_names=CONTEXT3_FINAL_INTEGRITY_ARTIFACTS,
        runtime_input_paths=runtime_input_paths,
    )

    cohort_manifest = json.loads(
        (cohorts_dir / "manifest.json").read_text(encoding="utf-8")
    )
    dataset_manifest = json.loads(
        (datasets_dir / "manifest.json").read_text(encoding="utf-8")
    )
    if (
        dataset_manifest.get("protocol_version") != CONTEXT3_PROTOCOL_VERSION
        or cohort_manifest.get("protocol_version") != CONTEXT3_PROTOCOL_VERSION
    ):
        raise ValueError("Final evaluation requires moodweave-context3-v1 artifacts.")
    if int(cohort_manifest["final_user_count"]) != FINAL_COHORT_USER_COUNT:
        raise ValueError(
            "The cohort manifest does not describe the required 511 final users."
        )
    if int(dataset_manifest.get("seed", -1)) != seed:
        raise ValueError("The final seed must match the frozen context3_v1 seed.")
    if (
        dataset_manifest.get("development_users_in_training_aggregates") is not False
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

    expected_final_users = FINAL_COHORT_USER_COUNT
    training_users = _read_id_set(
        cohorts_dir / "training_user_ids.csv", "user_id", allow_duplicates=False
    )
    if len(training_users) != int(cohort_manifest["training_user_count"]):
        raise ValueError("Training IDs do not match their cohort manifest.")
    training_episode_users = _read_id_set(
        cohorts_dir / "training_episode_user_ids.csv",
        "user_id",
        allow_duplicates=False,
    )
    development_users = _read_id_set(
        cohorts_dir / "development_user_ids.csv",
        "user_id",
        allow_duplicates=False,
    )
    development_assignments = _read_id_set(
        cohorts_dir / "development_assignments.csv",
        "user_id",
        allow_duplicates=True,
    )
    if development_assignments != development_users:
        raise ValueError("Development assignments do not match the development cohort.")
    if training_episode_users - training_users:
        raise ValueError("A training episode user is outside the training population.")
    if len(development_users) != int(cohort_manifest["development_user_count"]):
        raise ValueError("Development assignments do not match their cohort manifest.")
    if len(training_episode_users) != int(
        dataset_manifest["training_episode_user_count"]
    ):
        raise ValueError("Training episode IDs do not match their data manifest.")
    existing_users = _read_id_set(
        moodweave_visible_path, "user_id", allow_duplicates=True
    )
    if training_users & development_users:
        raise ValueError("Cohort IDs overlap; refusing final evaluation.")
    if (
        len(training_users & existing_users)
        != int(cohort_manifest["training_existing_user_count"])
        or not training_episode_users.issubset(existing_users)
        or not development_users.issubset(existing_users)
    ):
        raise ValueError("MoodWeave cohort IDs do not match their prepared assignments.")

    track_to_spotify, source_candidate_ids, _ = (
        read_shared_track_catalog(music_info_path, moodweave_music_path)
    )

    catalog = _read_catalog(datasets_dir / "kaggle_catalog_features.csv")
    candidate_catalog = pd.read_csv(
        datasets_dir / "shared_candidate_catalog.csv",
        dtype={"spotify_id": "string"},
    )
    candidate_values = normalize_cohort_ids(candidate_catalog["spotify_id"])
    if candidate_values.isna().any() or candidate_values.duplicated().any():
        raise ValueError("Shared candidate catalog contains missing or duplicate IDs.")
    candidate_ids = set(candidate_values)
    if len(candidate_catalog) != 589:
        raise ValueError(
            f"Expected 589 shared candidates, found {len(candidate_catalog)}."
        )
    if len(candidate_ids) != int(cohort_manifest["candidate_catalog_size"]):
        raise ValueError("Candidate IDs do not match the cohort manifest.")
    candidate_digest = _candidate_catalog_sha256(sorted(candidate_ids))
    if (
        dataset_manifest.get("candidate_catalog_sha256") != candidate_digest
        or cohort_manifest.get("candidate_catalog_sha256") != candidate_digest
    ):
        raise ValueError("The final candidate catalog digest does not match context3_v1.")
    if candidate_ids != source_candidate_ids:
        raise ValueError("Prepared candidates do not match the source shared catalog.")
    if not candidate_ids.issubset(set(catalog["spotify_id"])):
        raise ValueError("A shared candidate is missing Kaggle catalog features.")

    protected_users = training_users | development_users | existing_users
    tracks_by_user = _collect_final_track_plays(
        track_to_spotify=track_to_spotify,
        listening_history_path=Path(listening_history_path),
        candidate_ids=candidate_ids,
        protected_user_ids=protected_users,
        expected_final_users=expected_final_users,
    )
    final_cohort_lock_path = _validate_external_lock_path(final_cohort_lock_path)
    lock_verification = _verify_final_cohort_lock(
        final_cohort_lock_path, tracks_by_user
    )
    if lock_verification.get("final_lock_verified") is not True:
        raise PermissionError("Final cohort lock verification did not succeed.")
    final_users = set(tracks_by_user)
    if final_users & protected_users:
        raise AssertionError("A final user overlaps a protected training cohort.")
    if len(final_users) != expected_final_users:
        raise ValueError("The reconstructed final cohort has an unexpected size.")

    context, targets = assign_final_contexts_and_targets(tracks_by_user, seed=seed)
    if set(context["user_id"]) != final_users:
        raise ValueError("Final contexts do not cover the expected users.")
    if (
        context.duplicated(["user_id", "spotify_id"]).any()
        or not context.groupby("user_id").size().eq(FINAL_CONTEXT_TRACKS).all()
    ):
        raise ValueError("Final users must have exactly three unique context tracks.")
    if not set(context["spotify_id"]).issubset(candidate_ids):
        raise ValueError("A final context is outside the shared candidate catalog.")

    _validate_training_interactions(
        datasets_dir / "training_interactions.csv",
        permitted_training_users=training_users,
        development_users=development_users,
        final_users=final_users,
        expected_rows=int(dataset_manifest["training_interaction_rows"]),
    )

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
    for frame, label in [
        (training_context, "training context"),
        (training_targets, "training targets"),
        (training_examples, "training examples"),
    ]:
        if not {"user_id", "spotify_id"}.issubset(frame.columns):
            raise ValueError(f"The prepared {label} has an unexpected schema.")
        frame["user_id"] = _normalize_user_ids(frame["user_id"], label)
        frame["spotify_id"] = _clean_text(frame["spotify_id"])
        if frame["spotify_id"].isna().any():
            raise ValueError(f"The prepared {label} contains missing track IDs.")
        if not set(frame["user_id"]).issubset(training_episode_users):
            raise ValueError(f"The prepared {label} contains non-episode users.")
        if set(frame["user_id"]) & (development_users | final_users):
            raise ValueError(f"The prepared {label} contains development or final users.")

    if "play_count" not in training_context or "play_count" not in training_targets:
        raise ValueError("Prepared training histories lack play counts.")
    for frame, label in [
        (training_context, "training context"),
        (training_targets, "training targets"),
    ]:
        frame["play_count"] = pd.to_numeric(frame["play_count"], errors="coerce")
        if (
            frame["play_count"].isna().any()
            or not np.isfinite(frame["play_count"]).all()
            or frame["play_count"].le(0).any()
            or frame.duplicated(["user_id", "spotify_id"]).any()
        ):
            raise ValueError(f"The prepared {label} contains invalid rows.")

    training_context_counts = training_context.groupby("user_id").size()
    if (
        set(training_context_counts.index) != training_episode_users
        or not training_context_counts.eq(FINAL_CONTEXT_TRACKS).all()
        or len(training_context) != int(dataset_manifest["training_context_rows"])
    ):
        raise ValueError("Every training episode must have exactly three contexts.")
    if (
        set(training_targets["user_id"]) != training_episode_users
        or len(training_targets) != int(dataset_manifest["training_target_rows"])
    ):
        raise ValueError("Training targets do not match the episode users.")
    training_context_pairs = set(
        zip(training_context["user_id"], training_context["spotify_id"])
    )
    training_target_pairs = set(
        zip(training_targets["user_id"], training_targets["spotify_id"])
    )
    if training_context_pairs & training_target_pairs:
        raise ValueError("A training target appears in its user's context.")
    if not (
        set(training_context["spotify_id"]) | set(training_targets["spotify_id"])
    ).issubset(candidate_ids):
        raise ValueError("A prepared training history is outside the shared catalog.")

    required_example_columns = {
        "label",
        "target_play_count",
        "history_target_play_count",
    }
    if not required_example_columns.issubset(training_examples.columns):
        raise ValueError("Prepared training examples lack required labels or counts.")
    training_examples["label"] = pd.to_numeric(
        training_examples["label"], errors="coerce"
    )
    for column in ["target_play_count", "history_target_play_count"]:
        training_examples[column] = pd.to_numeric(
            training_examples[column], errors="coerce"
        )
    if (
        training_examples[["label", "target_play_count", "history_target_play_count"]]
        .isna()
        .any()
        .any()
        or set(training_examples["label"].unique()) != {0, 1}
        or training_examples.duplicated(["user_id", "spotify_id"]).any()
    ):
        raise ValueError("Prepared training examples contain invalid rows.")
    if set(training_examples["user_id"]) != training_episode_users:
        raise ValueError("Prepared training examples do not cover the episode users.")
    positive_examples = training_examples.loc[
        training_examples["label"].eq(1), ["user_id", "spotify_id"]
    ]
    negative_examples = training_examples.loc[
        training_examples["label"].eq(0), ["user_id", "spotify_id"]
    ]
    if set(zip(positive_examples["user_id"], positive_examples["spotify_id"])) != (
        training_target_pairs
    ):
        raise ValueError("Training positives do not match prepared episode targets.")
    negative_pairs = set(
        zip(negative_examples["user_id"], negative_examples["spotify_id"])
    )
    if negative_pairs & (training_context_pairs | training_target_pairs):
        raise ValueError("A training negative is an observed user track.")
    if not set(training_examples["spotify_id"]).issubset(candidate_ids):
        raise ValueError("A prepared training example is outside the shared catalog.")
    if (
        int(training_examples["label"].eq(1).sum())
        != int(dataset_manifest["training_positive_pairs"])
        or int(training_examples["label"].eq(0).sum())
        != int(dataset_manifest["training_negative_pairs"])
    ):
        raise ValueError("Prepared training examples do not match the data manifest.")

    if (
        not {"spotify_id", "item_total_plays"}.issubset(item_popularity.columns)
    ):
        raise ValueError("Training-only popularity does not match the shared catalog.")
    item_popularity["spotify_id"] = _clean_text(item_popularity["spotify_id"])
    if (
        item_popularity["spotify_id"].isna().any()
        or item_popularity["spotify_id"].duplicated().any()
        or set(item_popularity["spotify_id"]) != candidate_ids
    ):
        raise ValueError("Training-only popularity does not match the shared catalog.")
    item_popularity["item_total_plays"] = pd.to_numeric(
        item_popularity["item_total_plays"], errors="coerce"
    )
    if (
        item_popularity["item_total_plays"].isna().any()
        or not np.isfinite(item_popularity["item_total_plays"]).all()
        or item_popularity["item_total_plays"].lt(0).any()
    ):
        raise ValueError("Training-only popularity contains invalid counts.")

    training_features = build_context_feature_rows(
        training_examples,
        training_context,
        catalog,
        item_popularity,
        context_tracks_per_user=FINAL_CONTEXT_TRACKS,
    )
    labels = training_examples["label"].to_numpy(dtype=np.int8)
    model_features = {
        E1_NAME: E1_FEATURES,
        E2_NAME: E2_FEATURES,
    }
    models = {
        E1_NAME: _make_hgb_pipeline(),
        E2_NAME: _make_hgb_pipeline(),
    }
    for name, model in models.items():
        columns = model_features[name]
        if not set(columns).issubset(training_features.columns):
            raise ValueError(f"Training features are incomplete for {name}.")
        model.fit(training_features[columns], labels)

    candidate_pairs = build_development_candidates(
        sorted(final_users), context, sorted(candidate_ids)
    )
    candidate_features = _build_final_candidate_features(
        candidate_pairs,
        context,
        catalog,
        item_popularity,
    )
    if len(candidate_pairs) != len(final_users) * 586:
        raise ValueError("Final candidates do not match the 586-per-user protocol.")
    ranked_by_model = _rank_final_candidates(
        models, model_features, candidate_pairs, candidate_features
    )

    # Held-out targets are first consulted after all model rankings are fixed.
    target_by_user = targets.groupby("user_id")["spotify_id"].agg(list).map(set).to_dict()
    if set(target_by_user) != final_users or any(not values for values in target_by_user.values()):
        raise ValueError("Every final user must have at least one held-out target.")
    context_pairs = set(zip(context["user_id"], context["spotify_id"]))
    target_pairs = set(zip(targets["user_id"], targets["spotify_id"]))
    if context_pairs & target_pairs:
        raise ValueError("A held-out final target appears in context.")
    if not (set(context["spotify_id"]) | set(targets["spotify_id"])).issubset(
        candidate_ids
    ):
        raise ValueError("A final assignment is outside the shared candidate set.")
    candidates_by_user = (
        candidate_pairs.groupby("user_id")["spotify_id"].agg(set).to_dict()
    )
    if any(
        not target_by_user[user_id].issubset(candidates_by_user[user_id])
        for user_id in final_users
    ):
        raise ValueError("A held-out target is missing from its candidate set.")

    user_metric_rows = []
    for user_id in sorted(final_users):
        for model_name in models:
            row = {
                "user_id": user_id,
                "Experiment": model_name,
            }
            row.update(
                multi_target_ranking_metrics(
                    ranked_by_model[model_name][user_id], target_by_user[user_id]
                )
            )
            user_metric_rows.append(row)

    user_metrics = pd.DataFrame(user_metric_rows)
    if len(user_metrics) != len(final_users) * len(models):
        raise ValueError("Final scoring did not produce one row per user and model.")
    metric_names = [
        f"Precision@{EVALUATION_K}",
        f"Recall@{EVALUATION_K}",
        f"Hit Rate@{EVALUATION_K}",
        f"NDCG@{EVALUATION_K}",
    ]
    final_metrics = (
        user_metrics.groupby("Experiment", sort=False)[metric_names]
        .mean()
        .assign(Users=len(final_users))
        .reset_index()
    )
    bootstrap_summary = _paired_user_bootstrap(
        user_metrics,
        primary_model=E1_NAME,
        secondary_model=E2_NAME,
        metrics=metric_names,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    manifest: Dict[str, object] = {
        "protocol_version": CONTEXT3_PROTOCOL_VERSION,
        "candidate_catalog_sha256": candidate_digest,
        "integrity_manifest_sha256": integrity_manifest_sha256,
        "integrity_manifest_version": CONTEXT3_FINAL_INTEGRITY_VERSION,
        "final_user_count": len(final_users),
        "candidate_items": len(candidate_ids),
        "candidate_items_per_final_user": 586,
        "context_tracks_per_user": FINAL_CONTEXT_TRACKS,
        "held_out_targets": "all remaining shared-catalog tracks",
        "positive_relevance": "binary",
        "models_compared": [E1_NAME, E2_NAME],
        "primary_metric": f"Hit Rate@{EVALUATION_K}",
        "secondary_metric": f"NDCG@{EVALUATION_K}",
        "training_episode_user_count": len(training_episode_users),
        "training_positive_pairs": int(training_examples["label"].eq(1).sum()),
        "training_negative_pairs": int(training_examples["label"].eq(0).sum()),
        "training_seed": seed,
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": seed,
        "integrity_verified": True,
        "integrity_verification_status": "verified",
        "final_lock_read": True,
        "final_lock_verification_status": "verified",
        **lock_verification,
        "final_history_read": True,
        "final_cohort_scored": True,
        "final_user_ids_saved": False,
        "final_assignments_saved": False,
        "per_user_metrics_saved": False,
        "models_saved": False,
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=".kaggle-final-evaluation-", dir=str(output_dir.parent))
    )
    try:
        final_metrics.to_csv(staging_dir / "final_metrics.csv", index=False)
        bootstrap_summary.to_csv(
            staging_dir / "paired_bootstrap_summary.csv", index=False
        )
        (staging_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staging_dir.rename(output_dir)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

    return final_metrics, bootstrap_summary, manifest
