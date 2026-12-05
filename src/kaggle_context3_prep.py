"""Prepare versioned three-context Kaggle experiment artifacts."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence, Set, Tuple

import pandas as pd

from src.kaggle_cohort_utils import normalize_cohort_ids


PROTOCOL_VERSION = "moodweave-context3-v1"
COHORT_SELECTION_SEED = 42
CONTEXT_TRACKS = 3
DEVELOPMENT_USER_COUNT = 1_000
TRAINING_EPISODE_USER_COUNT = 4_080
ELIGIBLE_EXISTING_USER_COUNT = 5_080
FINAL_USER_COUNT = 511
CANDIDATE_COUNT = 589
NEGATIVES_PER_POSITIVE = 1


def _normalize(values: pd.Series, label: str) -> pd.Series:
    normalized = normalize_cohort_ids(values)
    invalid = normalized.isna() | normalized.str.casefold().isin(
        {"nan", "none", "null", "n/a"}
    )
    if invalid.any():
        raise ValueError(f"{label} contains missing or invalid identifiers.")
    return normalized


def _read_id_set(path: Path, column: str) -> Set[str]:
    values = pd.read_csv(path, usecols=[column], dtype={column: "string"})[column]
    normalized = _normalize(values, path.name)
    if normalized.duplicated().any():
        raise ValueError(f"{path.name} contains duplicate identifiers.")
    return set(normalized)


def _hash_rank(purpose: str, seed: int, *values: str) -> bytes:
    payload = "\0".join((purpose, str(seed), *values)).encode("utf-8")
    return hashlib.sha256(payload).digest()


def _candidate_digest(candidate_ids: Iterable[str]) -> str:
    canonical = "\n".join(sorted(candidate_ids)) + "\n"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def select_development_users(
    eligible_user_ids: Iterable[str],
    user_count: int = DEVELOPMENT_USER_COUNT,
    seed: int = COHORT_SELECTION_SEED,
) -> Set[str]:
    """Select a stable hash-ranked subset without exposing selection IDs."""
    users = set(eligible_user_ids)
    if user_count < 1 or user_count >= len(users):
        raise ValueError("Development size must leave eligible training users.")
    return set(
        sorted(
            users,
            key=lambda user_id: _hash_rank(
                "development-user", seed, user_id
            ),
        )[:user_count]
    )


def _read_json(path: Path) -> Dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object.")
    return value


def assign_contexts_and_targets(
    tracks_by_user: Mapping[str, Mapping[str, float]],
    users: Iterable[str],
    seed: int = COHORT_SELECTION_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Assign three hash-ranked contexts and all remaining tracks as targets."""
    context_rows = []
    target_rows = []
    for user_id in sorted(users):
        tracks = tracks_by_user.get(user_id, {})
        if len(tracks) <= CONTEXT_TRACKS:
            raise ValueError("Every episode user needs at least four distinct tracks.")
        if any(not track_id or play_count <= 0 for track_id, play_count in tracks.items()):
            raise ValueError("Episode tracks need IDs and positive play counts.")
        ranked = sorted(
            tracks.items(),
            key=lambda item: _hash_rank("context", seed, user_id, item[0]),
        )
        context_rows.extend(
            {
                "user_id": user_id,
                "spotify_id": spotify_id,
                "play_count": play_count,
            }
            for spotify_id, play_count in ranked[:CONTEXT_TRACKS]
        )
        target_rows.extend(
            {
                "user_id": user_id,
                "spotify_id": spotify_id,
                "play_count": play_count,
            }
            for spotify_id, play_count in ranked[CONTEXT_TRACKS:]
        )
    contexts = pd.DataFrame(
        context_rows, columns=["user_id", "spotify_id", "play_count"]
    )
    targets = pd.DataFrame(
        target_rows, columns=["user_id", "spotify_id", "play_count"]
    )
    return contexts, targets


def build_training_examples(
    contexts: pd.DataFrame,
    targets: pd.DataFrame,
    candidate_ids: Sequence[str],
    *,
    seed: int = COHORT_SELECTION_SEED,
    negatives_per_positive: int = NEGATIVES_PER_POSITIVE,
) -> pd.DataFrame:
    """Pair every target with unique, unobserved shared-catalog negatives."""
    if negatives_per_positive < 1:
        raise ValueError("The negative ratio must be positive.")
    normalized_candidates = _normalize(
        pd.Series(list(candidate_ids), dtype="string"), "Shared catalog"
    )
    if normalized_candidates.duplicated().any():
        raise ValueError("Candidate IDs must be unique.")
    candidates = set(normalized_candidates)

    required_context = {"user_id", "spotify_id", "play_count"}
    required_target = {"user_id", "spotify_id", "play_count"}
    if not required_context.issubset(contexts.columns):
        raise ValueError("Training contexts have an unexpected schema.")
    if not required_target.issubset(targets.columns):
        raise ValueError("Training targets have an unexpected schema.")

    context_rows = contexts[
        ["user_id", "spotify_id", "play_count"]
    ].copy()
    target_rows = targets[
        ["user_id", "spotify_id", "play_count"]
    ].copy()
    for frame, label in [
        (context_rows, "Training contexts"),
        (target_rows, "Training targets"),
    ]:
        frame["user_id"] = _normalize(frame["user_id"], label)
        frame["spotify_id"] = _normalize(frame["spotify_id"], label)
        frame["play_count"] = pd.to_numeric(frame["play_count"], errors="coerce")
        if frame["play_count"].isna().any() or frame["play_count"].le(0).any():
            raise ValueError(f"{label} contain invalid play counts.")
        if frame.duplicated(["user_id", "spotify_id"]).any():
            raise ValueError(f"{label} contain duplicate user-track pairs.")
        if not set(frame["spotify_id"]).issubset(candidates):
            raise ValueError(f"{label} contain tracks outside the shared catalog.")

    context_pairs = context_rows[["user_id", "spotify_id"]]
    target_pairs = target_rows[["user_id", "spotify_id"]]
    context_by_user = context_pairs.groupby("user_id")["spotify_id"].apply(set).to_dict()
    target_by_user = target_pairs.groupby("user_id")["spotify_id"].apply(set).to_dict()
    users = set(context_by_user)
    if users != set(target_by_user):
        raise ValueError("Every episode user needs contexts and positive targets.")
    if (context_pairs.groupby("user_id").size() != CONTEXT_TRACKS).any():
        raise ValueError("Every episode user must have exactly three contexts.")
    if set(zip(context_pairs["user_id"], context_pairs["spotify_id"])) & set(
        zip(target_pairs["user_id"], target_pairs["spotify_id"])
    ):
        raise ValueError("A positive target appears in context.")

    target_counts = target_rows.set_index(["user_id", "spotify_id"])["play_count"]
    rows = []
    for user_id in sorted(users):
        observed = context_by_user[user_id] | target_by_user[user_id]
        if not observed.issubset(candidates):
            raise ValueError("Observed tracks are outside the shared catalog.")
        negatives = candidates - observed
        negative_count = len(target_by_user[user_id]) * negatives_per_positive
        if len(negatives) < negative_count:
            raise ValueError("Not enough unique unseen candidates for negatives.")

        for spotify_id in sorted(target_by_user[user_id]):
            rows.append(
                {
                    "user_id": user_id,
                    "spotify_id": spotify_id,
                    "label": 1,
                    "target_play_count": float(target_counts.loc[(user_id, spotify_id)]),
                    "history_target_play_count": 0.0,
                }
            )
        selected_negatives = sorted(
            negatives,
            key=lambda spotify_id: _hash_rank(
                "negative", seed, user_id, spotify_id
            ),
        )[:negative_count]
        rows.extend(
            {
                "user_id": user_id,
                "spotify_id": spotify_id,
                "label": 0,
                "target_play_count": 0.0,
                "history_target_play_count": 0.0,
            }
            for spotify_id in selected_negatives
        )

    examples = pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "spotify_id",
            "label",
            "target_play_count",
            "history_target_play_count",
        ],
    )
    if examples.duplicated(["user_id", "spotify_id"]).any():
        raise AssertionError("Training examples contain duplicate user-track pairs.")
    return examples.sort_values(
        ["user_id", "label", "spotify_id"], kind="mergesort"
    ).reset_index(drop=True)


def build_candidate_pairs(
    users: Sequence[str],
    contexts: pd.DataFrame,
    candidate_ids: Sequence[str],
    *,
    expected_candidate_count: int = CANDIDATE_COUNT,
) -> pd.DataFrame:
    """Build the fixed catalog minus each user's three contexts."""
    normalized_candidates = _normalize(
        pd.Series(list(candidate_ids), dtype="string"), "Shared catalog"
    )
    if normalized_candidates.duplicated().any():
        raise ValueError("Shared catalog contains duplicate IDs.")
    candidates = sorted(normalized_candidates)
    if len(candidates) != expected_candidate_count:
        raise ValueError("The shared catalog has an unexpected size.")
    normalized_users = _normalize(
        pd.Series(list(users), dtype="string"), "Development users"
    )
    if normalized_users.duplicated().any():
        raise ValueError("Development users contain duplicate IDs.")
    users = sorted(normalized_users)
    context = contexts[["user_id", "spotify_id"]].copy()
    context["user_id"] = _normalize(context["user_id"], "Development contexts")
    context["spotify_id"] = _normalize(context["spotify_id"], "Development contexts")
    if context.duplicated(["user_id", "spotify_id"]).any():
        raise ValueError("Development contexts contain duplicate user-track pairs.")
    counts = context.groupby("user_id").size()
    if not counts.eq(CONTEXT_TRACKS).all() or set(counts.index) != set(users):
        raise ValueError("Each development user must have exactly three contexts.")
    if not set(context["spotify_id"]).issubset(candidates):
        raise ValueError("A development context is outside the shared catalog.")

    seen_by_user = context.groupby("user_id")["spotify_id"].apply(set).to_dict()
    rows = [
        {"user_id": user_id, "spotify_id": spotify_id}
        for user_id in sorted(users)
        for spotify_id in candidates
        if spotify_id not in seen_by_user[user_id]
    ]
    result = pd.DataFrame(rows, columns=["user_id", "spotify_id"])
    per_user = result.groupby("user_id").size()
    if not per_user.eq(expected_candidate_count - CONTEXT_TRACKS).all():
        raise AssertionError("A development user has an unexpected candidate count.")
    return result


def prepare_context3_artifacts(
    source_cohorts_dir: Path,
    source_datasets_dir: Path,
    output_root: Path,
    *,
    development_user_count: int = DEVELOPMENT_USER_COUNT,
    expected_training_episode_users: int = TRAINING_EPISODE_USER_COUNT,
    expected_eligible_existing_users: int = ELIGIBLE_EXISTING_USER_COUNT,
    expected_final_user_count: int = FINAL_USER_COUNT,
    expected_source_development_users: int = 2_364,
    expected_candidate_count: int = CANDIDATE_COUNT,
    seed: int = COHORT_SELECTION_SEED,
    negatives_per_positive: int = NEGATIVES_PER_POSITIVE,
    chunksize: int = 400_000,
) -> Dict[str, Dict[str, object]]:
    """Create new, write-once cohort and dataset artifacts for context-3 work."""
    source_cohorts_dir = Path(source_cohorts_dir)
    source_datasets_dir = Path(source_datasets_dir)
    output_root = Path(output_root).resolve()
    if output_root.exists():
        raise FileExistsError("The versioned context-3 output already exists.")
    if chunksize < 1:
        raise ValueError("chunksize must be positive.")

    source_cohort_manifest = _read_json(source_cohorts_dir / "manifest.json")
    source_dataset_manifest = _read_json(source_datasets_dir / "manifest.json")
    if int(source_cohort_manifest.get("final_user_count", -1)) != expected_final_user_count:
        raise ValueError("The source cohort manifest has an unexpected final size.")
    if int(source_cohort_manifest.get("development_user_count", -1)) != (
        expected_source_development_users
    ):
        raise ValueError("The source cohort manifest has an unexpected old development size.")
    if int(source_cohort_manifest.get("candidate_catalog_size", -1)) != (
        expected_candidate_count
    ):
        raise ValueError("The source cohort manifest has an unexpected catalog size.")
    overlap_keys = (
        "training_development_overlap",
        "training_final_overlap",
        "development_final_overlap",
        "existing_users_development_overlap",
        "existing_users_final_overlap",
    )
    if any(int(source_cohort_manifest.get(key, -1)) != 0 for key in overlap_keys):
        raise ValueError("The source cohort manifest does not prove zero aggregate overlap.")

    source_training_users = _read_id_set(
        source_cohorts_dir / "training_user_ids.csv", "user_id"
    )
    if len(source_training_users) != int(source_cohort_manifest["training_user_count"]):
        raise ValueError("Source training IDs do not match their aggregate manifest.")
    old_development = pd.read_csv(
        source_cohorts_dir / "development_assignments.csv",
        usecols=["user_id"],
        dtype={"user_id": "string"},
    )
    old_development_users = set(
        _normalize(old_development["user_id"], "Source development assignments")
    )
    if len(old_development_users) != int(
        source_cohort_manifest["development_user_count"]
    ):
        raise ValueError("Source development IDs do not match their manifest.")
    if source_training_users & old_development_users:
        raise ValueError("Source training and development IDs overlap.")

    candidate_frame = pd.read_csv(
        source_datasets_dir / "shared_candidate_catalog.csv",
        usecols=["spotify_id"],
        dtype={"spotify_id": "string"},
    )
    candidate_values = _normalize(candidate_frame["spotify_id"], "Shared catalog")
    if candidate_values.duplicated().any():
        raise ValueError("The shared catalog contains duplicate IDs.")
    candidate_ids = set(candidate_values)
    if len(candidate_ids) != expected_candidate_count:
        raise ValueError("The shared catalog has an unexpected size.")
    catalog_digest = _candidate_digest(candidate_ids)

    source_interactions_path = source_datasets_dir / "training_interactions.csv"
    legacy_tracks: Dict[str, Dict[str, float]] = defaultdict(dict)
    legacy_users: Set[str] = set()
    observed_kaggle_users: Set[str] = set()
    source_counts: Counter = Counter()
    source_rows = 0

    for chunk in pd.read_csv(
        source_interactions_path,
        usecols=["user_id", "spotify_id", "play_count", "source"],
        dtype={"user_id": "string", "spotify_id": "string", "source": "string"},
        encoding="utf-8-sig",
        chunksize=chunksize,
    ):
        source_rows += len(chunk)
        chunk["user_id"] = _normalize(chunk["user_id"], "Training interactions")
        chunk["spotify_id"] = _normalize(chunk["spotify_id"], "Training interactions")
        chunk["source"] = _normalize(chunk["source"], "Training interaction source")
        chunk["play_count"] = pd.to_numeric(chunk["play_count"], errors="coerce")
        if chunk["play_count"].isna().any() or chunk["play_count"].le(0).any():
            raise ValueError("Training interactions contain invalid play counts.")
        if not set(chunk["source"]).issubset({"kaggle", "moodweave_visible"}):
            raise ValueError("Training interactions contain an unknown source.")
        if chunk["user_id"].isin(old_development_users).any():
            raise ValueError("An old development user appears in source training data.")

        kaggle_mask = chunk["source"].eq("kaggle")
        kaggle_ids = set(chunk.loc[kaggle_mask, "user_id"])
        if not kaggle_ids.issubset(source_training_users):
            raise ValueError("Kaggle training rows contain an unauthorized user.")
        observed_kaggle_users.update(kaggle_ids)
        source_counts["kaggle"] += int(kaggle_mask.sum())

        legacy_mask = chunk["source"].eq("moodweave_visible")
        legacy_ids = set(chunk.loc[legacy_mask, "user_id"])
        if legacy_ids & source_training_users:
            raise ValueError("Legacy and Kaggle training user cohorts overlap.")
        legacy_users.update(legacy_ids)
        source_counts["moodweave_visible"] += int(legacy_mask.sum())

        selected = chunk.loc[
            legacy_mask & chunk["spotify_id"].isin(candidate_ids),
            ["user_id", "spotify_id", "play_count"],
        ]
        if not selected.empty:
            grouped = selected.groupby(
                ["user_id", "spotify_id"], as_index=False, sort=False
            )["play_count"].sum()
            for user_id, spotify_id, play_count in grouped.itertuples(
                index=False, name=None
            ):
                user_tracks = legacy_tracks[str(user_id)]
                user_tracks[str(spotify_id)] = (
                    user_tracks.get(str(spotify_id), 0.0) + float(play_count)
                )

    if source_rows != int(source_dataset_manifest["training_interaction_rows_total"]):
        raise ValueError("Source training rows do not match their manifest.")
    if source_counts["kaggle"] != int(source_dataset_manifest["kaggle_training_rows"]):
        raise ValueError("Kaggle training rows do not match their manifest.")
    if source_counts["moodweave_visible"] != int(
        source_dataset_manifest["legacy_training_pairs"]
    ):
        raise ValueError("Legacy training rows do not match their manifest.")
    if len(observed_kaggle_users) != int(
        source_dataset_manifest["kaggle_training_users_with_interactions"]
    ):
        raise ValueError("Kaggle training-user count does not match its manifest.")
    if len(legacy_users) != int(source_dataset_manifest["legacy_training_users"]):
        raise ValueError("Legacy training-user count does not match its manifest.")

    eligible_users = {
        user_id for user_id, tracks in legacy_tracks.items()
        if len(tracks) >= CONTEXT_TRACKS + 1
    }
    if len(eligible_users) != expected_eligible_existing_users:
        raise ValueError("Eligible existing-user count differs from the approved cohort.")
    if development_user_count < 1 or development_user_count >= len(eligible_users):
        raise ValueError("Development size must leave eligible training users.")

    development_users = select_development_users(
        eligible_users, development_user_count, seed
    )
    training_episode_users = eligible_users - development_users
    if len(training_episode_users) != expected_training_episode_users:
        raise ValueError("Training episode-user count differs from the approved split.")
    if training_episode_users & development_users:
        raise AssertionError("Training and development users overlap.")
    if (training_episode_users | development_users) - legacy_users:
        raise AssertionError("An episode user is absent from the existing-user source.")
    if development_users & source_training_users:
        raise ValueError("A development user overlaps Kaggle training users.")

    training_context, training_targets = assign_contexts_and_targets(
        legacy_tracks, training_episode_users, seed=seed
    )
    development_context, development_targets_with_counts = assign_contexts_and_targets(
        legacy_tracks, development_users, seed=seed
    )
    training_examples = build_training_examples(
        training_context,
        training_targets,
        sorted(candidate_ids),
        seed=seed,
        negatives_per_positive=negatives_per_positive,
    )
    development_targets = development_targets_with_counts[
        ["user_id", "spotify_id"]
    ].copy()
    development_candidates = build_candidate_pairs(
        sorted(development_users),
        development_context,
        sorted(candidate_ids),
        expected_candidate_count=expected_candidate_count,
    )
    development_target_pairs = set(
        zip(development_targets["user_id"], development_targets["spotify_id"])
    )
    development_candidate_pairs = set(
        zip(development_candidates["user_id"], development_candidates["spotify_id"])
    )
    if not development_target_pairs.issubset(development_candidate_pairs):
        raise AssertionError("A held-out development target is absent from candidates.")

    training_user_ids = source_training_users | (legacy_users - development_users)
    if training_user_ids & development_users:
        raise AssertionError("Normalized training and development cohorts overlap.")
    if len(training_context["user_id"].unique()) != expected_training_episode_users:
        raise AssertionError("Training contexts do not cover all episode users.")
    if len(development_context["user_id"].unique()) != development_user_count:
        raise AssertionError("Development contexts do not cover all selected users.")

    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(
        tempfile.mkdtemp(prefix=".context3-v1-", dir=str(output_root.parent))
    )
    cohorts_dir = staging_root / "cohorts"
    datasets_dir = staging_root / "datasets"
    cohorts_dir.mkdir()
    datasets_dir.mkdir()
    try:
        pd.DataFrame({"user_id": sorted(training_user_ids)}).to_csv(
            cohorts_dir / "training_user_ids.csv", index=False
        )
        pd.DataFrame({"user_id": sorted(training_episode_users)}).to_csv(
            cohorts_dir / "training_episode_user_ids.csv", index=False
        )
        pd.DataFrame({"user_id": sorted(development_users)}).to_csv(
            cohorts_dir / "development_user_ids.csv", index=False
        )
        development_assignments = pd.concat(
            [
                development_context[["user_id", "spotify_id"]].assign(role="context"),
                development_targets.assign(role="target"),
            ],
            ignore_index=True,
        ).sort_values(["user_id", "role", "spotify_id"], kind="mergesort")
        development_assignments.to_csv(
            cohorts_dir / "development_assignments.csv", index=False
        )

        shutil.copyfile(
            source_datasets_dir / "kaggle_catalog_features.csv",
            datasets_dir / "kaggle_catalog_features.csv",
        )
        shutil.copyfile(
            source_datasets_dir / "shared_candidate_catalog.csv",
            datasets_dir / "shared_candidate_catalog.csv",
        )

        popularity: Dict[str, float] = {spotify_id: 0.0 for spotify_id in candidate_ids}
        output_interactions = datasets_dir / "training_interactions.csv"
        first_output_chunk = True
        output_rows = 0
        removed_development_rows = 0
        output_source_counts: Counter = Counter()
        for chunk in pd.read_csv(
            source_interactions_path,
            usecols=["user_id", "spotify_id", "play_count", "source"],
            dtype={"user_id": "string", "spotify_id": "string", "source": "string"},
            encoding="utf-8-sig",
            chunksize=chunksize,
        ):
            chunk["user_id"] = _normalize(chunk["user_id"], "Training interactions")
            chunk["spotify_id"] = _normalize(chunk["spotify_id"], "Training interactions")
            chunk["source"] = _normalize(chunk["source"], "Training interaction source")
            chunk["play_count"] = pd.to_numeric(chunk["play_count"], errors="raise")
            dev_mask = chunk["user_id"].isin(development_users)
            removed_development_rows += int(dev_mask.sum())
            kept = chunk.loc[~dev_mask].copy()
            if not kept.empty:
                kept.to_csv(
                    output_interactions,
                    mode="a",
                    header=first_output_chunk,
                    index=False,
                )
                first_output_chunk = False
                output_rows += len(kept)
                output_source_counts.update(kept["source"].value_counts().to_dict())
                candidate_rows = kept[kept["spotify_id"].isin(candidate_ids)]
                if not candidate_rows.empty:
                    sums = candidate_rows.groupby("spotify_id")["play_count"].sum()
                    for spotify_id, play_count in sums.items():
                        popularity[str(spotify_id)] += float(play_count)
        if first_output_chunk:
            raise ValueError("No training interactions remain after development holdout.")

        training_context.to_csv(datasets_dir / "training_context.csv", index=False)
        training_targets.to_csv(datasets_dir / "training_targets.csv", index=False)
        training_examples.to_csv(datasets_dir / "training_examples.csv", index=False)
        development_context.to_csv(datasets_dir / "development_context.csv", index=False)
        development_targets.to_csv(datasets_dir / "development_targets.csv", index=False)
        pd.DataFrame(
            [
                {"spotify_id": spotify_id, "item_total_plays": popularity[spotify_id]}
                for spotify_id in sorted(candidate_ids)
            ]
        ).to_csv(datasets_dir / "training_item_popularity.csv", index=False)

        training_positive_pairs = int(training_examples["label"].eq(1).sum())
        training_negative_pairs = int(training_examples["label"].eq(0).sum())
        development_positive_pairs = len(development_targets)
        cohort_manifest = {
            "protocol_version": PROTOCOL_VERSION,
            "seed": seed,
            "development_selection": "ascending SHA-256 rank of protocol, seed, normalized user ID",
            "context_assignment": "ascending SHA-256 rank of seed, normalized user ID, Spotify ID",
            "candidate_catalog_size": len(candidate_ids),
            "candidate_catalog_sha256": catalog_digest,
            "training_kaggle_user_count": len(source_training_users),
            "training_existing_user_count": len(legacy_users - development_users),
            "training_user_count": len(training_user_ids),
            "training_episode_user_count": len(training_episode_users),
            "training_positive_pairs": training_positive_pairs,
            "development_user_count": len(development_users),
            "development_positive_pairs": development_positive_pairs,
            "final_user_count": expected_final_user_count,
            "final_membership_changed": False,
            "final_membership_read": False,
            "training_development_overlap": 0,
            "training_final_overlap": 0,
            "development_final_overlap": 0,
            "final_disjointness_basis": "inherited zero-overlap guarantees from unchanged source cohort manifest",
        }
        dataset_manifest = {
            **cohort_manifest,
            "training_interaction_rows": output_rows,
            "development_interaction_rows_excluded": removed_development_rows,
            "training_kaggle_rows": int(output_source_counts["kaggle"]),
            "training_existing_rows": int(output_source_counts["moodweave_visible"]),
            "training_positive_pairs": training_positive_pairs,
            "training_negative_pairs": training_negative_pairs,
            "negatives_per_positive": negatives_per_positive,
            "training_context_rows": len(training_context),
            "training_target_rows": len(training_targets),
            "development_context_rows": len(development_context),
            "development_target_rows": development_positive_pairs,
            "development_candidate_pairs_per_user": expected_candidate_count - CONTEXT_TRACKS,
            "development_candidate_pairs": len(development_candidates),
            "development_targets_in_candidates": True,
            "development_users_in_training_aggregates": False,
            "models_trained": False,
            "development_scored": False,
            "final_cohort_scored": False,
        }
        (cohorts_dir / "manifest.json").write_text(
            json.dumps(cohort_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (datasets_dir / "manifest.json").write_text(
            json.dumps(dataset_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staging_root.replace(output_root)
    finally:
        if staging_root.exists():
            shutil.rmtree(staging_root)

    return {"cohorts": cohort_manifest, "datasets": dataset_manifest}
