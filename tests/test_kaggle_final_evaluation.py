import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.kaggle_data_prep import AUDIO_FEATURES
from src.kaggle_experiments import (
    CONTEXT3_FINAL_INTEGRITY_ARTIFACTS,
    CONTEXT3_FINAL_INTEGRITY_FILENAME,
    CONTEXT3_FINAL_INTEGRITY_VERSION,
    CONTEXT3_FINAL_RUNTIME_INPUTS,
    E1_FEATURES,
    E2_FEATURES,
    _candidate_catalog_sha256,
    build_context_feature_rows,
    build_development_candidates,
    initialize_context3_final_integrity_manifest,
    verify_context3_integrity,
)
from src.kaggle_context3_prep import assign_contexts_and_targets
from src.kaggle_cohorts import partition_users
from src.kaggle_final_evaluation import (
    E1_NAME,
    E2_NAME,
    _build_final_candidate_features,
    _collect_final_track_plays,
    _read_final_cohort_lock,
    _paired_user_bootstrap,
    _rank_final_candidates,
    _validate_training_interactions,
    _verify_final_cohort_lock,
    assign_final_contexts_and_targets,
    initialize_final_integrity_manifest,
    multi_target_ranking_metrics,
    run_final_evaluation,
)


def _lock_rows(user_ids, counts=None):
    if counts is None:
        counts = [4] * len(user_ids)
    return pd.DataFrame(
        {
            "user_id": user_ids,
            "matched_shared_track_count": counts,
        }
    )


def _tracks_for_users(user_ids, track_count=4):
    return {
        user_id: {
            f"{user_id}-track-{index}": 1 for index in range(track_count)
        }
        for user_id in user_ids
    }


def _runtime_input_paths(inputs):
    return {
        "music_info_catalog": inputs["music_info_path"],
        "listening_history": inputs["history_path"],
        "moodweave_visible_users": inputs["visible_path"],
        "moodweave_music_catalog": inputs["moodweave_music_path"],
    }


def _make_synthetic_evaluation_inputs(
    root, *, initialize_integrity=True, create_lock=True
):
    version_root = root / "context3_v1"
    datasets_dir = version_root / "datasets"
    cohorts_dir = version_root / "cohorts"
    datasets_dir.mkdir(parents=True)
    cohorts_dir.mkdir()
    spotify_ids = [f"s{index:03d}" for index in range(589)]
    catalog_digest = _candidate_catalog_sha256(spotify_ids)
    catalog_rows = []
    for index, spotify_id in enumerate(spotify_ids):
        row = {
            "spotify_id": spotify_id,
            "artist": f"artist_{index % 20}",
            "genre": f"genre_{index % 8}",
            "year": 2000 + index % 20,
            "duration_ms": 180_000 + index,
        }
        row.update({feature: (index % 100) / 100 for feature in AUDIO_FEATURES})
        catalog_rows.append(row)
    pd.DataFrame(catalog_rows).to_csv(
        datasets_dir / "kaggle_catalog_features.csv", index=False
    )
    pd.DataFrame({"spotify_id": spotify_ids}).to_csv(
        datasets_dir / "shared_candidate_catalog.csv", index=False
    )
    pd.DataFrame(
        {
            "user_id": ["train-a", "train-a", "train-b", "train-b"],
            "spotify_id": [spotify_ids[0], spotify_ids[3], spotify_ids[4], spotify_ids[7]],
            "play_count": [2, 1, 3, 1],
        }
    ).to_csv(datasets_dir / "training_interactions.csv", index=False)
    pd.DataFrame(
        {
            "user_id": ["train-a"] * 3 + ["train-b"] * 3,
            "spotify_id": spotify_ids[:3] + spotify_ids[4:7],
            "play_count": [1, 2, 1, 2, 1, 1],
        }
    ).to_csv(datasets_dir / "training_context.csv", index=False)
    pd.DataFrame(
        {
            "user_id": ["train-a", "train-b"],
            "spotify_id": [spotify_ids[3], spotify_ids[7]],
            "play_count": [1, 1],
        }
    ).to_csv(datasets_dir / "training_targets.csv", index=False)
    pd.DataFrame(
        {
            "user_id": ["train-a", "train-a", "train-b", "train-b"],
            "spotify_id": [spotify_ids[3], spotify_ids[8], spotify_ids[7], spotify_ids[9]],
            "label": [1, 0, 1, 0],
            "target_play_count": [1, 0, 1, 0],
            "history_target_play_count": [0, 0, 0, 0],
        }
    ).to_csv(datasets_dir / "training_examples.csv", index=False)
    pd.DataFrame(
        {
            "spotify_id": spotify_ids,
            "item_total_plays": [10.0 + index for index in range(589)],
        }
    ).to_csv(datasets_dir / "training_item_popularity.csv", index=False)
    pd.DataFrame(
        {
            "user_id": ["development-user"] * 3,
            "spotify_id": spotify_ids[10:13],
            "play_count": [1, 1, 1],
        }
    ).to_csv(datasets_dir / "development_context.csv", index=False)
    pd.DataFrame(
        {
            "user_id": ["development-user"],
            "spotify_id": [spotify_ids[13]],
        }
    ).to_csv(datasets_dir / "development_targets.csv", index=False)
    (datasets_dir / "manifest.json").write_text(
        json.dumps(
            {
                "protocol_version": "moodweave-context3-v1",
                "seed": 42,
                "candidate_catalog_size": 589,
                "candidate_catalog_sha256": catalog_digest,
                "training_interaction_rows": 4,
                "training_user_count": 2,
                "training_episode_user_count": 2,
                "training_positive_pairs": 2,
                "training_negative_pairs": 2,
                "training_context_rows": 6,
                "training_target_rows": 2,
                "development_user_count": 1,
                "development_positive_pairs": 1,
                "final_user_count": 1,
                "final_membership_read": False,
                "training_development_overlap": 0,
                "training_final_overlap": 0,
                "development_final_overlap": 0,
                "development_users_in_training_aggregates": False,
            }
        ),
        encoding="utf-8",
    )
    (cohorts_dir / "manifest.json").write_text(
        json.dumps(
            {
                "protocol_version": "moodweave-context3-v1",
                "seed": 42,
                "candidate_catalog_size": 589,
                "candidate_catalog_sha256": catalog_digest,
                "final_user_count": 1,
                "training_user_count": 2,
                "training_episode_user_count": 2,
                "training_positive_pairs": 2,
                "development_user_count": 1,
                "development_positive_pairs": 1,
                "training_existing_user_count": 2,
                "final_membership_read": False,
                "training_development_overlap": 0,
                "training_final_overlap": 0,
                "development_final_overlap": 0,
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame({"user_id": ["train-a", "train-b"]}).to_csv(cohorts_dir / "training_user_ids.csv", index=False)
    pd.DataFrame({"user_id": ["train-a", "train-b"]}).to_csv(cohorts_dir / "training_episode_user_ids.csv", index=False)
    pd.DataFrame({"user_id": ["development-user"]}).to_csv(cohorts_dir / "development_user_ids.csv", index=False)
    pd.DataFrame(
        {
            "user_id": ["development-user"] * 4,
            "spotify_id": spotify_ids[10:14],
            "role": ["context", "context", "context", "target"],
        }
    ).to_csv(cohorts_dir / "development_assignments.csv", index=False)
    visible_path = root / "visible.csv"
    pd.DataFrame(
        {"user_id": ["train-a", "train-b", "development-user", "existing-user"]}
    ).to_csv(
        visible_path, index=False
    )
    moodweave_music_path = root / "moodweave_music.csv"
    pd.DataFrame({"spotify_id": spotify_ids}).to_csv(
        moodweave_music_path, index=False
    )
    music_info_path = root / "music_info.csv"
    pd.DataFrame(
        {
            "track_id": [f"t{index:03d}" for index in range(589)],
            "spotify_id": spotify_ids,
        }
    ).to_csv(music_info_path, index=False)
    history_path = root / "history.csv"
    pd.DataFrame(
        {
            "track_id": [f"t{index:03d}" for index in range(7)],
            "user_id": ["hidden-final-user"] * 4
            + ["unassigned-low-support-user"] * 3,
            "playcount": [1, 2, 3, 4, 1, 1, 1],
        }
    ).to_csv(history_path, index=False)
    lock_path = root / "external_lock.csv"
    if create_lock:
        _lock_rows(["hidden-final-user"]).to_csv(lock_path, index=False)

    inputs = {
        "datasets_dir": datasets_dir,
        "cohorts_dir": cohorts_dir,
        "music_info_path": music_info_path,
        "history_path": history_path,
        "visible_path": visible_path,
        "moodweave_music_path": moodweave_music_path,
        "lock_path": lock_path,
        "output_dir": root / "final_evaluation",
    }
    if initialize_integrity:
        initialize_context3_final_integrity_manifest(
            datasets_dir, _runtime_input_paths(inputs)
        )
    return inputs


class KaggleFinalEvaluationTests(unittest.TestCase):
    def test_final_assignment_is_deterministic_and_keeps_three_context_tracks(self):
        track_plays = {
            "u1": {
                "s1": 2,
                "s2": 1,
                "s3": 3,
                "s4": 4,
                "s5": 5,
            }
        }

        context, targets = assign_final_contexts_and_targets(track_plays, seed=7)
        repeated_context, repeated_targets = assign_final_contexts_and_targets(
            track_plays, seed=7
        )

        self.assertTrue(context.equals(repeated_context))
        self.assertTrue(targets.equals(repeated_targets))
        self.assertEqual(len(context), 3)
        self.assertEqual(len(targets), 2)
        self.assertTrue(
            set(context["spotify_id"]).isdisjoint(set(targets["spotify_id"]))
        )
        canonical_contexts, canonical_targets = assign_contexts_and_targets(
            {"u1": track_plays["u1"]}, users={"u1"}, seed=7
        )
        self.assertTrue(context.equals(canonical_contexts))
        self.assertTrue(targets.equals(canonical_targets[["user_id", "spotify_id"]]))
        self.assertEqual(
            context.set_index("spotify_id")["play_count"].to_dict(),
            {
                track_id: play_count
                for track_id, play_count in track_plays["u1"].items()
                if track_id in set(context["spotify_id"])
            },
        )

    def test_training_interaction_ids_are_normalized_and_checked_against_cohorts(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "training.csv"
            pd.DataFrame({"user_id": [" train-a ", "train-b"]}).to_csv(
                path, index=False
            )
            _validate_training_interactions(
                path,
                permitted_training_users={"train-a", "train-b"},
                development_users={"dev-user"},
                final_users={"final-user"},
                expected_rows=2,
            )

            pd.DataFrame({"user_id": [" train-a ", " dev-user "]}).to_csv(
                path, index=False
            )
            with self.assertRaisesRegex(ValueError, "development or final users"):
                _validate_training_interactions(
                    path,
                    permitted_training_users={"train-a", "train-b"},
                    development_users={"dev-user"},
                    final_users={"final-user"},
                    expected_rows=2,
                )

            pd.DataFrame({"user_id": ["train-a", " final-user "]}).to_csv(
                path, index=False
            )
            with self.assertRaisesRegex(ValueError, "development or final users"):
                _validate_training_interactions(
                    path,
                    permitted_training_users={"train-a", "train-b"},
                    development_users={"dev-user"},
                    final_users={"final-user"},
                    expected_rows=2,
                )

    def test_training_interactions_reject_malformed_ids_and_out_of_population_rows(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "training.csv"
            for user_id, message in [
                (" ", "malformed or missing"),
                ("nan", "malformed or missing"),
                ("outside-population", "outside the permitted population"),
            ]:
                with self.subTest(user_id=user_id):
                    pd.DataFrame({"user_id": ["train-a", user_id]}).to_csv(
                        path, index=False
                    )
                    with self.assertRaisesRegex(ValueError, message):
                        _validate_training_interactions(
                            path,
                            permitted_training_users={"train-a", "train-b"},
                            development_users={"dev-user"},
                            final_users={"final-user"},
                            expected_rows=2,
                        )

    def test_final_candidate_features_use_context_only(self):
        catalog_rows = []
        for index in range(589):
            row = {
                "spotify_id": f"s{index:03d}",
                "artist": f"artist-{index % 7}",
                "genre": f"genre-{index % 4}",
                "year": 2000 + index % 20,
                "duration_ms": 180_000 + index,
            }
            row.update({feature: 0.1 + (index % 5) / 10 for feature in AUDIO_FEATURES})
            catalog_rows.append(row)
        catalog = pd.DataFrame(catalog_rows)
        candidate_ids = catalog["spotify_id"].tolist()
        contexts = pd.DataFrame(
            {
                "user_id": ["final-user"] * 3,
                "spotify_id": candidate_ids[:3],
                "play_count": [1, 2, 1],
            }
        )
        candidate_pairs = build_development_candidates(
            ["final-user"], contexts, candidate_ids
        )
        popularity = pd.DataFrame(
            {"spotify_id": candidate_ids, "item_total_plays": [10.0] * 589}
        )

        class FixedScorer:
            def predict_proba(self, features):
                scores = (features["year"].to_numpy(dtype=float) - 2000) / 20
                return np.column_stack([np.zeros(len(scores)), scores])

        model = FixedScorer()

        def run_pipeline(target_ids):
            features = _build_final_candidate_features(
                candidate_pairs, contexts, catalog, popularity
            )
            rankings = _rank_final_candidates(
                {"E1": model},
                {"E1": ["year"]},
                candidate_pairs,
                features,
            )
            metrics = multi_target_ranking_metrics(
                rankings["E1"]["final-user"], target_ids
            )
            return features, rankings, metrics

        first_features, first_rankings, first_metrics = run_pipeline(
            {candidate_ids[19]}
        )
        second_features, second_rankings, second_metrics = run_pipeline(
            {candidate_ids[-1]}
        )

        pd.testing.assert_frame_equal(first_features, second_features)
        self.assertEqual(first_rankings, second_rankings)
        self.assertNotEqual(first_metrics, second_metrics)
        self.assertEqual(len(first_features), 586)
        self.assertTrue(
            first_features["user_total_plays_after_target"].eq(4).all()
        )

    def test_final_integrity_sidecar_initializes_and_verifies_without_lock(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            inputs = _make_synthetic_evaluation_inputs(
                Path(temporary_directory),
                initialize_integrity=False,
                create_lock=False,
            )
            self.assertFalse(inputs["lock_path"].exists())

            with patch(
                "src.kaggle_final_evaluation._validate_external_lock_path",
                side_effect=AssertionError("lock path must not be accessed"),
            ), patch(
                "src.kaggle_final_evaluation._read_final_cohort_lock",
                side_effect=AssertionError("lock contents must not be read"),
            ):
                initialized_digest = initialize_final_integrity_manifest(
                    inputs["datasets_dir"],
                    inputs["music_info_path"],
                    inputs["history_path"],
                    inputs["visible_path"],
                    inputs["moodweave_music_path"],
                )
                verified_digest = verify_context3_integrity(
                    inputs["datasets_dir"],
                    integrity_manifest_filename=CONTEXT3_FINAL_INTEGRITY_FILENAME,
                    integrity_manifest_version=CONTEXT3_FINAL_INTEGRITY_VERSION,
                    artifact_names=CONTEXT3_FINAL_INTEGRITY_ARTIFACTS,
                    runtime_input_paths=_runtime_input_paths(inputs),
                )

            sidecar_path = (
                inputs["datasets_dir"].parent / CONTEXT3_FINAL_INTEGRITY_FILENAME
            )
            sidecar_bytes = sidecar_path.read_bytes()
            integrity = json.loads(sidecar_bytes.decode("utf-8"))
            self.assertEqual(initialized_digest, verified_digest)
            self.assertEqual(len(integrity["artifacts"]), 15)
            self.assertEqual(
                set(integrity["runtime_inputs"]), set(CONTEXT3_FINAL_RUNTIME_INPUTS)
            )
            self.assertEqual(
                integrity["protocol_version"], "moodweave-context3-v1"
            )
            self.assertEqual(
                integrity["candidate_catalog_sha256"],
                _candidate_catalog_sha256(
                    [f"s{index:03d}" for index in range(589)]
                ),
            )
            sidecar_text = sidecar_bytes.decode("utf-8")
            self.assertNotIn("final_cohort_lock", sidecar_text)
            self.assertNotIn("hidden-final-user", sidecar_text)
            self.assertNotIn(str(inputs["datasets_dir"].parent), sidecar_text)

    def test_final_integrity_rejects_incomplete_non_lock_coverage(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            inputs = _make_synthetic_evaluation_inputs(
                Path(temporary_directory),
                initialize_integrity=False,
                create_lock=False,
            )
            complete_runtime_paths = _runtime_input_paths(inputs)
            incomplete_runtime_paths = dict(complete_runtime_paths)
            incomplete_runtime_paths.pop("listening_history")
            lock_included_runtime_paths = dict(complete_runtime_paths)
            lock_included_runtime_paths["final_cohort_lock"] = inputs["lock_path"]
            sidecar_path = (
                inputs["datasets_dir"].parent / CONTEXT3_FINAL_INTEGRITY_FILENAME
            )

            with patch(
                "src.kaggle_experiments._sha256_file",
                side_effect=AssertionError("inputs must not be hashed"),
            ), patch(
                "pathlib.Path.is_file",
                side_effect=AssertionError("inputs must not be statted"),
            ):
                with self.assertRaisesRegex(
                    ValueError, "runtime inputs are incomplete"
                ):
                    initialize_context3_final_integrity_manifest(
                        inputs["datasets_dir"], lock_included_runtime_paths
                    )

            with patch(
                "src.kaggle_experiments._sha256_file",
                side_effect=AssertionError("inputs must not be hashed"),
            ), patch(
                "pathlib.Path.read_bytes",
                side_effect=AssertionError("sidecar must not be read"),
            ):
                with self.assertRaisesRegex(
                    ValueError, "complete non-lock inputs"
                ):
                    verify_context3_integrity(
                        inputs["datasets_dir"],
                        integrity_manifest_filename=CONTEXT3_FINAL_INTEGRITY_FILENAME,
                        integrity_manifest_version=CONTEXT3_FINAL_INTEGRITY_VERSION,
                        artifact_names=CONTEXT3_FINAL_INTEGRITY_ARTIFACTS,
                        runtime_input_paths=lock_included_runtime_paths,
                    )

            with patch(
                "src.kaggle_final_evaluation._validate_external_lock_path",
                side_effect=AssertionError("lock path must not be accessed"),
            ), patch(
                "src.kaggle_final_evaluation._read_final_cohort_lock",
                side_effect=AssertionError("lock contents must not be read"),
            ):
                with self.assertRaisesRegex(
                    ValueError, "runtime inputs are incomplete"
                ) as initialize_error:
                    initialize_context3_final_integrity_manifest(
                        inputs["datasets_dir"], incomplete_runtime_paths
                    )
                self.assertFalse(sidecar_path.exists())
                initialize_context3_final_integrity_manifest(
                    inputs["datasets_dir"], complete_runtime_paths
                )

                integrity = json.loads(sidecar_path.read_text(encoding="utf-8"))
                integrity["runtime_inputs"].pop("moodweave_visible_users")
                sidecar_path.write_text(json.dumps(integrity), encoding="utf-8")
                with self.assertRaisesRegex(
                    ValueError, "sidecar is incomplete"
                ) as verify_error:
                    verify_context3_integrity(
                        inputs["datasets_dir"],
                        integrity_manifest_filename=CONTEXT3_FINAL_INTEGRITY_FILENAME,
                        integrity_manifest_version=CONTEXT3_FINAL_INTEGRITY_VERSION,
                        artifact_names=CONTEXT3_FINAL_INTEGRITY_ARTIFACTS,
                        runtime_input_paths=complete_runtime_paths,
                    )

            for error in (initialize_error.exception, verify_error.exception):
                self.assertNotIn("hidden-final-user", str(error))
                self.assertNotIn(inputs["lock_path"].name, str(error))

    def test_final_integrity_rejects_missing_training_interactions_hash(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            inputs = _make_synthetic_evaluation_inputs(Path(temporary_directory))
            root = inputs["datasets_dir"].parent
            manifest_path = root / CONTEXT3_FINAL_INTEGRITY_FILENAME
            integrity = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(
                set(integrity["runtime_inputs"]),
                set(CONTEXT3_FINAL_RUNTIME_INPUTS),
            )
            manifest_text = manifest_path.read_text(encoding="utf-8")
            self.assertNotIn(str(root), manifest_text)
            self.assertNotIn("hidden-final-user", manifest_text)
            with self.assertRaises(FileExistsError):
                initialize_context3_final_integrity_manifest(
                    inputs["datasets_dir"], _runtime_input_paths(inputs)
                )
            integrity["artifacts"].pop("datasets/training_interactions.csv")
            manifest_path.write_text(json.dumps(integrity), encoding="utf-8")
            runtime_paths = _runtime_input_paths(inputs)

            with self.assertRaisesRegex(ValueError, "sidecar is incomplete"):
                verify_context3_integrity(
                    inputs["datasets_dir"],
                    integrity_manifest_filename=CONTEXT3_FINAL_INTEGRITY_FILENAME,
                    integrity_manifest_version=CONTEXT3_FINAL_INTEGRITY_VERSION,
                    artifact_names=CONTEXT3_FINAL_INTEGRITY_ARTIFACTS,
                    runtime_input_paths=runtime_paths,
                )

    def test_final_integrity_detects_changes_to_training_and_runtime_inputs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            inputs = _make_synthetic_evaluation_inputs(Path(temporary_directory))
            root = inputs["datasets_dir"].parent
            protected_files = [
                root.joinpath(*name.split("/"))
                for name in CONTEXT3_FINAL_INTEGRITY_ARTIFACTS
            ]
            protected_files.extend(_runtime_input_paths(inputs).values())

            for protected_file in protected_files:
                original = protected_file.read_bytes()
                try:
                    protected_file.write_bytes(original + b"-changed")
                    with self.assertRaisesRegex(
                        ValueError, "integrity verification"
                    ):
                        verify_context3_integrity(
                            inputs["datasets_dir"],
                            integrity_manifest_filename=CONTEXT3_FINAL_INTEGRITY_FILENAME,
                            integrity_manifest_version=CONTEXT3_FINAL_INTEGRITY_VERSION,
                            artifact_names=CONTEXT3_FINAL_INTEGRITY_ARTIFACTS,
                            runtime_input_paths=_runtime_input_paths(inputs),
                        )
                finally:
                    protected_file.write_bytes(original)

    def test_bootstrap_resamples_paired_users_for_e2_minus_e1(self):
        metric = "Hit Rate@10"
        user_metrics = pd.DataFrame(
            [
                {"user_id": "u1", "Experiment": E1_NAME, metric: 0.0},
                {"user_id": "u1", "Experiment": E2_NAME, metric: 0.1},
                {"user_id": "u2", "Experiment": E1_NAME, metric: 0.5},
                {"user_id": "u2", "Experiment": E2_NAME, metric: 0.1},
                {"user_id": "u3", "Experiment": E1_NAME, metric: 1.0},
                {"user_id": "u3", "Experiment": E2_NAME, metric: 0.9},
            ]
        )
        samples = 250
        seed = 42

        result = _paired_user_bootstrap(
            user_metrics,
            primary_model=E1_NAME,
            secondary_model=E2_NAME,
            metrics=[metric],
            bootstrap_samples=samples,
            seed=seed,
        )

        differences = np.array([0.1, -0.4, -0.1])
        indices = np.random.default_rng(seed).integers(
            0, len(differences), size=(samples, len(differences)), dtype=np.int32
        )
        expected_lower, expected_upper = np.quantile(
            differences[indices].mean(axis=1), [0.025, 0.975]
        )
        self.assertEqual(result.loc[0, "Users"], 3)
        self.assertEqual(result.loc[0, "Comparison"], f"{E2_NAME} minus {E1_NAME}")
        self.assertAlmostEqual(result.loc[0, "Observed difference"], differences.mean())
        self.assertAlmostEqual(result.loc[0, "95% CI lower"], expected_lower)
        self.assertAlmostEqual(result.loc[0, "95% CI upper"], expected_upper)

    def test_multi_target_metrics_use_binary_relevance(self):
        metrics = multi_target_ranking_metrics(
            ["s1", "s2", "s3", "s4"], {"s2", "s4"}, k=3
        )

        self.assertAlmostEqual(metrics["Precision@3"], 1 / 3)
        self.assertEqual(metrics["Recall@3"], 0.5)
        self.assertEqual(metrics["Hit Rate@3"], 1.0)
        rank_two_gain = 1 / np.log2(3)
        expected_ndcg = rank_two_gain / (1 + rank_two_gain)
        self.assertAlmostEqual(metrics["NDCG@3"], expected_ndcg)

    def test_final_history_collection_filters_protected_users_and_sums_plays(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            history_path = root / "history.csv"
            pd.DataFrame(
                {
                    "track_id": ["t1", "t1", "t2", "t3", "t4", "t1", "t2", "t3", "t4"],
                    "user_id": [
                        "final",
                        "final",
                        "final",
                        "final",
                        "final",
                        "train",
                        "dev",
                        "existing",
                        "existing",
                    ],
                    "playcount": [2, 1, 3, 1, 4, 5, 6, 7, 8],
                }
            ).to_csv(history_path, index=False)

            tracks = _collect_final_track_plays(
                track_to_spotify={
                    "t1": "s1",
                    "t2": "s2",
                    "t3": "s3",
                    "t4": "s4",
                },
                listening_history_path=history_path,
                candidate_ids={"s1", "s2", "s3", "s4"},
                protected_user_ids={"train", "dev", "existing"},
                expected_final_users=1,
                expected_history_rows=9,
            )

        self.assertEqual(
            tracks,
            {"final": {"s1": 3, "s2": 3, "s3": 1, "s4": 4}},
        )

    def test_final_history_collection_excludes_low_support_users_by_canonical_rule(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            history_path = root / "history.csv"
            tracks_by_user = {
                "training-user": {"s1", "s2"},
                "development-user": {"s1", "s2", "s3"},
                "visible-user": {"s1", "s2", "s3", "s4"},
                "unassigned-low-support-user": {"s1", "s2"},
                "final-a": {"s1", "s2", "s3", "s4"},
                "final-b": {"s1", "s2", "s3", "s4", "s5"},
            }
            spotify_by_track = {f"t{index}": f"s{index}" for index in range(1, 6)}
            rows = [
                {
                    "track_id": f"t{spotify_id[1:]}",
                    "user_id": user_id,
                    "playcount": 1,
                }
                for user_id, spotify_ids in tracks_by_user.items()
                for spotify_id in spotify_ids
            ]
            pd.DataFrame(rows).to_csv(history_path, index=False)

            source_partition = partition_users(
                set(tracks_by_user),
                {"visible-user"},
                tracks_by_user,
            )
            collected = _collect_final_track_plays(
                track_to_spotify=spotify_by_track,
                listening_history_path=history_path,
                candidate_ids={f"s{index}" for index in range(1, 6)},
                protected_user_ids={
                    "training-user",
                    "development-user",
                    "visible-user",
                },
                expected_final_users=len(source_partition["final"]),
                expected_history_rows=len(rows),
            )

        self.assertEqual(source_partition["final"], {"final-a", "final-b"})
        self.assertEqual(set(collected), source_partition["final"])
        self.assertNotIn("unassigned-low-support-user", collected)

    def test_external_lock_verifies_exact_511_users_and_track_counts(self):
        user_ids = [f"user-{index:03d}" for index in range(511)]
        tracks_by_user = _tracks_for_users(user_ids)
        with tempfile.TemporaryDirectory() as temporary_directory:
            lock_path = Path(temporary_directory) / "external_lock.csv"
            _lock_rows(user_ids).to_csv(lock_path, index=False)

            result = _verify_final_cohort_lock(lock_path, tracks_by_user)

        self.assertEqual(
            result,
            {
                "final_lock_verified": True,
                "final_lock_user_count": 511,
                "final_lock_count_mismatches": 0,
            },
        )

    def test_external_lock_rejects_missing_and_extra_users(self):
        user_ids = [f"user-{index:03d}" for index in range(511)]
        with tempfile.TemporaryDirectory() as temporary_directory:
            lock_path = Path(temporary_directory) / "external_lock.csv"
            _lock_rows(user_ids).to_csv(lock_path, index=False)

            with self.subTest("missing user"), self.assertRaisesRegex(
                ValueError, "1 missing users"
            ):
                _verify_final_cohort_lock(
                    lock_path, _tracks_for_users(user_ids[:-1])
                )
            with self.subTest("extra user"), self.assertRaisesRegex(
                ValueError, "1 extra users"
            ):
                _verify_final_cohort_lock(
                    lock_path,
                    _tracks_for_users(user_ids + ["unlocked-user"]),
                )

    def test_external_lock_rejects_duplicate_user_ids(self):
        user_ids = [f"user-{index:03d}" for index in range(511)]
        duplicate_ids = user_ids[:-1] + [user_ids[-2]]
        with tempfile.TemporaryDirectory() as temporary_directory:
            lock_path = Path(temporary_directory) / "external_lock.csv"
            _lock_rows(duplicate_ids).to_csv(lock_path, index=False)

            with self.assertRaisesRegex(ValueError, "duplicate user IDs"):
                _read_final_cohort_lock(lock_path)

    def test_external_lock_rejects_missing_user_ids(self):
        user_ids = [f"user-{index:03d}" for index in range(511)]
        user_ids[12] = ""
        with tempfile.TemporaryDirectory() as temporary_directory:
            lock_path = Path(temporary_directory) / "external_lock.csv"
            _lock_rows(user_ids).to_csv(lock_path, index=False)

            with self.assertRaisesRegex(ValueError, "missing user IDs"):
                _read_final_cohort_lock(lock_path)

    def test_external_lock_rejects_incorrect_matched_track_count(self):
        user_ids = [f"user-{index:03d}" for index in range(511)]
        counts = [4] * len(user_ids)
        counts[17] = 5
        tracks_by_user = _tracks_for_users(user_ids)
        with tempfile.TemporaryDirectory() as temporary_directory:
            lock_path = Path(temporary_directory) / "external_lock.csv"
            _lock_rows(user_ids, counts).to_csv(lock_path, index=False)

            with self.assertRaisesRegex(ValueError, "1 matched-track count"):
                _verify_final_cohort_lock(lock_path, tracks_by_user)

    def test_external_lock_rejects_missing_or_invalid_track_counts(self):
        user_ids = [f"user-{index:03d}" for index in range(511)]
        for invalid_count in ["", "not-a-count", "4.5", "3"]:
            with self.subTest(invalid_count=invalid_count):
                counts = [4] * len(user_ids)
                counts[12] = invalid_count
                with tempfile.TemporaryDirectory() as temporary_directory:
                    lock_path = Path(temporary_directory) / "external_lock.csv"
                    _lock_rows(user_ids, counts).to_csv(lock_path, index=False)
                    with self.assertRaisesRegex(
                        ValueError, "invalid matched-track counts"
                    ):
                        _read_final_cohort_lock(lock_path)

    def test_external_lock_requires_matched_track_count_column(self):
        user_ids = [f"user-{index:03d}" for index in range(511)]
        with tempfile.TemporaryDirectory() as temporary_directory:
            lock_path = Path(temporary_directory) / "external_lock.csv"
            pd.DataFrame({"user_id": user_ids}).to_csv(lock_path, index=False)

            with self.assertRaises(ValueError):
                _read_final_cohort_lock(lock_path)

    def test_external_lock_rejects_fewer_or_more_than_511_users(self):
        for user_count in [510, 512]:
            with self.subTest(user_count=user_count):
                user_ids = [f"user-{index:03d}" for index in range(user_count)]
                with tempfile.TemporaryDirectory() as temporary_directory:
                    lock_path = Path(temporary_directory) / "external_lock.csv"
                    _lock_rows(user_ids).to_csv(lock_path, index=False)
                    with self.assertRaisesRegex(
                        ValueError, "exactly 511 unique users"
                    ):
                        _read_final_cohort_lock(lock_path)

    def test_external_lock_path_must_exist_and_be_outside_repository(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_path = Path(temporary_directory) / "missing-lock.csv"
            with self.assertRaisesRegex(FileNotFoundError, "lock is missing"):
                _read_final_cohort_lock(missing_path)

        with self.assertRaisesRegex(ValueError, "outside the repository"):
            _read_final_cohort_lock(Path(__file__).resolve())

    def test_external_lock_errors_do_not_expose_lock_contents(self):
        secret_marker = "synthetic-lock-content-marker"
        with tempfile.TemporaryDirectory() as temporary_directory:
            lock_path = Path(temporary_directory) / "malformed-lock.csv"
            lock_path.write_text(secret_marker, encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "Could not read the configured external final cohort lock"
            ) as error:
                _read_final_cohort_lock(lock_path)

        self.assertNotIn(secret_marker, str(error.exception))

    def test_existing_output_directory_blocks_final_evaluation_before_input_reads(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "already_written"
            output_dir.mkdir()
            with self.assertRaises(FileExistsError):
                run_final_evaluation(
                    datasets_dir=Path("missing-datasets"),
                    cohorts_dir=Path("missing-cohorts"),
                    music_info_path=Path("missing-music-info.csv"),
                    listening_history_path=Path("missing-history.csv"),
                    moodweave_visible_path=Path("missing-visible.csv"),
                    moodweave_music_path=Path("missing-moodweave-music.csv"),
                    output_dir=output_dir,
                    final_cohort_lock_path=Path("missing-lock.csv"),
                    confirm_final_evaluation=True,
                )

    def test_final_confirmation_guard_blocks_all_input_reads(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "not_created"
            with self.assertRaises(PermissionError):
                run_final_evaluation(
                    datasets_dir=Path("missing-datasets"),
                    cohorts_dir=Path("missing-cohorts"),
                    music_info_path=Path("missing-music-info.csv"),
                    listening_history_path=Path("missing-history.csv"),
                    moodweave_visible_path=Path("missing-visible.csv"),
                    moodweave_music_path=Path("missing-moodweave-music.csv"),
                    output_dir=output_dir,
                    final_cohort_lock_path=Path("missing-lock.csv"),
                )
            self.assertFalse(output_dir.exists())

    def test_final_runner_fails_closed_when_final_integrity_manifest_is_missing(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            datasets_dir = root / "context3_v1" / "datasets"
            datasets_dir.mkdir(parents=True)
            lock_path = root / "lock.csv"
            lock_path.write_text("synthetic", encoding="utf-8")
            with patch(
                "src.kaggle_final_evaluation._read_final_cohort_lock"
            ) as read_lock:
                with self.assertRaisesRegex(FileNotFoundError, "integrity sidecar is missing"):
                    run_final_evaluation(
                        datasets_dir=datasets_dir,
                        cohorts_dir=root / "context3_v1" / "cohorts",
                        music_info_path=root / "music_info.csv",
                        listening_history_path=root / "history.csv",
                        moodweave_visible_path=root / "visible.csv",
                        moodweave_music_path=root / "music.csv",
                        output_dir=root / "new-output",
                        final_cohort_lock_path=lock_path,
                        confirm_final_evaluation=True,
                    )
            read_lock.assert_not_called()

    def test_final_runner_refuses_to_fit_without_successful_lock_verification(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            inputs = _make_synthetic_evaluation_inputs(Path(temporary_directory))
            final_tracks = {
                "synthetic-final-user": {
                    f"s{index:03d}": index + 1 for index in range(20, 25)
                }
            }
            with patch(
                "src.kaggle_final_evaluation.FINAL_COHORT_USER_COUNT", 1
            ), patch(
                "src.kaggle_final_evaluation._validate_external_lock_path",
                return_value=inputs["lock_path"],
            ) as validate_lock, patch(
                "src.kaggle_final_evaluation._collect_final_track_plays",
                return_value=final_tracks,
            ), patch(
                "src.kaggle_final_evaluation._verify_final_cohort_lock",
                return_value={
                    "final_lock_verified": False,
                    "final_lock_user_count": 0,
                    "final_lock_count_mismatches": 0,
                },
            ) as verify_lock, patch(
                "src.kaggle_final_evaluation._make_hgb_pipeline"
            ) as model_factory, patch(
                "src.kaggle_final_evaluation._validate_training_interactions"
            ) as validate_training:
                with self.assertRaisesRegex(
                    PermissionError, "lock verification did not succeed"
                ) as lock_error:
                    run_final_evaluation(
                        datasets_dir=inputs["datasets_dir"],
                        cohorts_dir=inputs["cohorts_dir"],
                        music_info_path=inputs["music_info_path"],
                        listening_history_path=inputs["history_path"],
                        moodweave_visible_path=inputs["visible_path"],
                        moodweave_music_path=inputs["moodweave_music_path"],
                        output_dir=inputs["output_dir"],
                        final_cohort_lock_path=inputs["lock_path"],
                        confirm_final_evaluation=True,
                    )

            validate_lock.assert_called_once_with(inputs["lock_path"])
            verify_lock.assert_called_once()
            validate_training.assert_not_called()
            model_factory.assert_not_called()
            self.assertNotIn("synthetic-final-user", str(lock_error.exception))
            self.assertNotIn(str(inputs["lock_path"]), str(lock_error.exception))

    def test_final_runner_uses_real_collector_before_feature_construction(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            inputs = _make_synthetic_evaluation_inputs(Path(temporary_directory))

            class StopBeforeFeatureConstruction(Exception):
                pass

            with patch(
                "src.kaggle_final_evaluation.FINAL_COHORT_USER_COUNT", 1
            ), patch(
                "src.kaggle_final_evaluation._validate_training_interactions",
                side_effect=StopBeforeFeatureConstruction,
            ) as training_validation, patch(
                "src.kaggle_final_evaluation._make_hgb_pipeline"
            ) as model_factory, patch(
                "src.kaggle_final_evaluation.build_context_feature_rows"
            ) as feature_builder, patch(
                "src.kaggle_final_evaluation._build_final_candidate_features"
            ) as candidate_feature_builder, patch(
                "src.kaggle_final_evaluation._rank_final_candidates"
            ) as ranker:
                with self.assertRaises(StopBeforeFeatureConstruction):
                    run_final_evaluation(
                        datasets_dir=inputs["datasets_dir"],
                        cohorts_dir=inputs["cohorts_dir"],
                        music_info_path=inputs["music_info_path"],
                        listening_history_path=inputs["history_path"],
                        moodweave_visible_path=inputs["visible_path"],
                        moodweave_music_path=inputs["moodweave_music_path"],
                        output_dir=inputs["output_dir"],
                        final_cohort_lock_path=inputs["lock_path"],
                        confirm_final_evaluation=True,
                    )

            training_validation.assert_called_once()
            model_factory.assert_not_called()
            feature_builder.assert_not_called()
            candidate_feature_builder.assert_not_called()
            ranker.assert_not_called()
            self.assertFalse(inputs["output_dir"].exists())

    def test_final_runner_rejects_real_lock_mismatch_before_model_work(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            inputs = _make_synthetic_evaluation_inputs(Path(temporary_directory))
            _lock_rows(["different-synthetic-user"]).to_csv(
                inputs["lock_path"], index=False
            )

            with patch(
                "src.kaggle_final_evaluation.FINAL_COHORT_USER_COUNT", 1
            ), patch(
                "src.kaggle_final_evaluation._validate_training_interactions"
            ) as validate_training, patch(
                "src.kaggle_final_evaluation._make_hgb_pipeline"
            ) as model_factory, patch(
                "src.kaggle_final_evaluation.build_context_feature_rows"
            ) as feature_builder, patch(
                "src.kaggle_final_evaluation._build_final_candidate_features"
            ) as candidate_feature_builder, patch(
                "src.kaggle_final_evaluation._rank_final_candidates"
            ) as ranker:
                with self.assertRaisesRegex(
                    ValueError, "Final cohort lock verification failed"
                ) as lock_error:
                    run_final_evaluation(
                        datasets_dir=inputs["datasets_dir"],
                        cohorts_dir=inputs["cohorts_dir"],
                        music_info_path=inputs["music_info_path"],
                        listening_history_path=inputs["history_path"],
                        moodweave_visible_path=inputs["visible_path"],
                        moodweave_music_path=inputs["moodweave_music_path"],
                        output_dir=inputs["output_dir"],
                        final_cohort_lock_path=inputs["lock_path"],
                        confirm_final_evaluation=True,
                    )

            validate_training.assert_not_called()
            model_factory.assert_not_called()
            feature_builder.assert_not_called()
            candidate_feature_builder.assert_not_called()
            ranker.assert_not_called()
            self.assertNotIn("hidden-final-user", str(lock_error.exception))
            self.assertNotIn("different-synthetic-user", str(lock_error.exception))
            self.assertNotIn(str(inputs["lock_path"]), str(lock_error.exception))
            self.assertFalse(inputs["output_dir"].exists())

    def test_substituted_cohorts_directory_is_rejected_before_input_reads(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            datasets_dir = root / "context3_v1" / "datasets"
            canonical_cohorts_dir = root / "context3_v1" / "cohorts"
            substituted_cohorts_dir = root / "alternate-cohorts"
            datasets_dir.mkdir(parents=True)
            canonical_cohorts_dir.mkdir()
            substituted_cohorts_dir.mkdir()
            output_dir = root / "new-output"

            with patch(
                "src.kaggle_final_evaluation.verify_context3_integrity"
            ) as verify_integrity, patch(
                "src.kaggle_final_evaluation._validate_external_lock_path"
            ) as validate_lock, patch(
                "src.kaggle_final_evaluation._make_hgb_pipeline"
            ) as model_factory, patch("pandas.read_csv") as read_csv:
                with self.assertRaisesRegex(
                    ValueError, "integrity-covered context3_v1 directory"
                ):
                    run_final_evaluation(
                        datasets_dir=datasets_dir,
                        cohorts_dir=substituted_cohorts_dir,
                        music_info_path=root / "music_info.csv",
                        listening_history_path=root / "history.csv",
                        moodweave_visible_path=root / "visible.csv",
                        moodweave_music_path=root / "music.csv",
                        output_dir=output_dir,
                        final_cohort_lock_path=root / "lock.csv",
                        confirm_final_evaluation=True,
                    )

            verify_integrity.assert_not_called()
            validate_lock.assert_not_called()
            model_factory.assert_not_called()
            read_csv.assert_not_called()
            self.assertFalse(output_dir.exists())

    def test_symlinked_cohorts_directory_is_rejected_before_input_reads(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            datasets_dir = root / "context3_v1" / "datasets"
            canonical_cohorts_dir = root / "context3_v1" / "cohorts"
            symlinked_cohorts_dir = root / "cohorts-link"
            datasets_dir.mkdir(parents=True)
            canonical_cohorts_dir.mkdir()
            try:
                symlinked_cohorts_dir.symlink_to(
                    canonical_cohorts_dir, target_is_directory=True
                )
            except (OSError, NotImplementedError) as error:
                self.skipTest(f"Directory symlinks are unavailable: {error}")

            with patch(
                "src.kaggle_final_evaluation.verify_context3_integrity"
            ) as verify_integrity, patch(
                "src.kaggle_final_evaluation._validate_external_lock_path"
            ) as validate_lock, patch("pandas.read_csv") as read_csv:
                with self.assertRaisesRegex(ValueError, "symlinked paths"):
                    run_final_evaluation(
                        datasets_dir=datasets_dir,
                        cohorts_dir=symlinked_cohorts_dir,
                        music_info_path=root / "music_info.csv",
                        listening_history_path=root / "history.csv",
                        moodweave_visible_path=root / "visible.csv",
                        moodweave_music_path=root / "music.csv",
                        output_dir=root / "new-output",
                        final_cohort_lock_path=root / "lock.csv",
                        confirm_final_evaluation=True,
                    )

            verify_integrity.assert_not_called()
            validate_lock.assert_not_called()
            read_csv.assert_not_called()

    def test_final_runner_uses_e1_e2_and_prepared_context3_features(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            inputs = _make_synthetic_evaluation_inputs(Path(temporary_directory))
            class DummyEstimator:
                def __init__(self):
                    self.fit_columns = None

                def fit(self, features, labels):
                    self.fit_columns = list(features.columns)
                    self.fit_rows = len(features)
                    self.fit_labels = labels.copy()
                    return self

                def predict_proba(self, features):
                    scores = (features["year"].to_numpy(dtype=float) % 20 + 1) / 21
                    return np.column_stack([1 - scores, scores])

            estimators = [DummyEstimator(), DummyEstimator()]
            context_calls = []
            real_builder = build_context_feature_rows

            def capture_context_features(pairs, contexts, catalog, popularity, **kwargs):
                context_calls.append(contexts.copy())
                return real_builder(
                    pairs, contexts, catalog, popularity, **kwargs
                )

            with patch(
                "src.kaggle_final_evaluation.FINAL_COHORT_USER_COUNT", 1
            ), patch(
                "src.kaggle_final_evaluation._make_hgb_pipeline",
                side_effect=estimators,
            ) as hgb_factory, patch(
                "src.kaggle_final_evaluation.build_context_feature_rows",
                side_effect=capture_context_features,
            ):
                final_metrics, bootstrap_summary, manifest = (
                    run_final_evaluation(
                        datasets_dir=inputs["datasets_dir"],
                        cohorts_dir=inputs["cohorts_dir"],
                        music_info_path=inputs["music_info_path"],
                        listening_history_path=inputs["history_path"],
                        moodweave_visible_path=inputs["visible_path"],
                        moodweave_music_path=inputs["moodweave_music_path"],
                        output_dir=inputs["output_dir"],
                        final_cohort_lock_path=inputs["lock_path"],
                        confirm_final_evaluation=True,
                        bootstrap_samples=20,
                    )
                )

            self.assertEqual(hgb_factory.call_count, 2)
            self.assertEqual(estimators[0].fit_columns, E1_FEATURES)
            self.assertEqual(estimators[1].fit_columns, E2_FEATURES)
            self.assertEqual(estimators[0].fit_rows, 4)
            self.assertEqual(estimators[1].fit_rows, 4)
            self.assertEqual(len(context_calls), 2)
            self.assertEqual(set(context_calls[0]["user_id"]), {"train-a", "train-b"})
            self.assertTrue(context_calls[0].groupby("user_id").size().eq(3).all())
            self.assertEqual(set(context_calls[1]["user_id"]), {"hidden-final-user"})
            self.assertEqual(len(context_calls[1]), 3)
            self.assertEqual(len(final_metrics), 2)
            self.assertEqual(len(bootstrap_summary), 4)
            self.assertNotIn("user_id", final_metrics.columns)
            self.assertNotIn("user_id", bootstrap_summary.columns)
            self.assertTrue(manifest["final_cohort_scored"])
            self.assertTrue(manifest["integrity_verified"])
            self.assertEqual(
                manifest["integrity_verification_status"], "verified"
            )
            self.assertEqual(
                manifest["integrity_manifest_version"],
                CONTEXT3_FINAL_INTEGRITY_VERSION,
            )
            self.assertTrue(manifest["final_lock_read"])
            self.assertTrue(manifest["final_lock_verified"])
            self.assertEqual(
                manifest["final_lock_verification_status"], "verified"
            )
            self.assertEqual(manifest["final_lock_user_count"], 1)
            self.assertEqual(manifest["models_compared"], [E1_NAME, E2_NAME])
            self.assertEqual(manifest["candidate_items"], 589)
            self.assertEqual(manifest["candidate_items_per_final_user"], 586)
            self.assertEqual(manifest["context_tracks_per_user"], 3)
            self.assertEqual(
                set(bootstrap_summary["Comparison"]),
                {f"{E2_NAME} minus {E1_NAME}"},
            )
            self.assertFalse(manifest["final_user_ids_saved"])
            manifest_text = json.dumps(manifest)
            self.assertNotIn("hidden-final-user", manifest_text)
            self.assertNotIn(str(inputs["lock_path"]), manifest_text)
            self.assertNotIn("final_cohort_lock", manifest_text)
            for output_path in inputs["output_dir"].iterdir():
                self.assertNotIn(
                    "hidden-final-user",
                    output_path.read_text(encoding="utf-8"),
                )

    def test_notebook_confirmation_gate_remains_false_and_explicit(self):
        notebook_path = (
            Path(__file__).resolve().parents[1]
            / "notebooks"
            / "08_kaggle_final_evaluation.ipynb"
        )
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        source = "".join(notebook["cells"][1]["source"])

        self.assertIn("CONFIRM_FINAL_EVALUATION = False", source)
        self.assertIn("if not CONFIRM_FINAL_EVALUATION:", source)
        self.assertIn(
            'context3_dir = experiment_dir / "context3_v1"', source
        )
        self.assertIn('datasets_dir = context3_dir / "datasets"', source)
        self.assertIn('cohorts_dir = context3_dir / "cohorts"', source)
        self.assertIn("E1 (primary) and E2 (secondary)", "".join(notebook["cells"][0]["source"]))

    def test_lock_changes_do_not_affect_non_lock_integrity_verification(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            inputs = _make_synthetic_evaluation_inputs(Path(temporary_directory))
            inputs["lock_path"].write_text("changed synthetic lock", encoding="utf-8")
            with patch(
                "src.kaggle_final_evaluation._validate_external_lock_path",
                side_effect=AssertionError("lock path must not be accessed"),
            ) as validate_lock, patch(
                "src.kaggle_final_evaluation._read_final_cohort_lock",
                side_effect=AssertionError("lock contents must not be read"),
            ) as read_lock:
                verified_digest = verify_context3_integrity(
                    inputs["datasets_dir"],
                    integrity_manifest_filename=CONTEXT3_FINAL_INTEGRITY_FILENAME,
                    integrity_manifest_version=CONTEXT3_FINAL_INTEGRITY_VERSION,
                    artifact_names=CONTEXT3_FINAL_INTEGRITY_ARTIFACTS,
                    runtime_input_paths=_runtime_input_paths(inputs),
                )

            validate_lock.assert_not_called()
            read_lock.assert_not_called()
            self.assertTrue(verified_digest)


if __name__ == "__main__":
    unittest.main()
