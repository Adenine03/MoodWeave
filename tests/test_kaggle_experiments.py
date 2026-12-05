import hashlib
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.kaggle_experiments import (
    AUDIO_FEATURES,
    CONTEXT3_INTEGRITY_ARTIFACTS,
    CONTEXT3_RUNTIME_INPUTS,
    _context_match_group,
    baseline_scores,
    build_context_feature_rows,
    build_development_candidates,
    build_feature_rows,
    build_history_tables,
    initialize_context3_integrity_manifest,
    prepare_training_sample,
    ranking_metrics,
    resolve_experiments,
    run_comparison,
    verify_context3_integrity,
    _score_development,
)


def make_catalog():
    rows = []
    for spotify_id, artist, genre, danceability in [
        ("s1", "Artist A", "Rock", 0.2),
        ("s2", "Artist A", "Rock", 0.8),
        ("s3", "Artist B", "Jazz", 0.5),
        ("s4", "Artist C", "Pop", 0.3),
    ]:
        row = {
            "spotify_id": spotify_id,
            "artist": artist,
            "genre": genre,
            "year": 2000,
            "duration_ms": 180_000,
        }
        row.update({feature: 0.25 for feature in AUDIO_FEATURES})
        row["danceability"] = danceability
        rows.append(row)
    return pd.DataFrame(rows)


class KaggleExperimentTests(unittest.TestCase):
    def test_training_sample_is_deterministic_and_excludes_seen_negatives(self):
        interactions = pd.DataFrame(
            {
                "user_id": ["u1", "u1", "u2", "u2", "u3"],
                "spotify_id": ["s1", "s2", "s2", "s3", "s1"],
                "play_count": [2, 1, 3, 1, 1],
            }
        )
        interactions = pd.concat(
            [
                interactions,
                pd.DataFrame(
                    {"user_id": ["u1"], "spotify_id": ["s1"], "play_count": [1]}
                ),
            ],
            ignore_index=True,
        )
        first = prepare_training_sample(
            interactions, ["s1", "s2", "s3", "s4"], positive_cap=6, seed=7
        )
        second = prepare_training_sample(
            interactions, ["s1", "s2", "s3", "s4"], positive_cap=6, seed=7
        )

        self.assertTrue(
            first["training_examples"].equals(second["training_examples"])
        )
        examples = first["training_examples"]
        seen_pairs = set(zip(interactions["user_id"], interactions["spotify_id"]))
        negative_pairs = set(
            zip(
                examples.loc[examples["label"].eq(0), "user_id"],
                examples.loc[examples["label"].eq(0), "spotify_id"],
            )
        )
        self.assertTrue(negative_pairs.isdisjoint(seen_pairs))
        self.assertEqual(int(examples["label"].sum()), first["positive_rows"])
        self.assertEqual(
            int(examples["label"].eq(0).sum()), first["negative_rows"]
        )
        target_count = examples.loc[
            examples["label"].eq(1)
            & examples["user_id"].eq("u1")
            & examples["spotify_id"].eq("s1"),
            "target_play_count",
        ].iloc[0]
        self.assertEqual(target_count, 3)

    def test_positive_target_is_removed_from_user_preference_features(self):
        catalog = make_catalog()
        history = pd.DataFrame(
            {
                "user_id": ["u1", "u1"],
                "spotify_id": ["s1", "s2"],
                "play_count": [2, 2],
            }
        )
        history_tables = build_history_tables(history, catalog)
        examples = pd.DataFrame(
            {
                "user_id": ["u1", "u1"],
                "spotify_id": ["s1", "s3"],
                "target_play_count": [2, 0],
            }
        )
        popularity = pd.DataFrame(
            {
                "spotify_id": ["s1", "s2", "s3", "s4"],
                "item_total_plays": [2, 2, 1, 0],
            }
        )

        features = build_feature_rows(
            examples, history_tables, catalog, popularity
        ).set_index("spotify_id")

        self.assertAlmostEqual(features.loc["s1", "user_avg_danceability"], 0.8)
        self.assertEqual(features.loc["s1", "user_total_plays_after_target"], 2)
        self.assertAlmostEqual(
            features.loc["s1", "log_artist_tracks"], np.log1p(1)
        )
        self.assertEqual(features.loc["s1", "log_item_popularity"], 0)
        self.assertAlmostEqual(features.loc["s3", "user_avg_danceability"], 0.5)
        self.assertEqual(features.loc["s3", "artist_play_share"], 0)

    def test_context_episode_target_count_only_changes_popularity_exclusion(self):
        catalog = make_catalog()
        context = pd.DataFrame(
            {
                "user_id": ["u1", "u1", "u1"],
                "spotify_id": ["s1", "s2", "s4"],
                "play_count": [2, 3, 1],
            }
        )
        history_tables = build_history_tables(context, catalog)
        examples = pd.DataFrame(
            {
                "user_id": ["u1", "u1"],
                "spotify_id": ["s3", "s3"],
                "target_play_count": [1, 7],
                "history_target_play_count": [0, 0],
            }
        )
        popularity = pd.DataFrame(
            {
                "spotify_id": ["s1", "s2", "s3", "s4"],
                "item_total_plays": [2, 3, 10, 1],
            }
        )

        features = build_feature_rows(
            examples, history_tables, catalog, popularity
        )
        context_profile_columns = [
            "user_total_plays_after_target",
            "user_unique_tracks_after_target",
            "has_user_history",
            "artist_play_share",
            "genre_play_share",
            *[f"user_avg_{feature}" for feature in AUDIO_FEATURES],
        ]
        self.assertTrue(
            features.loc[0, context_profile_columns].equals(
                features.loc[1, context_profile_columns]
            )
        )
        self.assertEqual(features["user_total_plays_after_target"].tolist(), [6, 6])
        self.assertEqual(features["user_unique_tracks_after_target"].tolist(), [3, 3])
        self.assertNotEqual(
            features.loc[0, "log_item_popularity"],
            features.loc[1, "log_item_popularity"],
        )

    def test_development_candidates_exclude_context_not_held_out_target(self):
        candidate_ids = [f"s{index:03d}" for index in range(589)]
        context = pd.DataFrame(
            {
                "user_id": ["u1", "u1", "u1"],
                "spotify_id": candidate_ids[:3],
            }
        )
        candidates = build_development_candidates(
            ["u1"], context, candidate_ids
        )

        self.assertEqual(len(candidates), 586)
        self.assertEqual(candidates["spotify_id"].nunique(), 586)
        self.assertTrue(set(candidate_ids[3:]).issubset(set(candidates["spotify_id"])))

    def test_multi_target_ranking_metrics(self):
        metrics = ranking_metrics(
            ["s2", "s3", "s1", "s4"], {"s1", "s3", "s5"}, k=3
        )

        self.assertAlmostEqual(metrics["Precision@3"], 2 / 3)
        self.assertAlmostEqual(metrics["Recall@3"], 2 / 3)
        self.assertEqual(metrics["Hit Rate@3"], 1.0)
        expected_ndcg = (1 / np.log2(3) + 1 / 2) / (
            1 + 1 / np.log2(3) + 1 / 2
        )
        self.assertAlmostEqual(metrics["NDCG@3"], expected_ndcg)

    def test_context3_integrity_rejects_changes_to_every_protected_input(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "context3_v1"
            datasets_dir = root / "datasets"
            cohorts_dir = root / "cohorts"
            datasets_dir.mkdir(parents=True)
            cohorts_dir.mkdir()
            candidate_ids = [f"s{index:03d}" for index in range(589)]
            catalog_digest = hashlib.sha256(
                ("\n".join(candidate_ids) + "\n").encode("utf-8")
            ).hexdigest()
            pd.DataFrame({"spotify_id": candidate_ids}).to_csv(
                datasets_dir / "shared_candidate_catalog.csv", index=False
            )
            shared_manifest = {
                "protocol_version": "moodweave-context3-v1",
                "seed": 42,
                "candidate_catalog_size": 589,
                "candidate_catalog_sha256": catalog_digest,
                "training_user_count": 2,
                "training_episode_user_count": 1,
                "training_positive_pairs": 2,
                "development_user_count": 1,
                "development_positive_pairs": 2,
                "final_user_count": 511,
                "final_membership_read": False,
                "training_development_overlap": 0,
                "training_final_overlap": 0,
                "development_final_overlap": 0,
            }
            dataset_manifest = {
                **shared_manifest,
                "development_users_in_training_aggregates": False,
            }
            (datasets_dir / "manifest.json").write_text(
                json.dumps(dataset_manifest), encoding="utf-8"
            )
            (cohorts_dir / "manifest.json").write_text(
                json.dumps(shared_manifest), encoding="utf-8"
            )
            for relative_name in CONTEXT3_INTEGRITY_ARTIFACTS:
                artifact_path = root.joinpath(*relative_name.split("/"))
                if not artifact_path.exists():
                    artifact_path.write_bytes(b"fixture-artifact")
            model_path = root / "frozen-model.bin"
            music_path = root / "music-catalog.bin"
            model_path.write_bytes(b"fixture-model")
            music_path.write_bytes(b"fixture-music")

            sidecar_digest = initialize_context3_integrity_manifest(
                datasets_dir, music_path, model_path
            )
            sidecar_path = root / "integrity_manifest.json"
            sidecar_text = sidecar_path.read_text(encoding="utf-8")
            self.assertNotIn("opaque-user", sidecar_text)
            self.assertNotIn(str(root), sidecar_text)
            self.assertEqual(
                verify_context3_integrity(datasets_dir, music_path, model_path),
                sidecar_digest,
            )
            with self.assertRaises(FileExistsError):
                initialize_context3_integrity_manifest(
                    datasets_dir, music_path, model_path
                )

            protected_files = [
                (root.joinpath(*name.split("/"))) for name in CONTEXT3_INTEGRITY_ARTIFACTS
            ]
            protected_files.extend([model_path, music_path])
            self.assertEqual(
                len(protected_files),
                len(CONTEXT3_INTEGRITY_ARTIFACTS) + len(CONTEXT3_RUNTIME_INPUTS),
            )
            for protected_file in protected_files:
                original = protected_file.read_bytes()
                try:
                    protected_file.write_bytes(original + b"-changed")
                    with self.assertRaises(ValueError):
                        verify_context3_integrity(datasets_dir, music_path, model_path)
                finally:
                    protected_file.write_bytes(original)

    def test_runner_fails_before_fit_when_integrity_sidecar_is_missing(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            datasets_dir = Path(temporary_directory) / "context3_v1" / "datasets"
            datasets_dir.mkdir(parents=True)
            sidecar_path = datasets_dir.parent / "integrity_manifest.json"
            with patch(
                "src.kaggle_experiments._make_hgb_pipeline"
            ) as hgb_factory, patch(
                "src.kaggle_experiments._make_lightgbm_pipeline"
            ) as lightgbm_factory:
                with self.assertRaises(FileNotFoundError):
                    run_comparison(
                        datasets_dir=datasets_dir,
                        moodweave_music_path=Path(temporary_directory) / "music.csv",
                        frozen_model_path=Path(temporary_directory) / "frozen.joblib",
                        output_dir=Path(temporary_directory) / "comparison",
                    )
            hgb_factory.assert_not_called()
            lightgbm_factory.assert_not_called()
            self.assertFalse(sidecar_path.exists())

    def test_multiple_development_targets_do_not_change_features_or_rankings(self):
        catalog = make_catalog()
        fifth_item = catalog.iloc[[0]].copy()
        fifth_item["spotify_id"] = "s5"
        fifth_item["year"] = 2005
        sixth_item = catalog.iloc[[0]].copy()
        sixth_item["spotify_id"] = "s6"
        sixth_item["year"] = 2010
        catalog = pd.concat([catalog, fifth_item, sixth_item], ignore_index=True)
        candidate_ids = catalog["spotify_id"].tolist()
        context = pd.DataFrame(
            {
                "user_id": ["dev-u"] * 3,
                "spotify_id": ["s1", "s2", "s3"],
                "play_count": [1.0, 2.0, 1.0],
            }
        )
        popularity = pd.DataFrame(
            {
                "spotify_id": candidate_ids,
                "item_total_plays": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            }
        )
        frozen_metadata = pd.DataFrame()

        class CaptureEstimator:
            def __init__(self):
                self.features = []
                self.scores = []

            def predict_proba(self, features):
                values = features.iloc[:, 0].to_numpy(dtype=float)
                self.features.append(features.to_numpy(copy=True))
                probabilities = (values - 2000.0) / 10.0
                self.scores.append(probabilities)
                return np.column_stack([1.0 - probabilities, probabilities])

        def fake_frozen_features(candidate_pairs, _history, _metadata):
            return pd.DataFrame(
                {"frozen_score": candidate_pairs["spotify_id"].map(
                    {"s4": 0.2, "s5": 0.5, "s6": 0.8}
                )}
            )

        def score_with_targets(target_ids):
            estimator = CaptureEstimator()
            _score_development(
                models={"Synthetic model": estimator},
                feature_columns={"Synthetic model": ["year"]},
                frozen_model=CaptureEstimator(),
                frozen_feature_columns=["frozen_score"],
                context=context,
                targets=pd.DataFrame(
                    {
                        "user_id": ["dev-u"] * len(target_ids),
                        "spotify_id": target_ids,
                    }
                ).astype("string"),
                candidate_ids=candidate_ids,
                catalog=catalog,
                frozen_metadata=frozen_metadata,
                item_popularity=popularity,
            )
            return estimator

        with patch(
            "src.kaggle_experiments.build_frozen_history_tables",
            return_value={},
        ), patch(
            "src.kaggle_experiments.build_frozen_feature_rows",
            side_effect=fake_frozen_features,
        ):
            first = score_with_targets(["s4", "s5"])
            second = score_with_targets(["s5", "s6"])

        np.testing.assert_array_equal(first.features[0], second.features[0])
        np.testing.assert_array_equal(first.scores[0], second.scores[0])
        np.testing.assert_array_equal(
            np.argsort(first.scores[0]), np.argsort(second.scores[0])
        )

    def test_notebook_run_all_exposes_only_primary_context3_cell(self):
        notebook_path = (
            Path(__file__).resolve().parents[1]
            / "notebooks"
            / "07_kaggle_experiment_comparison.ipynb"
        )
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        executable_cells = [
            index
            for index, cell in enumerate(notebook["cells"])
            if cell["cell_type"] == "code"
        ]
        self.assertEqual(executable_cells, [1])
        primary_source = "".join(notebook["cells"][1]["source"])
        self.assertIn("verify_context3_integrity", primary_source)
        self.assertIn("candidate_catalog_sha256", primary_source)
        self.assertIn("integrity_manifest_sha256", primary_source)
        self.assertTrue(
            all(
                cell["cell_type"] in {"raw", "markdown"}
                for cell in notebook["cells"][2:]
            )
        )
        self.assertTrue(
            all(
                not cell.get("outputs") and "execution_count" not in cell
                for cell in notebook["cells"][2:]
            )
        )

    def test_run_comparison_uses_context3_artifacts_without_live_scoring(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            version_root = root / "context3_v1"
            cohorts_dir = version_root / "cohorts"
            datasets_dir = version_root / "datasets"
            cohorts_dir.mkdir(parents=True)
            datasets_dir.mkdir()
            candidate_ids = [f"s{index:03d}" for index in range(589)]
            rows = []
            for index, spotify_id in enumerate(candidate_ids):
                row = {
                    "spotify_id": spotify_id,
                    "artist": f"Artist {index % 5}",
                    "genre": f"Genre {index % 3}",
                    "year": 2000 + index % 20,
                    "duration_ms": 180_000 + index,
                }
                row.update({feature: 0.25 for feature in AUDIO_FEATURES})
                rows.append(row)
            catalog = pd.DataFrame(rows)
            catalog.to_csv(datasets_dir / "kaggle_catalog_features.csv", index=False)
            pd.DataFrame({"spotify_id": candidate_ids}).to_csv(
                datasets_dir / "shared_candidate_catalog.csv", index=False
            )
            (cohorts_dir / "training_user_ids.csv").write_text(
                "user_id\ntrain-u\n", encoding="utf-8"
            )
            (cohorts_dir / "training_episode_user_ids.csv").write_text(
                "user_id\ntrain-u\n", encoding="utf-8"
            )
            (cohorts_dir / "development_user_ids.csv").write_text(
                "user_id\ndev-u\n", encoding="utf-8"
            )
            pd.DataFrame(
                {
                    "user_id": ["train-u"] * 3,
                    "spotify_id": candidate_ids[:3],
                    "play_count": [1.0, 2.0, 3.0],
                }
            ).to_csv(datasets_dir / "training_context.csv", index=False)
            pd.DataFrame(
                {
                    "user_id": ["train-u"],
                    "spotify_id": [candidate_ids[3]],
                    "play_count": [2.0],
                }
            ).to_csv(datasets_dir / "training_targets.csv", index=False)
            pd.DataFrame(
                {
                    "user_id": ["train-u", "train-u"],
                    "spotify_id": [candidate_ids[3], candidate_ids[4]],
                    "label": [1, 0],
                    "target_play_count": [2.0, 0.0],
                    "history_target_play_count": [0.0, 0.0],
                }
            ).to_csv(datasets_dir / "training_examples.csv", index=False)
            pd.DataFrame(
                {
                    "user_id": ["dev-u"] * 3,
                    "spotify_id": candidate_ids[5:8],
                    "play_count": [1.0, 1.0, 1.0],
                }
            ).to_csv(datasets_dir / "development_context.csv", index=False)
            pd.DataFrame(
                {
                    "user_id": ["dev-u", "dev-u"],
                    "spotify_id": candidate_ids[8:10],
                }
            ).to_csv(datasets_dir / "development_targets.csv", index=False)
            pd.DataFrame(
                {
                    "user_id": ["dev-u"] * 5,
                    "spotify_id": candidate_ids[5:10],
                    "role": ["context"] * 3 + ["target"] * 2,
                }
            ).to_csv(cohorts_dir / "development_assignments.csv", index=False)
            pd.DataFrame(
                {
                    "spotify_id": candidate_ids,
                    "item_total_plays": [10.0] * len(candidate_ids),
                }
            ).to_csv(datasets_dir / "training_item_popularity.csv", index=False)
            catalog_digest = hashlib.sha256(
                ("\n".join(candidate_ids) + "\n").encode("utf-8")
            ).hexdigest()
            (datasets_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "protocol_version": "moodweave-context3-v1",
                        "candidate_catalog_sha256": catalog_digest,
                        "candidate_catalog_size": 589,
                        "training_user_count": 1,
                        "training_episode_user_count": 1,
                        "development_user_count": 1,
                        "development_users_in_training_aggregates": False,
                        "seed": 42,
                        "negatives_per_positive": 1,
                        "training_positive_pairs": 1,
                        "training_negative_pairs": 1,
                        "training_target_rows": 1,
                        "training_interaction_rows": 5,
                        "training_context_rows": 3,
                        "development_context_rows": 3,
                        "development_target_rows": 2,
                        "development_candidate_pairs": 586,
                        "development_candidate_pairs_per_user": 586,
                        "final_user_count": 511,
                        "final_membership_read": False,
                        "training_development_overlap": 0,
                        "training_final_overlap": 0,
                        "development_final_overlap": 0,
                        "development_positive_pairs": 2,
                    }
                ),
                encoding="utf-8",
            )
            cohort_manifest = {
                "protocol_version": "moodweave-context3-v1",
                "seed": 42,
                "candidate_catalog_size": 589,
                "candidate_catalog_sha256": catalog_digest,
                "training_user_count": 1,
                "training_episode_user_count": 1,
                "training_positive_pairs": 1,
                "development_user_count": 1,
                "development_positive_pairs": 2,
                "final_user_count": 511,
                "final_membership_read": False,
                "training_development_overlap": 0,
                "training_final_overlap": 0,
                "development_final_overlap": 0,
            }
            (cohorts_dir / "manifest.json").write_text(
                json.dumps(cohort_manifest), encoding="utf-8"
            )
            music_path = root / "music.csv"
            pd.DataFrame(
                {
                    "spotify_id": candidate_ids,
                    "genre": ["genre"] * len(candidate_ids),
                    "valence": [0.5] * len(candidate_ids),
                    "arousal": [0.5] * len(candidate_ids),
                    "msd_artist_id": ["artist"] * len(candidate_ids),
                }
            ).to_csv(music_path, index=False)
            frozen_model_path = root / "frozen.joblib"
            frozen_model_path.write_bytes(b"test-bundle")
            expected_integrity_manifest_sha256 = (
                initialize_context3_integrity_manifest(
                    datasets_dir, music_path, frozen_model_path
                )
            )

            class DummyEstimator:
                def __init__(self):
                    self.fit_calls = []

                def fit(self, features, labels):
                    self.fit_calls.append((features.copy(), labels.copy()))
                    return self

            estimators = [DummyEstimator(), DummyEstimator()]
            captured = {}
            real_builder = build_context_feature_rows

            def capture_context_features(pairs, contexts, feature_catalog, popularity, **kwargs):
                captured["contexts"] = contexts.copy()
                captured["pairs"] = pairs.copy()
                captured["popularity"] = popularity.copy()
                return real_builder(
                    pairs, contexts, feature_catalog, popularity, **kwargs
                )

            def no_score(**kwargs):
                captured["development_context"] = kwargs["context"].copy()
                captured["development_targets"] = kwargs["targets"].copy()
                return (
                    pd.DataFrame(
                        {"Precision@10": [0.0, 0.0]},
                        index=["E3 + Interaction features", "E4 + LightGBM"],
                    ),
                    pd.DataFrame(),
                    pd.DataFrame(),
                )

            with ExitStack() as stack:
                stack.enter_context(patch(
                    "src.kaggle_experiments._make_hgb_pipeline",
                    return_value=estimators[0],
                ))
                stack.enter_context(patch(
                    "src.kaggle_experiments._make_lightgbm_pipeline",
                    return_value=estimators[1],
                ))
                stack.enter_context(patch(
                    "src.kaggle_experiments.build_context_feature_rows",
                    side_effect=capture_context_features,
                ))
                stack.enter_context(patch(
                    "src.kaggle_experiments._score_development",
                    side_effect=no_score,
                ))
                stack.enter_context(patch(
                    "src.kaggle_experiments.joblib.load",
                    return_value={
                        "model": type("FrozenModel", (), {"feature_names_in_": ["x"]})(),
                        "feature_columns": ["x"],
                        "selected_model": "frozen",
                    },
                ))
                results, manifest = run_comparison(
                    datasets_dir=datasets_dir,
                    moodweave_music_path=music_path,
                    frozen_model_path=frozen_model_path,
                    output_dir=root / "comparison",
                    experiments=["E3 + Interaction features", "E4 + LightGBM"],
                )

            self.assertEqual(len(estimators[0].fit_calls), 1)
            self.assertEqual(len(estimators[1].fit_calls), 1)
            self.assertEqual(set(captured["contexts"]["user_id"]), {"train-u"})
            self.assertTrue(captured["contexts"].groupby("user_id").size().eq(3).all())
            self.assertEqual(set(captured["pairs"]["spotify_id"]), set(candidate_ids[3:5]))
            self.assertEqual(
                set(captured["development_context"]["spotify_id"]),
                set(candidate_ids[5:8]),
            )
            self.assertEqual(
                set(captured["development_targets"]["spotify_id"]),
                set(candidate_ids[8:10]),
            )
            self.assertEqual(set(captured["popularity"]["spotify_id"]), set(candidate_ids))
            self.assertEqual(manifest["protocol_version"], "moodweave-context3-v1")
            self.assertEqual(
                manifest["integrity_manifest_sha256"],
                expected_integrity_manifest_sha256,
            )
            self.assertEqual(manifest["context_tracks_per_user"], 3)
            self.assertEqual(manifest["candidate_items_per_development_user"], 586)
            self.assertEqual(len(results), 2)

    def test_single_target_top_k_metrics(self):
        metrics = ranking_metrics(["s2", "s3", "s1"], "s3", k=2)

        self.assertEqual(metrics["Precision@2"], 0.5)
        self.assertEqual(metrics["Recall@2"], 1.0)
        self.assertEqual(metrics["Hit Rate@2"], 1.0)
        self.assertAlmostEqual(metrics["NDCG@2"], 1 / np.log2(3))

    def test_baselines_are_deterministic_and_use_user_context(self):
        features = pd.DataFrame(
            {
                "item_total_plays": [100, 1],
                "artist_play_share": [0.4, 0],
                "genre_play_share": [0.2, 0.5],
            }
        )

        first = baseline_scores("u1", features, popularity_scale=np.log1p(100))
        second = baseline_scores("u1", features, popularity_scale=np.log1p(100))

        self.assertTrue(
            np.array_equal(
                first["B2 Deterministic random"],
                second["B2 Deterministic random"],
            )
        )
        self.assertGreater(
            first["B1 Personalized artist/genre"][0],
            first["B1 Personalized artist/genre"][1],
        )
        self.assertGreater(
            first["B0 Global popularity"][0],
            first["B0 Global popularity"][1],
        )

    def test_context_match_groups_cover_artist_and_genre_combinations(self):
        self.assertEqual(_context_match_group(0.1, 0.2), "Artist + genre")
        self.assertEqual(_context_match_group(0.1, 0.0), "Artist only")
        self.assertEqual(_context_match_group(0.0, 0.2), "Genre only")
        self.assertEqual(_context_match_group(0.0, 0.0), "Neither")

    def test_experiment_selection_rejects_unknown_or_duplicate_names(self):
        self.assertEqual(
            resolve_experiments(["E3 + Interaction features", "E4 + LightGBM"]),
            ["E3 + Interaction features", "E4 + LightGBM"],
        )
        with self.assertRaises(ValueError):
            resolve_experiments(["unknown"])
        with self.assertRaises(ValueError):
            resolve_experiments(["E3 + Interaction features"] * 2)


if __name__ == "__main__":
    unittest.main()
