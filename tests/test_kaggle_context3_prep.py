import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.kaggle_context3_prep import (
    assign_contexts_and_targets,
    build_candidate_pairs,
    build_training_examples,
    prepare_context3_artifacts,
    select_development_users,
)
from src.kaggle_data_prep import AUDIO_FEATURES
from src.kaggle_experiments import (
    build_context_feature_rows,
)


def _catalog(spotify_ids):
    rows = []
    for index, spotify_id in enumerate(spotify_ids):
        row = {
            "spotify_id": spotify_id,
            "artist": f"artist-{index % 3}",
            "genre": f"genre-{index % 2}",
            "year": 2000 + index,
            "duration_ms": 180_000 + index,
        }
        row.update({feature: (index + 1) / 10 for feature in AUDIO_FEATURES})
        rows.append(row)
    return pd.DataFrame(rows)


def _source_artifacts(root):
    cohorts_dir = root / "source-cohorts"
    datasets_dir = root / "source-datasets"
    cohorts_dir.mkdir()
    datasets_dir.mkdir()

    training_ids = ["kaggle-training-user"]
    pd.DataFrame({"user_id": training_ids}).to_csv(
        cohorts_dir / "training_user_ids.csv", index=False
    )
    pd.DataFrame(
        {
            "user_id": ["old-development-user"] * 3,
            "spotify_id": ["s1", "s2", "s3"],
            "role": ["context", "context", "target"],
        }
    ).to_csv(cohorts_dir / "development_assignments.csv", index=False)
    (cohorts_dir / "manifest.json").write_text(
        json.dumps(
            {
                "training_user_count": 1,
                "development_user_count": 1,
                "final_user_count": 1,
                "candidate_catalog_size": 8,
                "existing_moodweave_user_count": 4,
                "training_development_overlap": 0,
                "training_final_overlap": 0,
                "development_final_overlap": 0,
                "existing_users_development_overlap": 0,
                "existing_users_final_overlap": 0,
            }
        ),
        encoding="utf-8",
    )

    rows = [
        {"user_id": "kaggle-training-user", "spotify_id": "s1", "play_count": 2, "source": "kaggle"},
    ]
    tracks = {
        "existing-a": ["s1", "s2", "s3", "s4"],
        "existing-b": ["s1", "s2", "s3", "s5", "s6"],
        "existing-c": ["s1", "s2", "s3", "s7", "s8", "s9"],
        "existing-low": ["s10", "s11"],
    }
    for user_id, spotify_ids in tracks.items():
        rows.extend(
            {
                "user_id": user_id,
                "spotify_id": spotify_id,
                "play_count": index + 1,
                "source": "moodweave_visible",
            }
            for index, spotify_id in enumerate(spotify_ids)
        )
    interactions = pd.DataFrame(rows)
    interactions.to_csv(datasets_dir / "training_interactions.csv", index=False)
    _catalog([f"s{index}" for index in range(1, 12)]).to_csv(
        datasets_dir / "kaggle_catalog_features.csv", index=False
    )
    pd.DataFrame({"spotify_id": [f"s{index}" for index in range(1, 9)]}).to_csv(
        datasets_dir / "shared_candidate_catalog.csv", index=False
    )
    (datasets_dir / "manifest.json").write_text(
        json.dumps(
            {
                "training_interaction_rows_total": len(interactions),
                "kaggle_training_rows": 1,
                "legacy_training_pairs": len(interactions) - 1,
                "kaggle_training_users_with_interactions": 1,
                "legacy_training_users": 4,
            }
        ),
        encoding="utf-8",
    )
    return cohorts_dir, datasets_dir, interactions


class KaggleContext3PrepTests(unittest.TestCase):
    def test_hash_selection_is_deterministic(self):
        users = {"user-a", "user-b", "user-c", "user-d"}
        first = select_development_users(users, user_count=2, seed=42)
        second = select_development_users(reversed(sorted(users)), user_count=2, seed=42)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 2)

    def test_context_assignments_and_negative_sampling(self):
        tracks = {
            "train-a": {f"s{index}": float(index) for index in range(1, 6)},
            "train-b": {f"s{index}": float(index) for index in range(2, 7)},
        }
        contexts, targets = assign_contexts_and_targets(tracks, tracks, seed=42)
        repeat_contexts, repeat_targets = assign_contexts_and_targets(
            dict(reversed(list(tracks.items()))), tracks, seed=42
        )
        self.assertTrue(contexts.equals(repeat_contexts))
        self.assertTrue(targets.equals(repeat_targets))
        self.assertTrue(contexts.groupby("user_id").size().eq(3).all())
        self.assertTrue(
            set(zip(contexts["user_id"], contexts["spotify_id"])).isdisjoint(
                set(zip(targets["user_id"], targets["spotify_id"]))
            )
        )

        candidate_ids = [f"s{index}" for index in range(1, 10)]
        examples = build_training_examples(
            contexts, targets, candidate_ids, seed=42
        )
        self.assertEqual(int(examples["label"].sum()), len(targets))
        self.assertEqual(int(examples["label"].eq(0).sum()), len(targets))
        self.assertTrue(examples["spotify_id"].isin(candidate_ids).all())
        self.assertTrue(examples["history_target_play_count"].eq(0).all())
        negative_pairs = set(
            zip(
                examples.loc[examples["label"].eq(0), "user_id"],
                examples.loc[examples["label"].eq(0), "spotify_id"],
            )
        )
        observed_pairs = set(zip(contexts["user_id"], contexts["spotify_id"])) | set(
            zip(targets["user_id"], targets["spotify_id"])
        )
        self.assertTrue(negative_pairs.isdisjoint(observed_pairs))
        self.assertFalse(
            examples.loc[examples["label"].eq(0)]
            .duplicated(["user_id", "spotify_id"])
            .any()
        )

    def test_development_candidates_are_586_and_keep_all_targets(self):
        candidate_ids = [f"s{index}" for index in range(589)]
        contexts = pd.DataFrame(
            {
                "user_id": ["dev-a"] * 3 + ["dev-b"] * 3,
                "spotify_id": ["s0", "s1", "s2", "s3", "s4", "s5"],
            }
        )
        targets = {
            "dev-a": {"s8", "s9"},
            "dev-b": {"s10"},
        }
        candidates = build_candidate_pairs(
            ["dev-a", "dev-b"], contexts, candidate_ids
        )

        self.assertEqual(candidates.groupby("user_id").size().to_dict(), {
            "dev-a": 586,
            "dev-b": 586,
        })
        for user_id, target_ids in targets.items():
            candidate_ids_for_user = set(
                candidates.loc[candidates["user_id"].eq(user_id), "spotify_id"]
            )
            self.assertTrue(target_ids.issubset(candidate_ids_for_user))

    def test_target_changes_do_not_change_context_derived_features(self):
        catalog = _catalog([f"s{index}" for index in range(1, 9)])
        contexts = pd.DataFrame(
            {
                "user_id": ["u1", "u1", "u1"],
                "spotify_id": ["s1", "s2", "s3"],
                "play_count": [2, 3, 1],
            }
        )
        candidates = build_candidate_pairs(
            ["u1"], contexts, catalog["spotify_id"].tolist(),
            expected_candidate_count=8,
        )
        popularity = pd.DataFrame(
            {
                "spotify_id": catalog["spotify_id"],
                "item_total_plays": [10] * len(catalog),
            }
        )
        target_a = pd.DataFrame({"user_id": ["u1"], "spotify_id": ["s4"]})
        target_b = pd.DataFrame({"user_id": ["u1"], "spotify_id": ["s5"]})
        self.assertNotEqual(
            set(target_a["spotify_id"]), set(target_b["spotify_id"])
        )

        candidates_after_target_change = build_candidate_pairs(
            ["u1"], contexts, catalog["spotify_id"].tolist(),
            expected_candidate_count=8,
        )
        self.assertTrue(candidates.equals(candidates_after_target_change))
        first = build_context_feature_rows(
            candidates, contexts, catalog, popularity
        )
        second = build_context_feature_rows(
            candidates_after_target_change, contexts, catalog, popularity
        )
        pd.testing.assert_frame_equal(first, second)

        training_targets_a = pd.DataFrame(
            {
                "user_id": ["u1"],
                "spotify_id": ["s4"],
                "target_play_count": [1.0],
                "history_target_play_count": [0.0],
            }
        )
        training_targets_b = pd.DataFrame(
            {
                "user_id": ["u1"],
                "spotify_id": ["s4"],
                "target_play_count": [20.0],
                "history_target_play_count": [0.0],
            }
        )
        feature_a = build_context_feature_rows(
            training_targets_a, contexts, catalog, popularity
        ).iloc[0]
        feature_b = build_context_feature_rows(
            training_targets_b, contexts, catalog, popularity
        ).iloc[0]
        context_columns = [
            "user_total_plays_after_target",
            "user_unique_tracks_after_target",
            "artist_play_share",
            "genre_play_share",
            *[f"user_avg_{feature}" for feature in AUDIO_FEATURES],
        ]
        self.assertTrue(feature_a[context_columns].equals(feature_b[context_columns]))

    def test_versioned_artifacts_exclude_development_from_training_aggregates(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_cohorts, source_datasets, original_rows = _source_artifacts(root)
            output_root = root / "context3-v1"
            manifests = prepare_context3_artifacts(
                source_cohorts,
                source_datasets,
                output_root,
                development_user_count=1,
                expected_training_episode_users=2,
                expected_eligible_existing_users=3,
                expected_final_user_count=1,
                expected_source_development_users=1,
                expected_candidate_count=8,
                chunksize=3,
            )

            cohorts_dir = output_root / "cohorts"
            datasets_dir = output_root / "datasets"
            dev_users = set(
                pd.read_csv(cohorts_dir / "development_user_ids.csv")["user_id"]
            )
            training_users = set(
                pd.read_csv(cohorts_dir / "training_user_ids.csv")["user_id"]
            )
            self.assertEqual(len(dev_users), 1)
            self.assertTrue(dev_users.isdisjoint(training_users))
            self.assertNotIn("old-development-user", training_users)

            training_rows = pd.read_csv(datasets_dir / "training_interactions.csv")
            self.assertFalse(set(training_rows["user_id"]) & dev_users)
            self.assertEqual(
                manifests["datasets"]["development_users_in_training_aggregates"],
                False,
            )
            popularity = pd.read_csv(
                datasets_dir / "training_item_popularity.csv"
            ).set_index("spotify_id")["item_total_plays"]
            dev_rows = original_rows[
                original_rows["user_id"].isin(dev_users)
                & original_rows["spotify_id"].isin(popularity.index)
            ]
            for spotify_id in set(dev_rows["spotify_id"]):
                other_training_total = training_rows.loc[
                    training_rows["spotify_id"].eq(spotify_id), "play_count"
                ].sum()
                self.assertEqual(popularity.loc[spotify_id], other_training_total)

            training_examples = pd.read_csv(
                datasets_dir / "training_examples.csv"
            )
            self.assertEqual(
                int(training_examples["label"].sum()),
                manifests["datasets"]["training_positive_pairs"],
            )
            self.assertEqual(
                int(training_examples["label"].eq(0).sum()),
                manifests["datasets"]["training_negative_pairs"],
            )
            self.assertEqual(manifests["cohorts"]["final_user_count"], 1)
            self.assertFalse(manifests["cohorts"]["final_membership_changed"])
            self.assertNotIn("user_ids", manifests["cohorts"])
            self.assertEqual(
                manifests["datasets"]["development_candidate_pairs_per_user"], 5
            )

            with self.assertRaises(FileExistsError):
                prepare_context3_artifacts(
                    source_cohorts,
                    source_datasets,
                    output_root,
                    development_user_count=1,
                    expected_training_episode_users=2,
                    expected_eligible_existing_users=3,
                    expected_final_user_count=1,
                    expected_source_development_users=1,
                    expected_candidate_count=8,
                    chunksize=3,
                )

    def test_refuses_bad_source_overlap_and_unexpected_episode_counts(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_cohorts, source_datasets, _ = _source_artifacts(root)
            output_root = root / "bad-context3"
            manifest_path = source_cohorts / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["training_final_overlap"] = 1
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            arguments = {
                "source_cohorts_dir": source_cohorts,
                "source_datasets_dir": source_datasets,
                "output_root": output_root,
                "development_user_count": 1,
                "expected_training_episode_users": 2,
                "expected_eligible_existing_users": 3,
                "expected_final_user_count": 1,
                "expected_source_development_users": 1,
                "expected_candidate_count": 8,
                "chunksize": 3,
            }
            with self.assertRaisesRegex(ValueError, "zero aggregate overlap"):
                prepare_context3_artifacts(**arguments)
            self.assertFalse(output_root.exists())

            manifest["training_final_overlap"] = 0
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            arguments["expected_training_episode_users"] = 3
            with self.assertRaisesRegex(ValueError, "Training episode-user count"):
                prepare_context3_artifacts(**arguments)
            self.assertFalse(output_root.exists())


if __name__ == "__main__":
    unittest.main()
