import unittest
import tempfile
from pathlib import Path

import pandas as pd

from src.kaggle_cohorts import (
    assign_development_contexts,
    partition_users,
    prepare_kaggle_cohorts,
)


class KaggleCohortTests(unittest.TestCase):
    def setUp(self):
        self.tracks_by_user = {
            "dev-user": {"track-a", "track-b", "track-c"},
            "final-user": {"track-a", "track-b", "track-c", "track-d"},
            "one-track-user": {"track-a"},
            "two-track-user": {"track-a", "track-b"},
            "existing-user": {"track-a", "track-b", "track-c", "track-d"},
        }
        self.existing_users = {"existing-user"}
        self.kaggle_users = set(self.tracks_by_user) | {"no-shared-track-user"}

    def test_partitions_are_disjoint_and_include_new_users_without_shared_tracks(self):
        cohorts = partition_users(
            self.kaggle_users,
            self.existing_users,
            self.tracks_by_user,
        )

        self.assertEqual(cohorts["development"], {"dev-user"})
        self.assertEqual(cohorts["final"], {"final-user"})
        self.assertEqual(
            cohorts["training"],
            {"one-track-user", "two-track-user", "no-shared-track-user"},
        )
        self.assertTrue(cohorts["training"].isdisjoint(cohorts["development"]))
        self.assertTrue(cohorts["training"].isdisjoint(cohorts["final"]))
        self.assertTrue(cohorts["development"].isdisjoint(cohorts["final"]))
        self.assertNotIn("existing-user", set().union(*cohorts.values()))

    def test_development_assignment_is_deterministic_and_has_two_contexts_one_target(self):
        first = assign_development_contexts(
            self.tracks_by_user, {"dev-user"}, seed=42
        )
        second = assign_development_contexts(
            dict(reversed(list(self.tracks_by_user.items()))),
            {"dev-user"},
            seed=42,
        )

        self.assertEqual(first.to_dict("records"), second.to_dict("records"))
        self.assertEqual(first["role"].value_counts().to_dict(), {"context": 2, "target": 1})
        self.assertEqual(first["spotify_id"].nunique(), 3)

    def test_development_assignment_rejects_non_three_track_users(self):
        with self.assertRaisesRegex(ValueError, "exactly three"):
            assign_development_contexts(
                self.tracks_by_user, {"two-track-user"}, seed=42
            )

    def test_final_users_are_excluded_without_exporting_their_ids(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            workspace = root / "workspace"
            data_dir = workspace / "data"
            external_dir = data_dir / "external"
            external_dir.mkdir(parents=True)

            pd.DataFrame(
                {
                    "track_id": ["t1", "t2", "t3", "t4", "t5"],
                    "spotify_id": ["s1", "s2", "s3", "s4", "s5"],
                }
            ).to_csv(external_dir / "music_info.csv", index=False)
            pd.DataFrame(
                {"spotify_id": ["s1", "s2", "s3", "s4"]}
            ).to_csv(data_dir / "musics.csv", index=False)
            pd.DataFrame({"user_id": ["legacy-user"]}).to_csv(
                data_dir / "playlists_visible.csv", index=False
            )
            pd.DataFrame(
                {
                    "track_id": [
                        "t1",
                        "t2",
                        "t3",
                        "t1",
                        "t2",
                        "t3",
                        "t4",
                        "t1",
                        "t5",
                        "t1",
                    ],
                    "user_id": [
                        "dev-user",
                        "dev-user",
                        "dev-user",
                        "final-user",
                        "final-user",
                        "final-user",
                        "final-user",
                        "train-user",
                        "no-shared-user",
                        "legacy-user",
                    ],
                    "playcount": [1] * 10,
                }
            ).to_csv(external_dir / "history.csv", index=False)

            output_dir = data_dir / "processed" / "cohorts"
            arguments = {
                "music_info_path": external_dir / "music_info.csv",
                "listening_history_path": external_dir / "history.csv",
                "moodweave_music_path": data_dir / "musics.csv",
                "moodweave_visible_path": data_dir / "playlists_visible.csv",
                "output_dir": output_dir,
                "expected_candidate_count": 4,
                "expected_history_rows": 10,
                "expected_development_users": 1,
                "expected_final_users": 1,
            }

            summary = prepare_kaggle_cohorts(**arguments)

            self.assertEqual(summary["training_user_count"], 2)
            self.assertEqual(summary["final_user_count"], 1)
            self.assertEqual(
                {path.name for path in output_dir.iterdir()},
                {
                    "training_user_ids.csv",
                    "development_assignments.csv",
                    "manifest.json",
                },
            )
            training_users = set(
                pd.read_csv(
                    output_dir / "training_user_ids.csv", dtype={"user_id": "string"}
                )["user_id"]
            )
            development_users = set(
                pd.read_csv(
                    output_dir / "development_assignments.csv",
                    dtype={"user_id": "string"},
                )["user_id"]
            )
            self.assertNotIn("final-user", training_users)
            self.assertNotIn("final-user", development_users)

            repeated_summary = prepare_kaggle_cohorts(**arguments)
            self.assertEqual(summary, repeated_summary)

if __name__ == "__main__":
    unittest.main()
