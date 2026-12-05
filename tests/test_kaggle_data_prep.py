import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.kaggle_data_prep import (
    AUDIO_FEATURES,
    prepare_kaggle_datasets,
)


class KaggleDataPrepTests(unittest.TestCase):
    def test_training_and_development_outputs_are_separate(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "workspace" / "data"
            external_dir = data_dir / "external"
            cohort_dir = (
                data_dir / "processed" / "kaggle_experiments" / "cohorts"
            )
            external_dir.mkdir(parents=True)
            cohort_dir.mkdir(parents=True)

            info_rows = []
            for index in range(1, 6):
                row = {
                    "track_id": f"t{index}",
                    "spotify_id": f"s{index}",
                    "name": f"Song {index}",
                    "artist": f"Artist {index}",
                    "tags": f"tag-{index}, shared",
                    "genre": f"Genre {index}",
                    "year": 2000 + index,
                    "duration_ms": 180_000 + index,
                }
                row.update({feature: 0.25 for feature in AUDIO_FEATURES})
                row["key"] = 2
                row["mode"] = 1
                row["loudness"] = -7.0
                row["tempo"] = 100.0
                row["time_signature"] = 4
                info_rows.append(row)

            alias_row = dict(info_rows[4])
            alias_row.update(
                {
                    "track_id": "t5-alias",
                    "name": "Alternate Song 5",
                    "tags": "ambient, shared",
                    "genre": "Ambient",
                }
            )
            info_rows.append(alias_row)
            music_info_path = external_dir / "Music Info.csv"
            pd.DataFrame(info_rows).to_csv(music_info_path, index=False)
            pd.DataFrame(
                {
                    "spotify_id": [
                        "s1",
                        "s2",
                        "s3",
                        "s4",
                        "legacy-only",
                        "s1",
                    ]
                }
            ).to_csv(data_dir / "musics.csv", index=False)
            pd.DataFrame(
                {
                    "user_id": ["legacy-user", "legacy-user"],
                    "spotify_id": ["s1", "legacy-only"],
                    "play_count": [2, 3],
                }
            ).to_csv(data_dir / "playlists_visible.csv", index=False)
            pd.DataFrame(
                {
                    "track_id": [
                        "t1",
                        "t5",
                        "t1",
                        "t2",
                        "t3",
                        "t4",
                        "t5",
                    ],
                    "user_id": [
                        "train-user",
                        "train-user",
                        "dev-user",
                        "dev-user",
                        "dev-user",
                        "reserved-user",
                        "legacy-user",
                    ],
                    "playcount": [2, 3, 4, 5, 6, 7, 8],
                }
            ).to_csv(external_dir / "User Listening History.csv", index=False)

            pd.DataFrame({"user_id": ["train-user"]}).to_csv(
                cohort_dir / "training_user_ids.csv", index=False
            )
            pd.DataFrame(
                {
                    "user_id": ["dev-user", "dev-user", "dev-user"],
                    "spotify_id": ["s1", "s2", "s3"],
                    "role": ["context", "context", "target"],
                }
            ).to_csv(cohort_dir / "development_assignments.csv", index=False)
            (cohort_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "training_user_count": 1,
                        "development_user_count": 1,
                        "training_development_overlap": 0,
                        "training_final_overlap": 0,
                        "development_final_overlap": 0,
                    }
                ),
                encoding="utf-8",
            )

            output_dir = (
                data_dir / "processed" / "kaggle_experiments" / "datasets"
            )
            summary = prepare_kaggle_datasets(
                music_info_path=music_info_path,
                listening_history_path=external_dir
                / "User Listening History.csv",
                moodweave_music_path=data_dir / "musics.csv",
                moodweave_visible_path=data_dir / "playlists_visible.csv",
                cohort_dir=cohort_dir,
                output_dir=output_dir,
                expected_candidate_count=4,
                expected_training_kaggle_rows=2,
                expected_legacy_rows=1,
            )

            training = pd.read_csv(output_dir / "training_interactions.csv")
            context = pd.read_csv(output_dir / "development_context.csv")
            targets = pd.read_csv(output_dir / "development_targets.csv")
            catalog = pd.read_csv(output_dir / "kaggle_catalog_features.csv")

            self.assertEqual(summary["catalog_items"], 5)
            self.assertEqual(summary["music_info_alias_rows_collapsed"], 1)
            self.assertEqual(summary["kaggle_training_rows"], 2)
            self.assertEqual(summary["legacy_training_pairs"], 1)
            self.assertEqual(summary["development_context_rows"], 2)
            self.assertEqual(summary["development_target_rows"], 1)
            self.assertEqual(set(training["source"]), {"kaggle", "moodweave_visible"})
            self.assertNotIn("reserved-user", set(training["user_id"]))
            self.assertNotIn("dev-user", set(training["user_id"]))
            self.assertEqual(context["spotify_id"].tolist(), ["s1", "s2"])
            self.assertEqual(targets.columns.tolist(), ["user_id", "spotify_id"])
            self.assertEqual(
                set(catalog.loc[catalog["spotify_id"].eq("s5"), "tags"].iloc[0].split(", ")),
                {"ambient", "shared", "tag-5"},
            )
            self.assertEqual(
                {path.name for path in output_dir.iterdir()},
                {
                    "kaggle_catalog_features.csv",
                    "shared_candidate_catalog.csv",
                    "training_interactions.csv",
                    "development_context.csv",
                    "development_targets.csv",
                    "manifest.json",
                },
            )

            existing_manifest = json.loads(
                (output_dir / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertFalse(existing_manifest["models_trained"])
            self.assertFalse(existing_manifest["final_cohort_scored"])


if __name__ == "__main__":
    unittest.main()
