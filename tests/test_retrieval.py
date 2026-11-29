import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from contextual_memory.evaluation import evaluate, summarize
from contextual_memory.retrieval import ABLATION, M0, M1, M2, Scores, combined_query, experiment_texts
from contextual_memory.schema import Case, Memory


class RetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.case = Case(
            "example_01", "cue",
            Memory("z_target", "target definition", "target storage"),
            Memory("a_competitor", "competitor definition", "competitor storage"),
            "", "target scene", "competitor scene",
        )
        self.embeddings = {
            "cue": np.array([0.6, 0.8]),
            "target definition": np.array([1, 0]),
            "competitor definition": np.array([0, 1]),
            "target storage": np.array([1, 0]),
            "competitor storage": np.array([0, 1]),
            "target scene": np.array([1, 0]),
            "competitor scene": np.array([0, 1]),
            combined_query("cue", "target scene"): np.array([1, 0]),
            combined_query("cue", "competitor scene"): np.array([0, 1]),
        }
        self.results = evaluate([self.case], (M0, M1, M2), self.embeddings)
        self.trials = self.results.set_index(["model", "condition"])

    def test_neutral_and_baseline_scores_are_identical(self) -> None:
        columns = ["target_score", "competitor_score", "target_rank", "delta_margin"]
        baseline = self.trials.loc["M0", columns]
        neutral = self.results.loc[self.results["condition"] == "neutral", columns]
        for group in (baseline, neutral):
            self.assertEqual(len(group.drop_duplicates()), 1)
            self.assertEqual(group.iloc[0].to_list(), [0.6, 0.8, 2, 0.0])
        self.assertEqual(
            list(experiment_texts([self.case], (M0,))),
            ["cue", "target definition", "competitor definition"],
        )

    def test_weighted_scores_and_paired_delta_track_a_rank_flip(self) -> None:
        row = self.trials.loc[("M1", "compatible")]
        self.assertAlmostEqual(row["target_score"], 0.72)
        self.assertAlmostEqual(row["competitor_score"], 0.56)
        self.assertAlmostEqual(row["margin"], 0.16)
        self.assertAlmostEqual(row["delta_margin"], 0.36)
        self.assertEqual(row["target_rank"], 1)
        self.assertTrue(row["rank_changed"])
        self.assertAlmostEqual(self.trials.loc[("M1", "competing"), "delta_margin"], -0.24)

    def test_combined_query_uses_the_memory_text_embeddings(self) -> None:
        row = self.trials.loc[("M2", "compatible")]
        self.assertEqual(row["target_score"], 1.0)
        self.assertEqual(row["competitor_score"], 0.0)
        self.assertAlmostEqual(row["delta_margin"], 1.2)
        self.assertEqual(len(summarize(self.results)), 9)

    def test_zero_context_weight_reproduces_the_baseline(self) -> None:
        ablation = evaluate([self.case], ABLATION, self.embeddings)
        score_columns = ["target_score", "competitor_score", "delta_margin", "target_rank"]
        pd.testing.assert_frame_equal(
            ablation.loc[ablation["alpha"] == 1.0, score_columns].reset_index(drop=True),
            self.trials.loc["M0", score_columns].reset_index(drop=True),
        )

    def test_tie_break_is_independent_of_the_target_label(self) -> None:
        swapped = replace(self.case, target=self.case.competitor, competitor=self.case.target)
        self.assertEqual(Scores(0.5, 0.5).winner(self.case), "a_competitor")
        self.assertEqual(Scores(0.5, 0.5).winner(swapped), "a_competitor")

    def test_schema_enforces_empty_neutral_context(self) -> None:
        with self.assertRaisesRegex(ValueError, "neutral_context must be empty"):
            replace(self.case, neutral_context="A room.")


if __name__ == "__main__":
    unittest.main()
