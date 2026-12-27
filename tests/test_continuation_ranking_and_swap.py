import unittest

import pandas as pd

from roms_tuning import continuation_candidates as choose
from roms_tuning import parameter_swap as swap
from roms_tuning.parameter_groups import PARAMETER_GROUPS


class ParameterSwapTests(unittest.TestCase):
    template = (
        "! wsd == 9.0d0\n"
        "   wsd == 2.0d0   ! sinking\n"
        "   bfs == 0.35d0 0.65d0 0.0d0\n"
        "   Hadvection == U3 \\  ! NO3\n"
        "                 U3    ! NH4\n"
    )
    donor = (
        "   wsd == 5.0d0\n"
        "   bfs == 0.65d0 0.35d0 0.0d0\n"
        "   Hadvection == A4 \\\n"
        "                 A4\n"
    )

    def test_reads_lists_and_continued_lines_and_ignores_comments(self):
        settings = swap.read_settings(self.template)
        self.assertEqual(settings["wsd"], "2.0d0")
        self.assertEqual(settings["bfs"], "0.35d0 0.65d0 0.0d0")
        self.assertEqual(settings["Hadvection"], "U3 U3")

    def test_trial_copies_only_named_settings(self):
        trial = swap.build_trial(self.template, self.donor, ["wsd", "bfs", "not_in_file"])
        self.assertEqual(set(swap.find_different_settings(self.template, trial)), {"wsd", "bfs"})
        self.assertIn("bfs == 0.65d0 0.35d0 0.0d0", trial)
        self.assertIn("! sinking", trial)
        self.assertIn("! wsd == 9.0d0", trial)

    def test_each_parameter_is_in_one_group(self):
        names = [name for group in PARAMETER_GROUPS.values() for name in group]
        self.assertEqual(len(names), len(set(names)))


class RankingTests(unittest.TestCase):
    def test_year_adjustment_uses_families_run_in_both_years(self):
        costs = pd.DataFrame({2005: [1.0, 2.0, 9.0], 2006: [2.0, 4.0, None]}, index=list("abc"))
        adjusted, difficulty = choose.adjust_for_year(costs)
        self.assertEqual(difficulty[2006], 2.0)
        self.assertEqual(adjusted.loc["a", 2006], 1.0)

    def test_near_copy_drops_below_a_different_run(self):
        names = ["best", "copy", "different"]
        distance = pd.DataFrame(
            [[0.0, 0.01, 1.0], [0.01, 0.0, 1.0], [1.0, 1.0, 0.0]], index=names, columns=names
        )
        candidates = pd.DataFrame({"Target year": 2008, "Performance": [1.0, 0.95, 0.6]}, index=names)
        order = choose.rank_next_runs(candidates, distance, {}, performance_weight=0.6)
        self.assertEqual(order.index.tolist(), ["best", "different", "copy"])
        performance_only = choose.rank_next_runs(candidates, distance, {}, performance_weight=1.0)
        self.assertEqual(performance_only.index.tolist(), names)


if __name__ == "__main__":
    unittest.main()
