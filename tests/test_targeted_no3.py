"""Tests for targeted NO3 analysis and guarded candidate planning."""

import importlib.util
import unittest

import numpy as np
import pandas as pd

from roms_tuning import targeted_no3 as tno3


class TargetedNO3Tests(unittest.TestCase):

  def test_pooled_no3_rmse_uses_observation_counts(self):
    components = pd.DataFrame([
        {"Run Name": "run", "component": "surface_no3", "status": "calculated",
         "rmse": 2.0, "bias": 1.0, "observation_count": 75},
        {"Run Name": "run", "component": "bottom_no3", "status": "calculated",
         "rmse": 4.0, "bias": 3.0, "observation_count": 25},
    ])

    metrics = tno3.pooled_no3_metrics(components)

    self.assertAlmostEqual(metrics.at[0, "Pooled NO3 RMSE"], np.sqrt(7.0))
    self.assertAlmostEqual(metrics.at[0, "Pooled NO3 Bias"], 1.5)
    self.assertEqual(metrics.at[0, "NO3 Observation Count"], 100)

  def test_candidate_recipes_inherit_anchor_and_validate_bounds(self):
    parameters = ["x", "y"]
    anchor = pd.Series({"Run Name": "anchor", "x": 0.25, "y": 0.75})
    candidates = tno3.build_targeted_candidates(
        anchor, {"lower_x": {"x": 0.1}}, parameters,
        {"x": (0.0, 1.0), "y": (0.0, 1.0)},
    )

    self.assertEqual(candidates.at[0, "x"], 0.1)
    self.assertEqual(candidates.at[0, "y"], 0.75)
    self.assertEqual(candidates.at[0, "Anchor Run"], "anchor")

    with self.assertRaisesRegex(ValueError, "outside"):
      tno3.build_targeted_candidates(
          anchor, {"bad": {"x": 2.0}}, parameters,
          {"x": (0.0, 1.0), "y": (0.0, 1.0)},
      )

    with self.assertRaisesRegex(ValueError, "Anchor contains values outside"):
      tno3.build_targeted_candidates(
          pd.Series({"Run Name": "outside", "x": 1.5, "y": 0.75}),
          {"valid_override": {"x": 0.5}}, parameters,
          {"x": (0.0, 1.0), "y": (0.0, 1.0)},
      )

  def test_bootstrap_spearman_reports_stable_direction(self):
    frame = pd.DataFrame({
        "x": np.arange(20, dtype=float),
        "NO3": np.arange(20, dtype=float) * 2,
    })

    result = tno3.bootstrap_spearman(
        frame, ["x"], ["NO3"], repeats=100, random_state=3
    )

    self.assertAlmostEqual(result.at[0, "Spearman"], 1.0)
    self.assertTrue(result.at[0, "Stable Direction"])

  def test_value_recommendation_moves_partway_toward_promising_median(self):
    frame = pd.DataFrame({
        "x": np.arange(10, dtype=float),
        "Pooled NO3 RMSE": np.arange(10, dtype=float),
        "Canonical Cost": [1.0] * 10,
        "Canonical Bottom pH Objective": [0.5] * 10,
    })
    evidence = pd.DataFrame([{
        "Parameter": "x", "Evidence tier": "High", "Spearman direction": 1.0,
    }])
    groups, recommendations = tno3.parameter_value_recommendations(
        frame, ["x"], {"x": (0.0, 10.0)}, evidence,
        pd.Series({"x": 8.0}), good_fraction=0.5, minimum_leaders=5,
    )

    self.assertEqual(int(groups["NO3 Leader"].sum()), 5)
    self.assertEqual(
        recommendations.at[0, "Recommendation Status"],
        "Recommended for a controlled test",
    )
    self.assertAlmostEqual(recommendations.at[0, "Reference Median"], 2.0)
    self.assertAlmostEqual(recommendations.at[0, "Suggested Test Value"], 5.0)

  @unittest.skipUnless(importlib.util.find_spec("optuna"), "Optuna not installed")
  def test_enqueue_waits_and_refuses_unresolved_study(self):
    import optuna

    study = optuna.create_study(directions=["minimize", "minimize"])
    candidates = pd.DataFrame([{
        "Recipe": "test", "Anchor Run": "anchor", "Changed Parameters": "x",
        "x": 0.2,
    }])
    queued = tno3.enqueue_targeted_candidates(
        study, candidates, ["x"], batch_id="batch",
        batch_fingerprint_value="fingerprint", objective_version="objective",
        study_fingerprint="study-fingerprint",
    )

    self.assertEqual(queued.at[0, "State"], "WAITING")
    self.assertEqual(study.trials[0].state, optuna.trial.TrialState.WAITING)
    self.assertEqual(study.trials[0].user_attrs["Origin"], "Targeted NO3 repair")
    with self.assertRaisesRegex(RuntimeError, "Resolve existing"):
      tno3.enqueue_targeted_candidates(
          study, candidates, ["x"], batch_id="batch-2",
          batch_fingerprint_value="fingerprint-2", objective_version="objective",
          study_fingerprint="study-fingerprint",
      )
