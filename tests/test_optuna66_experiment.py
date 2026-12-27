import importlib.util
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from roms_tuning import candidate_parameter_utils as cpu
from roms_tuning import optuna66_experiment as experiment


ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "config" / "optuna66_bridge_chl_batch.csv"
OPTUNA_AVAILABLE = importlib.util.find_spec("optuna") is not None


def synthetic_anchor() -> pd.Series:
    values = {
        name: float(index + 1) / 100.0
        for index, name in enumerate([*cpu.OPTICS_PARAMETERS, *cpu.SEDIMENT_PARAMETERS])
    }
    values.update(experiment.EXPECTED_ANCHOR_FACTORS)
    values[experiment.BIOLOGICAL_TNU2_PARAMETER] = 1.0
    values["Run Name"] = experiment.ANCHOR_RUN
    return pd.Series(values)


class ExperimentDesignTests(unittest.TestCase):
    def test_spec_is_unique_ten_run_design_with_shared_reproduction(self):
        spec = experiment.load_batch_spec(SPEC)
        self.assertEqual(len(spec), 10)
        self.assertFalse(spec[list(experiment.EXPERIMENT_PARAMETERS)].duplicated().any())
        reproduction = spec.loc[spec["recipe"].eq("optuna66_reproduction")].iloc[0]
        for parameter, expected in experiment.EXPECTED_ANCHOR_FACTORS.items():
            self.assertAlmostEqual(reproduction[parameter], expected)
        self.assertIn("bridge", reproduction["experiment_membership"])
        self.assertIn("chlorophyll", reproduction["experiment_membership"])

    def test_resolved_candidates_change_only_declared_experiment_factors(self):
        spec = experiment.load_batch_spec(SPEC)
        anchor = synthetic_anchor()
        candidates = experiment.resolved_candidate_table(spec, anchor)
        self.assertEqual(candidates["Run Name"].nunique(), 10)
        fixed = set(cpu.OPTICS_PARAMETERS + cpu.SEDIMENT_PARAMETERS) - set(
            experiment.EXPERIMENT_PARAMETERS
        )
        for parameter in fixed:
            self.assertTrue(candidates[parameter].eq(float(anchor[parameter])).all())
        reproduction = candidates.loc[candidates["Recipe"].eq("optuna66_reproduction")].iloc[0]
        for parameter, expected in experiment.EXPECTED_ANCHOR_FACTORS.items():
            self.assertAlmostEqual(reproduction[parameter], expected)

    def test_anchor_validation_rejects_changed_historical_factors(self):
        anchor = synthetic_anchor()
        anchor["wsp"] = 0.3
        with self.assertRaisesRegex(ValueError, "wsp"):
            experiment.select_anchor(pd.DataFrame([anchor]))

    def test_metric_tables_report_dimensional_and_normalized_rmse(self):
        objectives = pd.DataFrame(
            {
                "Run Name": ["O66X_REPRO"],
                "Canonical Cost": [2.0],
                "Canonical Bottom pH Objective": [0.7],
                "Objective Status": ["valid"],
            }
        )
        components = pd.DataFrame(
            {
                "Run Name": ["O66X_REPRO", "O66X_REPRO"],
                "component": ["surface_no3", "chrp_surface_no3"],
                "label": ["Surface NO3", "CHRP Surface NO3"],
                "include_in_total": [True, False],
                "rmse": [4.2, 99.0],
                "normalized_rmse": [1.5, 99.0],
            }
        )
        overview, dimensional, normalized = experiment.experiment_metric_tables(
            objectives, components, run_names=["O66X_REPRO"]
        )
        self.assertEqual(overview.at[0, "Canonical Cost"], 2.0)
        self.assertEqual(dimensional.at["O66X_REPRO", "Surface NO3"], 4.2)
        self.assertEqual(normalized.at["O66X_REPRO", "Surface NO3"], 1.5)
        self.assertNotIn("CHRP Surface NO3", dimensional.columns)


@unittest.skipUnless(OPTUNA_AVAILABLE, "Optuna not installed")
class ExperimentStudyTests(unittest.TestCase):
    def test_prepare_queues_then_activate_materializes_all_trials(self):
        import optuna

        spec = experiment.load_batch_spec(SPEC)
        anchor = synthetic_anchor()
        with tempfile.TemporaryDirectory() as directory:
            paths = experiment.ExperimentPaths(Path(directory))
            study, manifest = experiment.create_and_queue_study(paths, spec, anchor)
            self.assertEqual(len(study.trials), 10)
            self.assertTrue(
                all(trial.state == optuna.trial.TrialState.WAITING for trial in study.trials)
            )
            self.assertTrue(manifest["Trial State"].eq("WAITING").all())
            activated = experiment.activate_waiting_batch(study)
            self.assertEqual(len(activated), 10)
            self.assertEqual(set(activated["Run Name"]), set(spec["run_name"]))
            recovered = experiment.running_batch_table(study)
            self.assertEqual(set(recovered["Run Name"]), set(spec["run_name"]))
            self.assertTrue(
                all(trial.state == optuna.trial.TrialState.RUNNING for trial in study.trials)
            )
            for trial in study.trials:
                expected = spec.loc[spec["run_name"].eq(trial.user_attrs["Run Name"])].iloc[0]
                for parameter in experiment.EXPERIMENT_PARAMETERS:
                    self.assertAlmostEqual(trial.params[parameter], expected[parameter])

    def test_prepare_is_idempotent_for_identical_batch(self):
        spec = experiment.load_batch_spec(SPEC)
        anchor = synthetic_anchor()
        with tempfile.TemporaryDirectory() as directory:
            paths = experiment.ExperimentPaths(Path(directory))
            first, _ = experiment.create_and_queue_study(paths, spec, anchor)
            second, _ = experiment.create_and_queue_study(paths, spec, anchor)
            self.assertEqual(len(first.trials), 10)
            self.assertEqual(len(second.trials), 10)


if __name__ == "__main__":
    unittest.main()
