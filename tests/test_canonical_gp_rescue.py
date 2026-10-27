import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from roms_tuning import canonical_gp_rescue as gpr
from roms_tuning import canonical_mo_bio as cmo


OPTUNA_AVAILABLE = importlib.util.find_spec("optuna") is not None


def synthetic_archive(count=12):
    _, bounds, _ = cmo.canonical_search_space(Path("config/canonical_parameter_priors_nit.csv"))
    rows = []
    for index in range(count):
        fraction = index / max(count - 1, 1)
        row = {
            "Run Name": f"HIST_{index}",
            "Objective Status": "valid",
            cmo.OBJECTIVE_COLUMNS[0]: 2.0 - 0.5 * fraction,
            cmo.OBJECTIVE_COLUMNS[1]: 0.8 + 0.2 * fraction,
            cmo.COMPARABLE_COST_COLUMN: 1.9 - 0.4 * fraction,
            cmo.CHRP_DIAGNOSTIC_COLUMN: 0.1,
            "dstart_year": 2005 if index % 2 == 0 else 2006,
        }
        for parameter, (low, high) in bounds.items():
            row[parameter] = low + fraction * (high - low)
        rows.append(row)
    return pd.DataFrame(rows)


class GPRescuePureTests(unittest.TestCase):
    def test_effective_bounds_expand_to_eligible_history(self):
        eligible = pd.DataFrame({"x": [-2.0, 1.5, 5.0]})
        table = gpr.effective_bounds_table(eligible, {"x": (0.0, 2.0)})
        self.assertEqual(table.at[0, "Effective GP Low"], -2.0)
        self.assertEqual(table.at[0, "Effective GP High"], 5.0)
        self.assertEqual(table.at[0, "Historical Runs Outside Proposed Bounds"], 2)
        self.assertEqual(gpr.bounds_from_table(table), {"x": (-2.0, 5.0)})

    def test_eligibility_requires_objectives_and_all_active_parameters(self):
        frame = pd.DataFrame(
            {
                "Run Name": ["good", "missing_parameter", "invalid"],
                "Objective Status": ["valid", "valid", "invalid"],
                cmo.OBJECTIVE_COLUMNS[0]: [1.0, 2.0, 3.0],
                cmo.OBJECTIVE_COLUMNS[1]: [0.5, 0.6, 0.7],
                "x": [1.0, np.nan, 2.0],
            }
        )
        eligible, exclusions = gpr.eligible_archive(frame, {"x": (0.0, 3.0)}, {})
        self.assertEqual(eligible["Run Name"].tolist(), ["good"])
        self.assertEqual(set(exclusions["Run Name"]), {"missing_parameter", "invalid"})

    def test_bdenit_uses_historical_union_and_candidate_warning(self):
        eligible = pd.DataFrame(
            {
                "Run Name": ["legacy", "current"],
                "bdenit": [20.0, 1.0],
            }
        )
        bounds = gpr.effective_bounds_table(eligible, {"bdenit": (1.0, 3.0)})
        self.assertEqual(gpr.bounds_from_table(bounds)["bdenit"], (1.0, 20.0))
        candidate = pd.DataFrame(
            [{"Run Name": "GPR_200", "Trial Number": 200, "bdenit": 8.0}]
        )
        diagnostics = gpr.candidate_diagnostics(
            candidate,
            eligible,
            effective_bounds={"bdenit": (1.0, 20.0)},
            proposed_bounds={"bdenit": (1.0, 3.0)},
        )
        self.assertTrue(bool(diagnostics.at[0, "Manual Review Required"]))
        self.assertIn("bdenit exceeds 3", diagnostics.at[0, "bdenit Structural Caution"])


@unittest.skipUnless(OPTUNA_AVAILABLE, "Optuna not installed")
class GPRescueOptunaTests(unittest.TestCase):
    def test_prepare_is_idempotent_and_uses_one_frozen_distribution(self):
        import optuna

        archive = synthetic_archive()
        archive.loc[0, "Run Name"] = "GPR_7"
        first_parameter = cmo.canonical_search_space(
            Path("config/canonical_parameter_priors_nit.csv")
        )[1]
        parameter = next(iter(first_parameter))
        archive.loc[0, parameter] = first_parameter[parameter][0] - 0.25
        with tempfile.TemporaryDirectory() as directory:
            paths = gpr.GPRescueOutputPaths(Path(directory) / "GP-CANONICAL")
            study, imported, bounds, exclusions, fingerprint = gpr.prepare_study(
                archive,
                output_paths=paths,
                priors_file=Path("config/canonical_parameter_priors_nit.csv"),
                components_file=Path("config/canonical_mo_bio_components.csv"),
            )
            self.assertIsInstance(study.sampler, optuna.samplers.GPSampler)
            self.assertEqual(len(study.trials), len(archive))
            self.assertTrue(imported["Import Status"].eq("added").all())
            self.assertTrue(exclusions.empty)
            effective = gpr.bounds_from_table(bounds)
            expected_distribution = effective[parameter]
            for trial in study.trials:
                distribution = trial.distributions[parameter]
                self.assertEqual((distribution.low, distribution.high), expected_distribution)
            gp_import = next(
                trial for trial in study.trials if trial.user_attrs["Run Name"] == "GPR_7"
            )
            self.assertEqual(gp_import.user_attrs["Origin"], "GP")
            self.assertEqual(gp_import.user_attrs["Source Study"], gpr.ARCHIVED_STUDY_NAME)
            self.assertEqual(gp_import.user_attrs["Source Trial Number"], 7.0)
            study_again, imported_again, _, _, fingerprint_again = gpr.prepare_study(
                archive,
                output_paths=paths,
                priors_file=Path("config/canonical_parameter_priors_nit.csv"),
                components_file=Path("config/canonical_mo_bio_components.csv"),
            )
            self.assertEqual(fingerprint_again, fingerprint)
            self.assertEqual(len(study_again.trials), len(archive))
            self.assertTrue(imported_again["Import Status"].eq("already present").all())
            self.assertTrue(paths.manifest_file.is_file())
            loaded = gpr.load_study(paths)
            self.assertIsInstance(loaded.sampler, optuna.samplers.GPSampler)
            expanded = archive.copy()
            extra = expanded.iloc[0].copy()
            extra["Run Name"] = "NEW_OUTSIDE"
            extra[parameter] = expected_distribution[0] - 1.0
            expanded = pd.concat([expanded, extra.to_frame().T], ignore_index=True)
            with self.assertRaisesRegex(ValueError, "outside the frozen GP bounds"):
                gpr.prepare_study(
                    expanded,
                    output_paths=paths,
                    priors_file=Path("config/canonical_parameter_priors_nit.csv"),
                    components_file=Path("config/canonical_mo_bio_components.csv"),
                )

    def test_shared_hypervolume_reference_is_frozen_in_both_studies(self):
        import optuna

        canonical = optuna.create_study(directions=["minimize", "minimize"])
        canonical.add_trial(optuna.trial.create_trial(values=[2.0, 4.0]))
        canonical.add_trial(optuna.trial.create_trial(values=[1.0, 3.0]))
        gp = optuna.create_study(directions=["minimize", "minimize"])
        reference = gpr.freeze_shared_hypervolume_reference(canonical, gp)
        self.assertEqual(reference, [2.1, 4.2])
        canonical.add_trial(optuna.trial.create_trial(values=[10.0, 10.0]))
        self.assertEqual(gpr.freeze_shared_hypervolume_reference(canonical, gp), reference)

    def test_generate_one_candidate_and_register_matching_result(self):
        import optuna

        study = optuna.create_study(
            directions=["minimize", "minimize"],
            sampler=optuna.samplers.GPSampler(seed=7, n_startup_trials=2),
        )
        study.set_user_attr("Effective Numeric Bounds", {"x": [0.0, 1.0]})
        study.set_user_attr("Categorical Choices", {})
        for x, values in [(0.1, [1.0, 0.8]), (0.9, [0.8, 1.0])]:
            study.add_trial(
                optuna.trial.create_trial(
                    params={"x": x},
                    distributions={"x": optuna.distributions.FloatDistribution(0.0, 1.0)},
                    values=values,
                )
            )
        candidate, diagnostics = gpr.generate_candidate(
            study,
            pd.DataFrame({"Run Name": ["old_a", "old_b"], "x": [0.1, 0.9]}),
            proposed_bounds={"x": (0.2, 0.8)},
        )
        self.assertEqual(len(candidate), 1)
        self.assertTrue(candidate.at[0, "Run Name"].startswith("GPR_"))
        self.assertFalse(bool(diagnostics.at[0, "Exact Duplicate"]))
        run_name = candidate.at[0, "Run Name"]
        result = pd.DataFrame(
            [{
                "Run Name": run_name,
                "Objective Status": "valid",
                "x": candidate.at[0, "x"],
                cmo.OBJECTIVE_COLUMNS[0]: 0.7,
                cmo.OBJECTIVE_COLUMNS[1]: 0.7,
                cmo.COMPARABLE_COST_COLUMN: 0.65,
                cmo.CHRP_DIAGNOSTIC_COLUMN: 0.05,
                "dstart_year": 2005,
            }]
        )
        preview = gpr.register_results(study, result, commit=False)
        self.assertEqual(preview.at[0, "Status"], "ready to complete")
        completed = gpr.register_results(study, result, commit=True)
        self.assertEqual(completed.at[0, "Status"], "completed")
        self.assertEqual(study.trials[-1].user_attrs["Origin"], gpr.ORIGIN)
        self.assertEqual(
            study.trials[-1].user_attrs[cmo.COMPARABLE_COST_COLUMN], 0.65
        )


if __name__ == "__main__":
    unittest.main()
