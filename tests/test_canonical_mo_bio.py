import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from roms_tuning import candidate_parameter_utils as cpu

from roms_tuning.canonical_mo_bio import (
    CHRP_DIAGNOSTIC_COLUMN,
    COMPARABLE_COST_COLUMN,
    GUARDRAIL_COMPONENTS,
    GUARDRAIL_CONSTRAINTS_ATTR,
    GUARDRAIL_FEASIBLE_ATTR,
    GUARDRAIL_VIOLATIONS_ATTR,
    CanonicalOutputPaths,
    ComponentSpec,
    OBJECTIVE_VERSION,
    add_guardrail_diagnostics,
    calculate_component,
    canonical_objective_exclusions,
    canonical_search_space,
    canonical_study_profile,
    enqueue_opening_trials,
    inherit_hypervolume_reference,
    optimizer_family,
    parse_tracer_advection,
    evaluate_cost_file,
    load_component_specs,
    load_guardrails,
    lock_existing_observation_standards,
    observation_population_fingerprint,
)


def spec(**overrides):
    values = dict(
        component="test",
        label="Test",
        source="Synthetic",
        model_variable="model",
        observation_variable="observation",
        depth=None,
        weight=2.0,
        error_mode="absolute",
        error_value=1.0,
        include_in_total=True,
        bottom_ph_objective=False,
        required=True,
        pool_into=None,
    )
    values.update(overrides)
    return ComponentSpec(**values)


class CanonicalMoBioTests(unittest.TestCase):
    def test_total_rmse_includes_bias_and_uses_observation_error(self):
        observation = np.array([0.0, 2.0])
        model = observation + 2.0
        result = calculate_component(model, observation, spec())
        # obs variance=1, error variance=1, MSE=4
        self.assertAlmostEqual(result["normalized_mse"], 2.0)
        self.assertAlmostEqual(result["normalized_rmse"], np.sqrt(2.0))
        self.assertAlmostEqual(result["weighted_contribution"], 8.0)
        self.assertAlmostEqual(result["bias"], 2.0)

    def test_population_variance_is_used(self):
        observation = np.array([0.0, 2.0])
        result = calculate_component(observation, observation, spec(error_value=0.0))
        self.assertAlmostEqual(result["observation_std_ddof0"], 1.0)
        self.assertEqual(result["normalized_mse"], 0.0)

    def test_incomplete_model_coverage_invalidates_component(self):
        result = calculate_component(
            np.array([1.0, np.nan, 3.0]),
            np.array([1.0, 2.0, np.nan]),
            spec(),
        )
        self.assertEqual(result["status"], "incomplete_model_coverage")
        self.assertEqual(result["observation_count"], 2)
        self.assertEqual(result["paired_count"], 1)
        self.assertAlmostEqual(result["model_coverage"], 0.5)
        self.assertTrue(np.isnan(result["weighted_contribution"]))

    def test_nonfinite_observations_do_not_reduce_coverage(self):
        result = calculate_component(
            np.array([1.0, 999.0, 3.0]),
            np.array([1.0, np.nan, 3.0]),
            spec(),
        )
        self.assertEqual(result["status"], "calculated")
        self.assertEqual(result["observation_count"], 2)
        self.assertEqual(result["paired_count"], 2)

    def test_mean_fraction_error_matches_legacy_sediment_rule(self):
        result = calculate_component(
            np.array([-1.0, -3.0]),
            np.array([-2.0, -2.0]),
            spec(error_mode="mean_fraction", error_value=1.0),
        )
        self.assertAlmostEqual(result["observational_error"], 2.0)
        self.assertAlmostEqual(result["normalization_variance"], 4.0)

    def test_component_configuration_pools_surface_chrp_only(self):
        specs = load_component_specs()
        chrp = [item for item in specs if item.source == "CHRP"]
        self.assertEqual(len(chrp), 3)
        self.assertTrue(all(not item.include_in_total for item in chrp))
        self.assertTrue(all(not item.required for item in chrp))
        self.assertEqual(
            {item.pool_into for item in chrp},
            {"surface_no3", "surface_nh4", "surface_si"},
        )
        self.assertEqual(sum(item.bottom_ph_objective for item in specs), 1)

    def test_cost_file_objectives_use_squared_weights_and_bottom_rmse(self):
        from netCDF4 import Dataset

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cost.nc"
            with Dataset(path, mode="w") as dataset:
                dataset.createDimension("Depth", 2)
                dataset.createDimension("Sample", 2)
                observation = dataset.createVariable(
                    "pH_obs", "f8", ("Depth", "Sample")
                )
                model = dataset.createVariable(
                    "pH_mod", "f8", ("Depth", "Sample")
                )
                observation[:] = [[0.0, 2.0], [1.0, 3.0]]
                model[:] = [[1.0, 3.0], [3.0, 5.0]]
            specs = (
                spec(
                    component="surface",
                    depth="Surface",
                    weight=1.0,
                    model_variable="pH_mod",
                    observation_variable="pH_obs",
                    bottom_ph_objective=False,
                ),
                spec(
                    component="bottom",
                    depth="Bottom",
                    weight=2.0,
                    model_variable="pH_mod",
                    observation_variable="pH_obs",
                    bottom_ph_objective=True,
                ),
            )
            _, summary = evaluate_cost_file(path, specs, run_name="synthetic")
        # Surface: 1 / (1 + 1) * 1^2 = 0.5.
        # Bottom: 4 / (1 + 1) * 2^2 = 8; objective two=sqrt(2).
        # Ward's outer 1/M averages the two weighted components.
        self.assertAlmostEqual(summary["Canonical Cost"], 8.5 / 2)
        self.assertAlmostEqual(
            summary["Canonical Bottom pH Objective"], np.sqrt(2.0)
        )
        self.assertEqual(summary["Objective Status"], "valid")

    def test_surface_chrp_pairs_are_pooled_but_comparable_cost_is_plt_only(self):
        from netCDF4 import Dataset

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cost.nc"
            with Dataset(path, mode="w") as dataset:
                dataset.createDimension("Depth", 2)
                dataset.createDimension("Sample", 2)
                for name, values in {
                    "NO3_obs": [[0.0, 2.0], [0.0, 0.0]],
                    "NO3_mod": [[1.0, 3.0], [0.0, 0.0]],
                    "NO3_chrp_obs": [[2.0, 4.0], [np.nan, np.nan]],
                    "NO3_chrp_mod": [[3.0, 5.0], [np.nan, np.nan]],
                }.items():
                    variable = dataset.createVariable(name, "f8", ("Depth", "Sample"))
                    variable[:] = values
            specs = (
                spec(
                    component="surface_no3",
                    source="PLT",
                    model_variable="NO3_mod",
                    observation_variable="NO3_obs",
                    depth="Surface",
                    weight=1.0,
                    error_value=0.0,
                    bottom_ph_objective=True,
                ),
                spec(
                    component="chrp_surface_no3",
                    source="CHRP",
                    model_variable="NO3_chrp_mod",
                    observation_variable="NO3_chrp_obs",
                    depth="Surface",
                    weight=1.0,
                    error_value=0.0,
                    include_in_total=False,
                    bottom_ph_objective=False,
                    required=False,
                    pool_into="surface_no3",
                ),
            )
            components, summary = evaluate_cost_file(
                path, specs, run_name="synthetic", model_year=2006
            )
        canonical = components.loc[components["component"].eq("surface_no3")].iloc[0]
        self.assertEqual(canonical["observation_count"], 4)
        self.assertEqual(canonical["supplemental_observation_count"], 2)
        self.assertAlmostEqual(summary["Canonical Cost"], 0.5)
        self.assertAlmostEqual(summary[COMPARABLE_COST_COLUMN], 1.0)
        self.assertAlmostEqual(summary[CHRP_DIAGNOSTIC_COLUMN], 1.0)

    def test_observation_fingerprint_includes_mask_and_values(self):
        base = np.array([1.0, np.nan, 2.0])
        self.assertEqual(
            observation_population_fingerprint(base),
            observation_population_fingerprint(base.copy()),
        )
        self.assertNotEqual(
            observation_population_fingerprint(base),
            observation_population_fingerprint(np.array([1.0, 0.0, 2.0])),
        )

    def test_existing_observation_standard_is_locked(self):
        existing = pd.DataFrame(
            [{
                "Model Year": 2005,
                "component": "surface_ph",
                "Expected Observation Count": 10,
                "Observation Fingerprint": "accepted",
            }]
        )
        discovered = pd.DataFrame(
            [{
                "Model Year": 2005,
                "component": "surface_ph",
                "Expected Observation Count": 12,
                "Observation Fingerprint": "new-modal",
            }]
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "standards.csv"
            existing.to_csv(path, index=False)
            locked = lock_existing_observation_standards(discovered, path)
        self.assertEqual(locked.iloc[0]["Expected Observation Count"], 10)
        self.assertEqual(locked.iloc[0]["Observation Fingerprint"], "accepted")
        self.assertFalse(bool(locked.iloc[0]["Standard Matches Current Modal"]))

    def test_missing_cost_file_is_in_objective_exclusion_log(self):
        archive = pd.DataFrame(
            [{
                "Run Name": "missing",
                "Cost File": "missing.nc",
                "dstart_year": 2005,
                "Objective Status": "incomplete",
                "Cost Status": "ERROR: file not found",
            }]
        )
        exclusions = canonical_objective_exclusions(archive, pd.DataFrame())
        self.assertEqual(exclusions.iloc[0]["Run Name"], "missing")
        self.assertEqual(exclusions.iloc[0]["component"], "<whole run>")

    def test_output_paths_are_isolated(self):
        paths = CanonicalOutputPaths(Path("/tmp/MO-BIO-CANONICAL"))
        self.assertEqual(
            paths.study_database,
            Path("/tmp/MO-BIO-CANONICAL/optuna/model_calibration_bio_canonical_cbn.db"),
        )
        self.assertNotIn("/MO-BIO/", str(paths.study_database))
        self.assertIn("canonical", OBJECTIVE_VERSION)
        self.assertEqual(
            paths.continuation_manifest_file(2006),
            Path("/tmp/MO-BIO-CANONICAL/candidates/cbn/continuations/2006/continuation_manifest.csv"),
        )
        self.assertEqual(
            paths.archive_file,
            Path("/tmp/MO-BIO-CANONICAL/cache/cbn/Model_Run_Summary_Bio_Canonical.csv"),
        )

    def test_archived_profile_is_explicitly_nonwritable(self):
        profile = canonical_study_profile("v2_archive")
        paths = profile.output_paths(Path("/tmp/MO-BIO-CANONICAL"))
        self.assertFalse(profile.writable)
        self.assertFalse(paths.study_writable)
        self.assertEqual(paths.study_database.name, "model_calibration_bio_canonical_v2.db")

    def test_nit_prior_file_has_the_approved_sixteen_parameter_space(self):
        _, numeric, categorical = canonical_search_space(
            Path("config/canonical_parameter_priors_nit.csv")
        )
        self.assertEqual(len(numeric), 16)
        self.assertEqual(numeric["bgamma7"], (0.1, 0.3))
        self.assertEqual(numeric["bnit"], (0.05, 0.2))
        self.assertEqual(numeric["bdenit"], (1.0, 3.0))
        self.assertIn("reg2", numeric)
        self.assertIn("bgamma4", numeric)
        self.assertEqual(categorical, {})

    def test_v3_profile_preserves_search_space_and_changes_objective_inputs(self):
        profile = canonical_study_profile("v3_no3")
        self.assertFalse(profile.writable)
        self.assertEqual(profile.run_name_prefix, "CB3N_")
        self.assertEqual(profile.objective_version, OBJECTIVE_VERSION)
        self.assertEqual(
            profile.components_file(Path("config")),
            Path("config/canonical_mo_bio_components_no3.csv"),
        )
        archived = canonical_study_profile("nit_archive")
        self.assertFalse(archived.writable)
        self.assertEqual(archived.run_name_prefix, "CB2E1_")

    def test_cbn_profile_and_search_space_match_approved_setup(self):
        profile = canonical_study_profile("cbn")
        self.assertTrue(profile.writable)
        self.assertEqual(profile.study_name, "model_calibration_bio_canonical_cbn")
        self.assertEqual(profile.run_name_prefix, "CBN_")
        priors, numeric, categorical = canonical_search_space(
            profile.priors_file(Path("config"))
        )
        self.assertEqual(len(numeric), 16)
        self.assertEqual(numeric["bdenit"], (3.0, 10.0))
        self.assertEqual(categorical["bgamma3"], (0.1, 0.15))
        fixed = priors.set_index("parameter")["fixed_value"]
        self.assertAlmostEqual(float(fixed["wsp"]), 0.1)
        self.assertAlmostEqual(float(fixed["Chl2cs1_m"]), 0.02)
        self.assertAlmostEqual(float(fixed["Chl2cs2_m"]), 0.04)
        self.assertAlmostEqual(float(fixed["bUmax_nspc1"]), 0.0044)

    def test_cbn_opening_trials_are_idempotent(self):
        try:
            import optuna
        except ModuleNotFoundError:
            self.skipTest("Optuna not installed")
        _, numeric, categorical = canonical_search_space(
            Path("config/canonical_parameter_priors_cbn.csv")
        )
        source = {
            "Run Name": "O66X_BD716_W01",
            **{name: (low + high) / 2 for name, (low, high) in numeric.items()},
            "bgamma3": 0.1,
        }
        source["bdenit"] = 7.16146577690652
        study = optuna.create_study(directions=["minimize", "minimize"])
        first = enqueue_opening_trials(
            study, pd.DataFrame([source]),
            numeric_bounds=numeric, categorical_choices=categorical,
        )
        second = enqueue_opening_trials(
            study, pd.DataFrame([source]),
            numeric_bounds=numeric, categorical_choices=categorical,
        )
        self.assertEqual(first["Status"].tolist(), ["enqueued", "enqueued"])
        self.assertEqual(second["Status"].tolist(), ["already present", "already present"])
        self.assertEqual(len(study.trials), 2)
        self.assertEqual(study.trials[0].system_attrs["fixed_params"]["bgamma3"], 0.15)
        self.assertEqual(study.trials[1].system_attrs["fixed_params"]["bdenit"], 10.0)

    def test_v3_component_weights_are_nitrate_prioritized(self):
        specs = {
            item.component: item
            for item in load_component_specs(
                Path("config/canonical_mo_bio_components_no3.csv")
            )
        }
        for component in ("surface_ph", "bottom_ph", "surface_oxygen", "bottom_oxygen"):
            self.assertEqual(specs[component].weight, 1.0)
        self.assertAlmostEqual(specs["surface_no3"].weight, np.sqrt(3.0))
        self.assertAlmostEqual(specs["bottom_no3"].weight, np.sqrt(3.0))
        self.assertAlmostEqual(specs["surface_no3"].weight**2, 3.0)
        self.assertTrue(specs["bottom_ph"].bottom_ph_objective)

    def test_frozen_guardrails_match_approved_pareto_envelope(self):
        limits, metadata = load_guardrails(
            Path("config/canonical_no3_guardrails.toml")
        )
        self.assertEqual(tuple(limits), GUARDRAIL_COMPONENTS)
        self.assertAlmostEqual(limits["surface_ph"], 0.819984060602758)
        self.assertAlmostEqual(limits["bottom_ph"], 0.892500423946396)
        self.assertAlmostEqual(limits["surface_oxygen"], 0.730699179585211)
        self.assertAlmostEqual(limits["bottom_oxygen"], 0.653996725890968)
        self.assertEqual(metadata["reference_year"], 2005)
        self.assertEqual(len(metadata["reference_runs"]), 7)

    def test_guardrail_diagnostics_require_all_four_limits(self):
        limits, _ = load_guardrails(Path("config/canonical_no3_guardrails.toml"))
        at_limit = {
            "Run Name": "at_limit",
            **{
                f"Canonical Component: {name}": value**2
                for name, value in limits.items()
            },
        }
        above = dict(at_limit, **{
            "Run Name": "above",
            "Canonical Component: surface_ph": (limits["surface_ph"] * 1.01) ** 2,
        })
        result = add_guardrail_diagnostics(pd.DataFrame([at_limit, above]), limits)
        self.assertTrue(bool(result.loc[0, GUARDRAIL_FEASIBLE_ATTR]))
        self.assertFalse(bool(result.loc[1, GUARDRAIL_FEASIBLE_ATTR]))
        self.assertEqual(result.loc[1, GUARDRAIL_VIOLATIONS_ATTR], "surface_ph")
        self.assertEqual(len(result.loc[0, GUARDRAIL_CONSTRAINTS_ATTR]), 4)

    def test_optimizer_families_use_the_most_specific_prefix(self):
        self.assertEqual(
            optimizer_family("CB3N_160"), "Canonical nitrate-guarded TPE"
        )
        self.assertEqual(optimizer_family("CB2E1_140"), "Canonical nitrogen TPE")
        self.assertEqual(
            optimizer_family("OPTUNA_BIO_CANONICAL_V2_136"),
            "Canonical v2 TPE",
        )
        self.assertEqual(optimizer_family("OPTUNA_BIO_MO_110"), "MO-BIO TPE")
        self.assertEqual(optimizer_family("GPR_134"), "GP")
        self.assertEqual(optimizer_family("hand_tuned"), "Historical/manual")

    def test_hypervolume_reference_is_inherited_without_recalculation(self):
        class Study:
            def __init__(self, name, attrs):
                self.study_name = name
                self.user_attrs = dict(attrs)

            def set_user_attr(self, key, value):
                self.user_attrs[key] = value

        source = Study(
            "archive",
            {
                "Hypervolume Reference Point": [12.0, 3.0],
                "Hypervolume Reference Version": "canonical_shared_v1",
            },
        )
        target = Study("nit", {})
        inherited = inherit_hypervolume_reference(source, target)
        self.assertEqual(inherited, [12.0, 3.0])
        self.assertEqual(
            target.user_attrs["Hypervolume Reference Point"], [12.0, 3.0]
        )

    def test_current_prior_file_defines_a_valid_search_space(self):
        priors, numeric, categorical = canonical_search_space(
            Path("config/canonical_parameter_priors.csv")
        )
        self.assertEqual(len(priors), 38)
        self.assertTrue(numeric)
        self.assertTrue(all(low < high for low, high in numeric.values()))
        self.assertFalse(priors["decision"].eq("review").any())
        self.assertEqual(categorical, {})

    def test_biological_advection_validation_requires_every_u3_c4_tracer(self):
        def block(keyword, code):
            lines = [f"{keyword} == {code} ! idbio({1:2d})"]
            lines.extend(
                f"             {code} ! idbio({index:2d})"
                for index in range(2, 16)
            )
            return "\n".join(lines)

        valid = block("Hadvection", "U3") + "\n" + block("Vadvection", "C4")
        result = cpu.validate_biological_advection_texts(
            {"candidate": valid},
            horizontal_code="U3",
            vertical_code="C4",
            biological_tracer_count=15,
        )
        self.assertEqual(result.iloc[0]["Horizontal Tracers Validated"], 15)
        self.assertEqual(result.iloc[0]["Vertical Tracers Validated"], 15)

        invalid = valid.replace("C4 ! idbio(15)", "A4 ! idbio(15)")
        with self.assertRaisesRegex(ValueError, "Vadvection tracer 15"):
            cpu.validate_biological_advection_texts(
                {"candidate": invalid},
                horizontal_code="U3",
                vertical_code="C4",
                biological_tracer_count=15,
            )

    def test_all_tracer_advection_text_is_parsed(self):
        parsed = parse_tracer_advection(
            "ADVECTION: HORIZONTAL VERTICAL\n"
            "temp: Upstream3 Centered4\n"
            "salt: Akima4 Akima4\n"
            "NO3: Upstream3 Centered4\n"
        )
        self.assertEqual(parsed["temp"], ("Upstream3", "Centered4"))
        self.assertEqual(parsed["salt"], ("Akima4", "Akima4"))
        self.assertEqual(parsed["NO3"], ("Upstream3", "Centered4"))
        self.assertNotIn("ADVECTION", parsed)


if __name__ == "__main__":
    unittest.main()
