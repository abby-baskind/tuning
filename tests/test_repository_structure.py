import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
ACTIVE_NOTEBOOKS = (
    ROOT / "notebooks/tuning/CandidateParameterSetsBio_MultiObjectiveTPE.ipynb",
    ROOT / "notebooks/tuning/CandidateParameterSetsBio_Canonical.ipynb",
    ROOT / "notebooks/tuning/CandidateParameterSetsBio_Canonical_GP.ipynb",
    ROOT / "notebooks/tuning/OPTUNA66BridgeChlorophyllExperiment.ipynb",
    ROOT / "notebooks/tuning/CandidateParameterSetsPhysical.ipynb",
    ROOT / "notebooks/evaluation/cost_function_v2.ipynb",
    ROOT / "notebooks/evaluation/OPTUNA_66_skill_analysis.ipynb",
    ROOT / "notebooks/evaluation/ParameterAnalysis.ipynb",
    ROOT / "notebooks/evaluation/CanonicalBioTuningUpdate.ipynb",
    ROOT / "notebooks/boundary/marine/MarineBoundaryNO3.ipynb",
    ROOT / "notebooks/boundary/marine/NO3MarineBoundary_Data.ipynb",
    ROOT / "notebooks/boundary/marine/PONMarineBoundary_Data.ipynb",
    ROOT / "notebooks/boundary/marine/PONBoundarySensitivity.ipynb",
)


class RepositoryStructureTests(unittest.TestCase):
    def test_expected_top_level_directories_exist(self):
        for name in ("config", "docs", "notebooks", "records", "roms_tuning", "scripts", "tests"):
            self.assertTrue((ROOT / name).is_dir(), name)

    def test_active_notebooks_are_output_free_and_path_managed(self):
        forbidden = "/Users/akbaskind/Desktop/COST_FILES"
        for path in ACTIVE_NOTEBOOKS:
            with self.subTest(notebook=path.name):
                payload = json.loads(path.read_text(encoding="utf-8"))
                code = "\n".join(
                    "".join(cell.get("source", []))
                    for cell in payload["cells"]
                    if cell.get("cell_type") == "code"
                )
                self.assertNotIn(forbidden, code)
                self.assertIn("roms_tuning", code)
                self.assertEqual(
                    sum(len(cell.get("outputs", [])) for cell in payload["cells"]),
                    0,
                )

    def test_private_local_path_file_is_ignored(self):
        gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("/local_paths.toml", gitignore)
        self.assertTrue((ROOT / "local_paths.example.toml").is_file())


if __name__ == "__main__":
    unittest.main()
