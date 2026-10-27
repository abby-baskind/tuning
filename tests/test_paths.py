import tempfile
from pathlib import Path
import unittest

from roms_tuning.paths import load_project_paths, repository_root


class ProjectPathTests(unittest.TestCase):
    def test_repository_root_contains_package_and_configuration(self):
        root = repository_root()
        self.assertTrue((root / "roms_tuning").is_dir())
        self.assertTrue((root / "config").is_dir())

    def test_precedence_is_toml_then_environment_then_override(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "paths.toml"
            config.write_text(
                '[paths]\ncost_root = "/toml/cost"\noptimization_root = "/toml/opt"\n',
                encoding="utf-8",
            )
            paths = load_project_paths(
                config,
                environ={"ROMS_COST_DIR": "/environment/cost"},
                overrides={"cost_root": "/override/cost"},
            )
        self.assertEqual(paths.cost_root, Path("/override/cost"))
        self.assertEqual(paths.optimization_root, Path("/toml/opt"))

    def test_unknown_toml_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "paths.toml"
            config.write_text('[paths]\nwrong = "/tmp"\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unknown path settings"):
                load_project_paths(config, environ={})


if __name__ == "__main__":
    unittest.main()
