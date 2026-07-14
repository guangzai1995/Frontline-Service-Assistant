import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

EXPECTED_SCRIPTS = (
    "src/chongqing/analyze_results.py",
    "src/chongqing/augment_data.py",
    "src/chongqing/convert_xlsx_to_json.py",
    "src/chongqing/evaluate.py",
    "src/chongqing/process_data.py",
    "src/chongqing/sample_json.py",
    "src/chongqing/legacy/evaluate.py",
    "src/chongqing/legacy/evaluate_hierarchical.py",
    "src/chongqing/legacy/process_chongqing_data.py",
    "src/chongqing/legacy/process_data.py",
    "src/guizhou_jiangxi/evaluate.py",
    "src/guizhou_jiangxi/process_data.py",
)

REMOVED_PATHS = (
    "src/chongqing/analyze_eval_results.py",
    "src/chongqing/apply_chongqin_augmentation.py",
    "src/chongqing/evalutation.py",
    "src/chongqing/process_chongqin_data.py",
    "src/chongqing/bak",
    "src/guizhou_jiangxi/evalutation.py",
)


class RepositoryHygieneTests(unittest.TestCase):
    def test_expected_script_layout(self):
        for relative_path in EXPECTED_SCRIPTS:
            self.assertTrue((ROOT / relative_path).is_file(), relative_path)
        for relative_path in REMOVED_PATHS:
            self.assertFalse((ROOT / relative_path).exists(), relative_path)

    def test_env_example_contains_only_safe_values(self):
        expected_names = {
            "DEEPSEEK_API_KEY",
            "DEEPSEEK_BASE_URL",
            "DEEPSEEK_MODEL_NAME",
            "QWEN_API_KEY",
            "QWEN_BASE_URL",
            "QWEN_MODEL_NAME",
            "EVAL_MAX_WORKERS",
        }
        values = {}
        for line in (ROOT / "env.example").read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                name, value = line.split("=", 1)
                values[name] = value
        self.assertEqual(set(values), expected_names)
        self.assertTrue(values["DEEPSEEK_API_KEY"].startswith("your-"))
        self.assertTrue(values["QWEN_API_KEY"].startswith("your-"))

    def test_source_contains_no_literal_api_keys(self):
        suspicious = re.compile(
            r"sk-[A-Za-z0-9_-]{12,}|"
            r"(?i:api_key\s*=\s*['\"][^'\"]{12,}['\"]|"
            r"api-key\s+[A-Za-z0-9_-]{12,})"
        )
        failures = []
        for path in (ROOT / "src").rglob("*.py"):
            if suspicious.search(path.read_text(encoding="utf-8")):
                failures.append(str(path.relative_to(ROOT)))
        self.assertEqual(failures, [])

    def test_gitignore_protects_local_artifacts(self):
        content = (ROOT / ".gitignore").read_text(encoding="utf-8")
        for pattern in (
            "__pycache__/",
            "*.py[cod]",
            ".env",
            "/data/",
            "*.xlsx",
            "evaluation_results_*.json",
            "generated_prompt.txt",
        ):
            self.assertIn(pattern, content)

    def test_legacy_qwen_scripts_use_documented_environment_variables(self):
        scripts = (
            "src/chongqing/legacy/evaluate.py",
            "src/chongqing/legacy/process_chongqing_data.py",
            "src/chongqing/legacy/process_data.py",
        )
        for relative_path in scripts:
            content = (ROOT / relative_path).read_text(encoding="utf-8")
            for variable in ("QWEN_API_KEY", "QWEN_BASE_URL", "QWEN_MODEL_NAME"):
                self.assertIn(variable, content, f"{relative_path}: {variable}")


if __name__ == "__main__":
    unittest.main()
