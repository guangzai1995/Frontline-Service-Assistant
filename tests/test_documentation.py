import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class DocumentationTests(unittest.TestCase):
    def test_readme_documents_active_entrypoints_and_security(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for text in (
            "src/chongqing/process_data.py",
            "src/chongqing/evaluate.py",
            "src/chongqing/augment_data.py",
            "src/chongqing/analyze_results.py",
            "src/guizhou_jiangxi/process_data.py",
            "src/guizhou_jiangxi/evaluate.py",
            "DEEPSEEK_API_KEY",
            "不要提交 `.env`",
            "data/",
        ):
            self.assertIn(text, readme)

    def test_readme_has_no_obsolete_entrypoints(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for text in ("evalutation.py", "process_chongqin_data.py", "src/evaluate.py"):
            self.assertNotIn(text, readme)


if __name__ == "__main__":
    unittest.main()
