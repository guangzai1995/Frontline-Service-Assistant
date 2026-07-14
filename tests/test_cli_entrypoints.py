import importlib.util
import os
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_script(relative_path: str):
    path = ROOT / relative_path
    module_name = "test_" + "_".join(path.with_suffix("").parts[-3:])
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(module_name, None)
    return module


class ChongqingCliTests(unittest.TestCase):
    def test_process_data_defaults_are_project_relative(self):
        module = load_script("src/chongqing/process_data.py")
        args = module.build_parser().parse_args([])
        self.assertEqual(
            args.input,
            ROOT / "data/Chongqin-Work-Order/12667-热点问题打标.xlsx",
        )
        self.assertEqual(args.output_dir, ROOT / "data/Chongqin-Work-Order")
        self.assertEqual(args.prompt_dir, ROOT / "prompt/Chongqin-Work-Order")

    def test_evaluate_defaults_are_project_relative(self):
        module = load_script("src/chongqing/evaluate.py")
        args = module.build_parser().parse_args([])
        self.assertEqual(args.test_file, ROOT / "data/Chongqin-Work-Order/test.json")
        self.assertEqual(args.prompt_dir, ROOT / "prompt/Chongqin-Work-Order")
        self.assertEqual(
            args.max_workers,
            int(os.environ.get("EVAL_MAX_WORKERS", "32")),
        )

    def test_augment_defaults_are_project_relative(self):
        module = load_script("src/chongqing/augment_data.py")
        args = module.build_parser().parse_args([])
        self.assertEqual(args.output_dir, ROOT / "data/Chongqin-Work-Order")
        self.assertEqual(args.sheet_name, "增强后训练数据")

    def test_analyze_accepts_result_path(self):
        module = load_script("src/chongqing/analyze_results.py")
        result_path = ROOT / "evaluation_results_example.json"
        args = module.build_parser().parse_args([str(result_path)])
        self.assertEqual(args.result_file, result_path)


class GuizhouJiangxiCliTests(unittest.TestCase):
    def test_process_data_defaults_are_project_relative(self):
        module = load_script("src/guizhou_jiangxi/process_data.py")
        args = module.build_parser().parse_args([])
        self.assertEqual(
            args.input,
            ROOT
            / "data/jiangxi_guizhou/地市_处理/工单列表@贵州@202509（1110已检查）_六盘水分公司_质量校验.xlsx",
        )
        self.assertEqual(
            args.output_dir,
            ROOT / "data/jiangxi_guizhou/results/guizhou_processed_data",
        )
        self.assertEqual(args.prompt_dir, ROOT / "prompt/jiangxi_guizhou")

    def test_evaluate_defaults_are_project_relative(self):
        module = load_script("src/guizhou_jiangxi/evaluate.py")
        args = module.build_parser().parse_args([])
        self.assertEqual(
            args.test_file,
            ROOT / "data/jiangxi_guizhou/results/guizhou_processed_data/merged_eval.json",
        )
        self.assertEqual(args.prompt_dir, ROOT / "prompt/jiangxi_guizhou")
        self.assertEqual(
            args.max_workers,
            int(os.environ.get("EVAL_MAX_WORKERS", "32")),
        )


if __name__ == "__main__":
    unittest.main()
