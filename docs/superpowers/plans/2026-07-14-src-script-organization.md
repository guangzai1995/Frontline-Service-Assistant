# `src` 脚本整理实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 在不改变分类算法的前提下，整理 `src` 脚本命名与入口，清除真实凭据，补齐仓库忽略规则，并让 README 与实际运行方式一致。

**架构：** 保持 `chongqing` 与 `guizhou_jiangxi` 两条业务链路独立，每个地区保留独立的数据处理和评估入口；历史实现移入 `legacy`。活动入口使用项目根目录派生默认路径、`argparse` 接收覆盖参数、环境变量提供模型配置；测试使用 Python 标准库 `unittest`，不调用外部模型。

**技术栈：** Python 3.10+、argparse、pathlib、python-dotenv、OpenAI 兼容 SDK、pandas、scikit-learn、tqdm、unittest、Git/GitHub CLI。

---

**Git 执行环境：** 工作区的 `.git` 是只读占位目录。每个包含 Git 命令的 shell 都先设置 `GIT_DIR=/tmp/frontline-service-assistant-codex.git` 和 `GIT_WORK_TREE=/work/development-code/Frontline-Service-Assistant`；下文的 `git ...` 均在这两个变量生效的同一 shell 中执行。

## 文件结构

**创建：**

- `.gitignore`：排除密钥、工单数据、生成结果、缓存和本地工具文件。
- `tests/test_repository_hygiene.py`：验证目录结构、示例配置、忽略规则和凭据清理。
- `tests/test_cli_entrypoints.py`：验证活动脚本的解析器与项目根目录默认值。
- `tests/test_documentation.py`：验证 README 覆盖全部活动入口与安全说明。
- `docs/superpowers/plans/2026-07-14-src-script-organization.md`：本实现计划。

**重命名：**

- `src/chongqing/analyze_eval_results.py` → `src/chongqing/analyze_results.py`
- `src/chongqing/apply_chongqin_augmentation.py` → `src/chongqing/augment_data.py`
- `src/chongqing/evalutation.py` → `src/chongqing/evaluate.py`
- `src/chongqing/process_chongqin_data.py` → `src/chongqing/process_data.py`
- `src/chongqing/bak/` → `src/chongqing/legacy/`
- `src/chongqing/legacy/process_chongqin_data.py` → `src/chongqing/legacy/process_chongqing_data.py`
- `src/guizhou_jiangxi/evalutation.py` → `src/guizhou_jiangxi/evaluate.py`

**修改：**

- `env.example`：用无效占位值替换真实凭据，仅保留项目实际使用的变量。
- `src/chongqing/process_data.py`：环境变量模型配置、惰性客户端、项目根路径和 CLI。
- `src/chongqing/evaluate.py`：环境变量模型配置、惰性客户端、项目根路径和 CLI。
- `src/chongqing/augment_data.py`：项目根路径和 CLI。
- `src/chongqing/analyze_results.py`：用 argparse 替换手工 `sys.argv` 解析。
- `src/chongqing/legacy/*.py`：移除硬编码凭据。
- `src/guizhou_jiangxi/process_data.py`：标准 `.env` 加载、相对默认路径和 CLI。
- `src/guizhou_jiangxi/evaluate.py`：惰性客户端、相对默认路径和 CLI。
- `README.md`：重写目录、安装、配置、运行和输出文档。

### 任务 1：建立仓库安全基线并整理文件名

**文件：**

- 创建：`.gitignore`
- 创建：`tests/test_repository_hygiene.py`
- 修改：`env.example`
- 重命名：上述全部脚本和 `bak/` 目录
- 修改：`src/chongqing/process_data.py:1-26`
- 修改：`src/chongqing/evaluate.py:1-25`
- 修改：`src/chongqing/legacy/evaluate.py:1-10`
- 修改：`src/chongqing/legacy/evaluate_hierarchical.py:1-22`
- 修改：`src/chongqing/legacy/process_chongqing_data.py:1-14`
- 修改：`src/chongqing/legacy/process_data.py:1-14`

- [ ] **步骤 1：编写失败的仓库卫生测试**

创建 `tests/test_repository_hygiene.py`：

```python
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


if __name__ == "__main__":
    unittest.main()
```

- [ ] **步骤 2：运行测试并确认失败原因**

运行：

```bash
python3 -m unittest discover -s tests -p 'test_repository_hygiene.py' -v
```

预期：FAIL；错误至少包含新文件名不存在、`.gitignore` 不存在、`env.example` 值不安全或源码命中凭据扫描。

- [ ] **步骤 3：创建忽略规则并清理示例配置**

创建 `.gitignore`：

```gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
.pytest_cache/
.mypy_cache/
.ruff_cache/
.coverage
htmlcov/

# Virtual environments and local configuration
.venv/
venv/
env/
.env
.env.*
**/.env
**/.env.*
!env.example

# IDE and operating-system files
.idea/
.vscode/
.DS_Store
Thumbs.db

# Private source data and generated datasets
/data/
*.xlsx
*.xls
*.csv
*.zip

# Generated prompts and local prompt backups
generated_prompt.txt
**/generated_prompt.txt
/prompt/bak/
/prompt/bak-*/
/prompt/工单列表*/

# Evaluation and runtime outputs
evaluation_results_*.json
*.log
```

将 `env.example` 完整替换为：

```dotenv
DEEPSEEK_API_KEY=your-deepseek-api-key
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_MODEL_NAME=deepseek-chat
QWEN_API_KEY=your-qwen-api-key
QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
QWEN_MODEL_NAME=qwen-plus
EVAL_MAX_WORKERS=32
```

- [ ] **步骤 4：执行文件重命名**

按以下顺序重命名，保留所有内容，不移动 `data/` 和 `prompt/`：

```bash
mv src/chongqing/bak src/chongqing/legacy
mv src/chongqing/analyze_eval_results.py src/chongqing/analyze_results.py
mv src/chongqing/apply_chongqin_augmentation.py src/chongqing/augment_data.py
mv src/chongqing/evalutation.py src/chongqing/evaluate.py
mv src/chongqing/process_chongqin_data.py src/chongqing/process_data.py
mv src/chongqing/legacy/process_chongqin_data.py src/chongqing/legacy/process_chongqing_data.py
mv src/guizhou_jiangxi/evalutation.py src/guizhou_jiangxi/evaluate.py
```

- [ ] **步骤 5：移除源码中的字面量凭据**

重庆活动脚本使用以下配置块替换顶部硬编码配置，客户端在首次模型调用时创建：

```python
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
MODEL_NAME = os.environ.get("DEEPSEEK_MODEL_NAME", "deepseek-chat")
_client: Optional[OpenAI] = None


def get_client() -> OpenAI:
    global _client
    if not API_KEY:
        raise RuntimeError("未设置 DEEPSEEK_API_KEY，请在根目录 .env 中配置。")
    if _client is None:
        _client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    return _client
```

把活动脚本中的 `client.chat.completions.create(...)` 改为 `get_client().chat.completions.create(...)`，模型参数改为 `MODEL_NAME`。历史脚本的字面量 key 改为 `os.environ.get("QWEN_API_KEY", "")` 或 `os.environ.get("DEEPSEEK_API_KEY", "")`；保留其模型与 URL，避免改变历史实现用途。

- [ ] **步骤 6：运行仓库卫生测试并确认通过**

运行：

```bash
python3 -m unittest discover -s tests -p 'test_repository_hygiene.py' -v
```

预期：4 个测试全部 PASS。

- [ ] **步骤 7：验证忽略结果并提交**

运行：

```bash
git check-ignore -v data/test.json src/guizhou_jiangxi/.env __pycache__/z3.cpython-310.pyc prompt/generated_prompt.txt
git diff --check
git status --short
```

预期：四个本地产物都显示匹配的 `.gitignore` 规则；状态列表不显示 `data/`、`.env`、缓存、Excel 或生成 prompt。

提交：

```bash
git add .gitignore env.example src prompt tests/test_repository_hygiene.py
git commit -m "chore: organize scripts and protect local data"
```

### 任务 2：规范重庆活动脚本入口

**文件：**

- 创建：`tests/test_cli_entrypoints.py`
- 修改：`src/chongqing/process_data.py:1-35,424-505`
- 修改：`src/chongqing/evaluate.py:1-27,195-285`
- 修改：`src/chongqing/augment_data.py:1-8,317-325`
- 修改：`src/chongqing/analyze_results.py:1-28,146-147`

- [ ] **步骤 1：编写失败的重庆 CLI 测试**

创建 `tests/test_cli_entrypoints.py`：

```python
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
        self.assertEqual(args.input, ROOT / "data/Chongqin-Work-Order/12667-热点问题打标.xlsx")
        self.assertEqual(args.output_dir, ROOT / "data/Chongqin-Work-Order")
        self.assertEqual(args.prompt_dir, ROOT / "prompt/Chongqin-Work-Order")

    def test_evaluate_defaults_are_project_relative(self):
        module = load_script("src/chongqing/evaluate.py")
        args = module.build_parser().parse_args([])
        self.assertEqual(args.test_file, ROOT / "data/Chongqin-Work-Order/test.json")
        self.assertEqual(args.prompt_dir, ROOT / "prompt/Chongqin-Work-Order")
        self.assertEqual(args.max_workers, int(os.environ.get("EVAL_MAX_WORKERS", "32")))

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


if __name__ == "__main__":
    unittest.main()
```

- [ ] **步骤 2：运行测试并确认缺少解析器**

运行：

```bash
python3 -m unittest discover -s tests -p 'test_cli_entrypoints.py' -v
```

预期：FAIL，失败原因为一个或多个模块没有 `build_parser`。

- [ ] **步骤 3：实现重庆数据处理 CLI**

在 `src/chongqing/process_data.py` 定义：

```python
DEFAULT_INPUT = PROJECT_ROOT / "data/Chongqin-Work-Order/12667-热点问题打标.xlsx"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/Chongqin-Work-Order"
DEFAULT_PROMPT_DIR = PROJECT_ROOT / "prompt/Chongqin-Work-Order"


def parse_levels(value: str) -> list[int]:
    levels = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not levels or any(level not in (1, 2, 3) for level in levels):
        raise argparse.ArgumentTypeError("层级必须是 1、2、3 的逗号分隔组合。")
    return levels


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="生成重庆工单分层提示词与训练/测试数据。")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prompt-dir", type=Path, default=DEFAULT_PROMPT_DIR)
    parser.add_argument("--force-regenerate", action="store_true")
    parser.add_argument("--prompt-levels", type=parse_levels, default=[1])
    parser.add_argument("--dataset-levels", type=parse_levels, default=[1])
    parser.add_argument("--merge-output", action="store_true")
    return parser
```

给 `process_data(...)` 增加末尾可选参数 `base_prompt_dir=DEFAULT_PROMPT_DIR`，删除函数内部固定字符串。新增 `main(argv=None)`，输入文件不存在时调用 `parser.error(f"输入文件不存在: {args.input}")`，否则把 `Path` 转成字符串并调用现有 `process_data`；`if __name__ == "__main__"` 只调用 `main()`。

- [ ] **步骤 4：实现重庆评估 CLI**

在 `src/chongqing/evaluate.py` 定义：

```python
DEFAULT_TEST_FILE = PROJECT_ROOT / "data/Chongqin-Work-Order/test.json"
DEFAULT_PROMPT_DIR = PROJECT_ROOT / "prompt/Chongqin-Work-Order"


def default_output_file() -> Path:
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return PROJECT_ROOT / f"evaluation_results_{timestamp}.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="评估重庆工单三级分类准确率。")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE)
    parser.add_argument("--prompt-dir", type=Path, default=DEFAULT_PROMPT_DIR)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max-workers", type=int, default=int(os.environ.get("EVAL_MAX_WORKERS", "32")))
    parser.add_argument("--samples", type=int, default=None)
    return parser
```

新增 `main(argv=None)`；测试文件或提示词目录不存在时调用 `parser.error` 并显示具体路径。通过校验后设置现有运行期配置 `MAX_WORKERS`、`SAMPLES_TO_EVALUATE` 和 `OUTPUT_JSON_FILE`，创建输出父目录，再调用 `evaluate_hierarchical`。保留评估算法和结果 JSON 结构。

- [ ] **步骤 5：实现增强与分析 CLI**

`src/chongqing/augment_data.py` 增加 `PROJECT_ROOT` 和：

```python
def build_parser() -> argparse.ArgumentParser:
    default_output_dir = PROJECT_ROOT / "data/Chongqin-Work-Order"
    parser = argparse.ArgumentParser(description="将增强 Excel 应用到重庆分层训练集。")
    parser.add_argument(
        "--excel",
        type=Path,
        default=default_output_dir / "【数据增强】数据增强原型开发与AB验证排期.xlsx",
    )
    parser.add_argument("--output-dir", type=Path, default=default_output_dir)
    parser.add_argument("--sheet-name", default="增强后训练数据")
    return parser
```

`src/chongqing/analyze_results.py` 增加：

```python
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="汇总重庆评估结果中的准确率与混淆项。")
    parser.add_argument("result_file", type=Path)
    return parser
```

两个脚本的 `main(argv=None)` 均只做参数解析、路径校验和调用原有业务函数；路径不存在时调用 `parser.error` 显示具体路径，删除手工 `sys.argv` 处理。

- [ ] **步骤 6：运行重庆 CLI 与仓库卫生测试**

运行：

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 src/chongqing/process_data.py --help
python3 src/chongqing/evaluate.py --help
python3 src/chongqing/augment_data.py --help
python3 src/chongqing/analyze_results.py --help
```

预期：测试全部 PASS；四个帮助命令退出状态为 0，且不读取工单数据、不调用模型。

- [ ] **步骤 7：提交重庆入口改动**

```bash
git add src/chongqing tests/test_cli_entrypoints.py
git commit -m "refactor: standardize chongqing script entrypoints"
```

### 任务 3：规范贵州/江西活动脚本入口

**文件：**

- 修改：`tests/test_cli_entrypoints.py`
- 修改：`src/guizhou_jiangxi/process_data.py:1-14,474-525`
- 修改：`src/guizhou_jiangxi/evaluate.py:1-25,286-345,453-456`

- [ ] **步骤 1：添加失败的贵州/江西 CLI 测试**

在 `tests/test_cli_entrypoints.py` 增加：

```python
class GuizhouJiangxiCliTests(unittest.TestCase):
    def test_process_data_defaults_are_project_relative(self):
        module = load_script("src/guizhou_jiangxi/process_data.py")
        args = module.build_parser().parse_args([])
        self.assertEqual(
            args.input,
            ROOT / "data/jiangxi_guizhou/地市_处理/工单列表@贵州@202509（1110已检查）_六盘水分公司_质量校验.xlsx",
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
        self.assertEqual(args.max_workers, int(os.environ.get("EVAL_MAX_WORKERS", "32")))
```

- [ ] **步骤 2：运行测试并确认缺少解析器或仍使用绝对路径**

运行：

```bash
python3 -m unittest discover -s tests -p 'test_cli_entrypoints.py' -v
```

预期：新增的两个测试 FAIL；重庆测试继续 PASS。

- [ ] **步骤 3：实现贵州/江西数据处理 CLI**

在 `src/guizhou_jiangxi/process_data.py` 顶部定义项目根目录并按顺序加载根目录配置和兼容配置：

```python
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

DEFAULT_INPUT = PROJECT_ROOT / "data/jiangxi_guizhou/地市_处理/工单列表@贵州@202509（1110已检查）_六盘水分公司_质量校验.xlsx"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/jiangxi_guizhou/results/guizhou_processed_data"
DEFAULT_PROMPT_DIR = PROJECT_ROOT / "prompt/jiangxi_guizhou"
```

给 `process_data(...)` 增加末尾参数 `prompt_dir=DEFAULT_PROMPT_DIR`，以该参数构造 `PromptConfig`。新增以下解析器：

```python
def parse_levels(value: str) -> list[int]:
    levels = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not levels or any(level not in (1, 2, 3) for level in levels):
        raise argparse.ArgumentTypeError("层级必须是 1、2、3 的逗号分隔组合。")
    return levels


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="生成贵州/江西工单分层提示词与训练/测试数据。")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prompt-dir", type=Path, default=DEFAULT_PROMPT_DIR)
    parser.add_argument("--force-regenerate", action="store_true")
    parser.add_argument("--prompt-levels", type=parse_levels, default=[1, 2, 3])
    parser.add_argument("--dataset-levels", type=parse_levels, default=[1, 2, 3])
    parser.add_argument("--merge-output", action="store_true")
    parser.add_argument("--merge-eval", action="store_true")
    parser.add_argument("--drop-incomplete", action="store_true")
    return parser
```

新增 `main(argv=None)`：输入文件不存在时使用 `parser.error` 返回非零状态并显示路径，否则将全部解析结果传给 `process_data(...)`。

- [ ] **步骤 4：实现贵州/江西评估 CLI 和惰性客户端**

删除模块导入时创建 `OpenAI` 客户端的代码，加入以下惰性客户端和默认路径：

```python
API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
MODEL_NAME = os.environ.get("DEEPSEEK_MODEL_NAME", "deepseek-chat")
_client: Optional[OpenAI] = None


def get_client() -> OpenAI:
    global _client
    if not API_KEY:
        raise RuntimeError("未设置 DEEPSEEK_API_KEY，请在根目录 .env 中配置。")
    if _client is None:
        _client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    return _client


DEFAULT_TEST_FILE = PROJECT_ROOT / "data/jiangxi_guizhou/results/guizhou_processed_data/merged_eval.json"
DEFAULT_PROMPT_DIR = PROJECT_ROOT / "prompt/jiangxi_guizhou"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="评估贵州/江西工单分层分类准确率。")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE)
    parser.add_argument("--prompt-dir", type=Path, default=DEFAULT_PROMPT_DIR)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max-workers", type=int, default=int(os.environ.get("EVAL_MAX_WORKERS", "32")))
    parser.add_argument("--samples", type=int, default=1000)
    return parser
```

新增 `main(argv=None)`；先验证测试文件和提示词目录，失败时使用 `parser.error`，成功后设置现有运行期配置并调用 `evaluate_hierarchical`。`evaluate_input_output_dataset` 和分层评估流程继续使用同一配置，输出 JSON 字段保持不变。

- [ ] **步骤 5：运行全部入口测试和帮助命令**

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 src/guizhou_jiangxi/process_data.py --help
python3 src/guizhou_jiangxi/evaluate.py --help
```

预期：测试全部 PASS；两个帮助命令退出状态为 0，不创建输出文件、不调用模型。

- [ ] **步骤 6：提交贵州/江西入口改动**

```bash
git add src/guizhou_jiangxi tests/test_cli_entrypoints.py
git commit -m "refactor: standardize guizhou jiangxi entrypoints"
```

### 任务 4：重写 README 并验证文档覆盖

**文件：**

- 创建：`tests/test_documentation.py`
- 修改：`README.md`

- [ ] **步骤 1：编写失败的 README 覆盖测试**

创建 `tests/test_documentation.py`：

```python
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
```

- [ ] **步骤 2：运行 README 测试并确认失败**

```bash
python3 -m unittest discover -s tests -p 'test_documentation.py' -v
```

预期：FAIL，旧 README 缺少实际地区入口，并仍引用不存在的 `src/evaluate.py`。

- [ ] **步骤 3：按真实项目重写 README**

将 `README.md` 完整替换为以下内容；所有路径必须与 CLI 默认值一致：

````markdown
# Frontline Service Assistant

面向一线工单场景的分层分类数据处理与大模型评估脚本集合。项目目前包含重庆、贵州/江西两条独立流程，支持提示词生成、训练/测试集构建、分层评估、数据增强和评估结果分析。

## 目录结构

```text
.
├── src/
│   ├── chongqing/              # 重庆工单处理、评估和辅助脚本
│   │   └── legacy/             # 保留的历史实现，不作为推荐入口
│   └── guizhou_jiangxi/        # 贵州/江西工单处理与评估脚本
├── prompt/                     # 可版本化的提示词模板
├── data/                       # 本地原始数据与生成结果，不提交 Git
├── env.example                 # 环境变量示例
└── README.md
```

活动入口：

| 脚本 | 用途 |
|---|---|
| `src/chongqing/process_data.py` | 生成重庆分层提示词并构建训练/测试集 |
| `src/chongqing/evaluate.py` | 评估重庆三级分类效果 |
| `src/chongqing/augment_data.py` | 将增强 Excel 应用到重庆训练集 |
| `src/chongqing/analyze_results.py` | 汇总评估准确率和主要混淆项 |
| `src/guizhou_jiangxi/process_data.py` | 构建贵州/江西分层数据集 |
| `src/guizhou_jiangxi/evaluate.py` | 评估贵州/江西分层分类效果 |

## 环境要求

- Python 3.10+
- pandas、scikit-learn、openai、tqdm、openpyxl、python-dotenv

安装依赖：

```bash
python3 -m pip install pandas scikit-learn openai tqdm openpyxl python-dotenv
```

## 模型配置

复制示例配置并填写实际值：

```bash
cp env.example .env
```

| 变量 | 用途 |
|---|---|
| `DEEPSEEK_API_KEY` | DeepSeek 或兼容服务的访问密钥 |
| `DEEPSEEK_BASE_URL` | DeepSeek 兼容接口地址 |
| `DEEPSEEK_MODEL_NAME` | 数据处理与评估使用的模型名 |
| `QWEN_API_KEY` | 通义千问兼容服务的访问密钥，供历史流程使用 |
| `QWEN_BASE_URL` | 通义千问兼容接口地址 |
| `QWEN_MODEL_NAME` | 通义千问模型名 |
| `EVAL_MAX_WORKERS` | 评估并发数，默认 `32` |

不要提交 `.env`。如果某个 API Key 曾写入脚本、文档或 Git 历史，请立即在服务端轮换。

## 数据准备

`data/` 仅用于本地原始工单和生成结果，已被 `.gitignore` 排除。不要将真实工单或包含客户信息的数据上传到 Git。

- 重庆默认输入：`data/Chongqin-Work-Order/12667-热点问题打标.xlsx`
- 贵州/江西默认输入：`data/jiangxi_guizhou/地市_处理/工单列表@贵州@202509（1110已检查）_六盘水分公司_质量校验.xlsx`

可通过各脚本的命令行参数覆盖默认路径。

## 重庆流程

查看参数：

```bash
python3 src/chongqing/process_data.py --help
python3 src/chongqing/evaluate.py --help
python3 src/chongqing/augment_data.py --help
python3 src/chongqing/analyze_results.py --help
```

使用默认路径生成一级提示词和数据集：

```bash
python3 src/chongqing/process_data.py
```

生成全部层级并合并训练集：

```bash
python3 src/chongqing/process_data.py \
  --prompt-levels 1,2,3 \
  --dataset-levels 1,2,3 \
  --merge-output
```

运行评估并指定输出文件：

```bash
python3 src/chongqing/evaluate.py \
  --output evaluation_results_chongqing.json \
  --max-workers 8
```

应用数据增强并分析评估结果：

```bash
python3 src/chongqing/augment_data.py
python3 src/chongqing/analyze_results.py evaluation_results_chongqing.json
```

## 贵州/江西流程

查看参数：

```bash
python3 src/guizhou_jiangxi/process_data.py --help
python3 src/guizhou_jiangxi/evaluate.py --help
```

生成三层数据集和合并评估集：

```bash
python3 src/guizhou_jiangxi/process_data.py \
  --prompt-levels 1,2,3 \
  --dataset-levels 1,2,3 \
  --merge-output \
  --merge-eval \
  --drop-incomplete
```

运行合并评估：

```bash
python3 src/guizhou_jiangxi/evaluate.py \
  --output evaluation_results_guizhou_jiangxi.json
```

## 辅助脚本

重庆目录还包含两个独立工具：

```bash
python3 src/chongqing/convert_xlsx_to_json.py --help
python3 src/chongqing/sample_json.py --help
```

前者将 Excel 转为 JSON，后者从 JSON 数组或 JSONL 中可复现地抽样。

## 输出与版本控制

数据处理脚本按层级生成 `train/`、`test/` 下的 JSON/XLSX，可选生成 `merged_train.json` 和 `merged_eval.json`。评估脚本生成 `evaluation_results_*.json`。

以下内容不会进入 Git：

- `data/` 中的原始工单和生成数据；
- `.env` 与其他本地环境配置；
- `generated_prompt.txt`、评估结果和日志；
- Excel、压缩包、Python 缓存和虚拟环境。

源码、README、`env.example` 和可复用的 prompt 模板会纳入版本控制。
````

- [ ] **步骤 4：运行文档与全部测试**

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

预期：全部测试 PASS。

- [ ] **步骤 5：提交 README**

```bash
git add README.md tests/test_documentation.py
git commit -m "docs: update script usage guide"
```

### 任务 5：完整验证、检查提交边界并首次推送

**文件：**

- 验证：全部 Python、文档、ignore 和 Git 提交清单
- 推送：`main` → `origin/main`

- [ ] **步骤 1：运行完整测试与语法检查**

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 -m compileall -q src tests
```

预期：测试全部 PASS；`compileall` 退出状态为 0。

- [ ] **步骤 2：运行全部活动入口帮助检查**

```bash
python3 src/chongqing/process_data.py --help
python3 src/chongqing/evaluate.py --help
python3 src/chongqing/augment_data.py --help
python3 src/chongqing/analyze_results.py --help
python3 src/chongqing/convert_xlsx_to_json.py --help
python3 src/chongqing/sample_json.py --help
python3 src/guizhou_jiangxi/process_data.py --help
python3 src/guizhou_jiangxi/evaluate.py --help
```

预期：八个命令退出状态均为 0，且没有数据写入或模型调用。

- [ ] **步骤 3：执行敏感信息与绝对路径扫描**

```bash
rg -n 'sk-[A-Za-z0-9_-]{12,}|/work/project/Frontline-Service-Assistant|evalutation|process_chongqin' src README.md env.example
```

预期：无输出。再运行仓库卫生测试，确认环境变量形式不会被误判。

- [ ] **步骤 4：检查 Git 提交清单和体积**

```bash
git diff --check
git status --short
git ls-files
git count-objects -vH
```

预期：工作树无未提交的实现文件；已跟踪列表不包含 `data/`、`.env`、`*.xlsx`、生成 prompt、缓存或评估结果；仓库体积远小于本地 4.6 GB 数据目录。

- [ ] **步骤 5：确认提交历史并推送**

```bash
git log --oneline --decorate -6
git push -u origin main
gh repo view guangzai1995/Frontline-Service-Assistant --json defaultBranchRef,url
```

预期：推送成功，远端默认分支为 `main`，仓库 URL 为 `https://github.com/guangzai1995/Frontline-Service-Assistant`。
