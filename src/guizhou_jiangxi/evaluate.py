import argparse
import concurrent.futures
import datetime
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

DEFAULT_TEST_FILE = PROJECT_ROOT / "data/jiangxi_guizhou/results/guizhou_processed_data/merged_eval.json"
DEFAULT_PROMPT_DIR = PROJECT_ROOT / "prompt/jiangxi_guizhou"

# --- 配置（使用环境变量，避免硬编码）---
API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
MODEL_NAME = os.environ.get("DEEPSEEK_MODEL_NAME", "deepseek-chat")
MAX_WORKERS = int(os.environ.get("EVAL_MAX_WORKERS", "32"))
SAMPLES_TO_EVALUATE = 1000  # None 表示评估全部样本
OUTPUT_JSON_FILE = f"evaluation_results_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
_client: Optional[OpenAI] = None


def get_client() -> OpenAI:
    global _client
    if not API_KEY:
        raise RuntimeError("未设置 DEEPSEEK_API_KEY，请在根目录 .env 中配置。")
    if _client is None:
        _client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    return _client

def sanitize_for_filename(text: str) -> str:
    return re.sub(r'[\\/*?:"<>|]', "", text)

def parse_allowed_categories_from_prompt(prompt_text: str) -> List[str]:
    """从提示词模板中提取候选类别名（以 '## ' 开头的标题）。
    兼容行尾有中英文冒号的情况。"""
    cats: List[str] = []
    for line in (prompt_text or '').splitlines():
        s = line.strip()
        if s.startswith('## '):
            title = s[3:].strip()
            if title.endswith('：') or title.endswith(':'):
                title = title[:-1].strip()
            # 去除可能的说明括号等（保留原文更安全；此处仅裁剪两端空白）
            if title:
                cats.append(title)
    # 去重但保持顺序
    seen = set()
    result = []
    for c in cats:
        if c not in seen:
            result.append(c)
            seen.add(c)
    return result

def extract_label_from_response(resp_text: str, allowed: List[str]) -> str:
    """从模型回复中抽取类别名。
    逻辑：优先直接比对候选集合；否则在文本行中匹配候选（最长优先）；最后回退原文。"""
    text = (resp_text or '').strip()
    if not text:
        return ''

    # 统一冒号
    def norm(s: str) -> str:
        return s.replace('\uFF1A', '：').strip()

    text_n = norm(text)
    allowed_set: Set[str] = set(a.strip() for a in allowed if a.strip())

    # 非思考模式或回退：
    # 1) 全文即为类别
    if text_n in allowed_set:
        return text_n
    # 2) 按行扫描匹配候选类别
    lines = [norm(l) for l in text.splitlines() if l.strip()]
    for line in reversed(lines):
        if line in allowed_set:
            return line
        for c in sorted(allowed, key=len, reverse=True):
            if c and c in line:
                return c
    # 3) 最终回退为原文（可能不在候选集合中）
    return text_n

def detect_level_from_prompt(prompt_text: str) -> Optional[int]:
    """从完整提示文本中推断层级：1/2/3。
    依据数据处理脚本生成的提示词固定文本片段判断。"""
    text = (prompt_text or "").strip()
    # 优先匹配明确标识
    if "【一级分类】" in text or "一级分类提示词" in text:
        return 1
    if "【二级分类】" in text or "二级分类提示词" in text:
        return 2
    if "【三级分类】" in text or "三级分类提示词" in text:
        return 3
    # 兜底：根据候选标题数量做简单启发（不可靠，仅在缺失标识时作为参考）
    cats = parse_allowed_categories_from_prompt(text)
    if cats:
        # 无法精确区分，返回 None 表示未知层级
        return None
    return None

def get_allowed_from_full_input(full_input: str) -> List[str]:
    """从合并的完整输入 prompt 中提取候选类别。"""
    return parse_allowed_categories_from_prompt(full_input)

def load_prompts(prompt_dir: str) -> Dict[str, str]:
    prompts_cache = {}
    print(f"--- 正在从 {prompt_dir} 加载提示词模板 ---")
    if not os.path.exists(prompt_dir):
        raise FileNotFoundError(f"提示词目录不存在: {prompt_dir}")
    for filename in os.listdir(prompt_dir):
        if filename.endswith('.txt'):
            with open(os.path.join(prompt_dir, filename), 'r', encoding='utf-8') as f:
                prompts_cache[filename] = f.read()
    print(f"已加载 {len(prompts_cache)} 个提示词模板。")
    return prompts_cache

def get_prediction(prompt: str) -> str:
    try:
        response = get_client().chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"调用模型API时出错: {e}")
        return ""

def evaluate_input_output_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """评估一条包含完整 prompt 的样本，字段：input（完整提示+描述）、output（期望标签）。"""
    full_input = item.get('input', '')
    expected = (item.get('output') or '').strip()
    level = detect_level_from_prompt(full_input)
    allowed = get_allowed_from_full_input(full_input)
    pred_raw = get_prediction(full_input)
    pred = extract_label_from_response(pred_raw, allowed)
    return {
        'input': full_input,
        'expected_output': expected,
        'predicted_output': pred,
        'level': level,
        'allowed_candidates_count': len(allowed),
        'correct': (pred == expected)
    }

def evaluate_input_output_dataset(items: List[Dict[str, Any]]):
    total = len(items)
    print(f"\n--- 开始对 {total} 条 input/output 样本进行评估（并发数: {MAX_WORKERS}）---")

    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(evaluate_input_output_item, it) for it in items]
        for future in tqdm(concurrent.futures.as_completed(futures), total=total, desc="评估进度"):
            results.append(future.result())

    # 保存明细
    with open(OUTPUT_JSON_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    print(f"\n详细评估结果已保存到: {OUTPUT_JSON_FILE}")

    # 统计
    overall_correct = sum(1 for r in results if r['correct'])
    overall_acc = (overall_correct / total * 100) if total > 0 else 0.0

    # 按层级统计
    per_level: Dict[str, Tuple[int, int]] = { '1': [0,0], '2': [0,0], '3': [0,0], 'unknown': [0,0] }
    for r in results:
        key = str(r['level']) if r['level'] in (1,2,3) else 'unknown'
        per_level[key][0] += 1
        if r['correct']:
            per_level[key][1] += 1

    print("\n--- 评估报告（input/output）---")
    print(f"总评估样本数: {total}")
    print(f"总体准确率: {overall_acc:.2f}% ({overall_correct}/{total})\n")
    # 分层总体
    for k in ['1','2','3','unknown']:
        n, c = per_level[k]
        if n > 0:
            acc = c / n * 100
            name = { '1': '一级', '2': '二级', '3': '三级', 'unknown': '未知' }[k]
            print(f"- {name}样本: {acc:.2f}% ({c}/{n})")

    # 各层级的子类（按期望标签）准确率明细
    by_level_label: Dict[str, Dict[str, List[int]]] = {'1': {}, '2': {}, '3': {}}
    for r in results:
        lvl = r['level']
        if lvl not in (1, 2, 3):
            continue
        lvl_key = str(lvl)
        label = (r.get('expected_output') or '').strip()
        if not label:
            continue
        stats = by_level_label[lvl_key].setdefault(label, [0, 0])  # [total, correct]
        stats[0] += 1
        if r['correct']:
            stats[1] += 1

    def _print_label_breakdown(level_key: str, title: str):
        label_stats = by_level_label[level_key]
        if not label_stats:
            return
        print(f"\n--- {title}子类准确率 ---")
        # 按样本数降序打印，便于关注主流类别
        for label, (tt, cc) in sorted(label_stats.items(), key=lambda x: (-x[1][0], x[0])):
            acc = (cc / tt * 100) if tt > 0 else 0.0
            print(f"  - {label}: {acc:.2f}% ({cc}/{tt})")

    _print_label_breakdown('1', '一级')
    _print_label_breakdown('2', '二级')
    _print_label_breakdown('3', '三级')
    print("\n--- 评估完成 ---")
    return results

def evaluate_single_item(item: pd.Series, prompts: Dict[str, str]) -> Dict[str, Any]:
    description = item['description']
    true_l1, true_l2, true_l3 = item['level1'], item['level2'], item['level3']

    log_entry = {
        'description': description,
        'true_labels': {'level1': true_l1, 'level2': true_l2, 'level3': true_l3},
        'predictions': {'level1': None, 'level2': None, 'level3': None},
        'prompts': {'level1': None, 'level2': None, 'level3': None},
        'correctness': {'l1_correct': False, 'l2_correct': None, 'l3_correct': None, 'end_to_end_correct': False}
    }

    # --- Level 1 ---
    l1_prompt_template = prompts.get('prompt_template_level1.txt')
    if not l1_prompt_template: return log_entry

    allowed_l1 = parse_allowed_categories_from_prompt(l1_prompt_template)
    l1_full_prompt = f"{l1_prompt_template}\n\n现在，请对以下工单进行分类：\n{description}"
    log_entry['prompts']['level1'] = l1_full_prompt

    pred_l1_raw = get_prediction(l1_full_prompt)
    pred_l1 = extract_label_from_response(pred_l1_raw, allowed_l1)
    log_entry['predictions']['level1'] = pred_l1

    if pred_l1 == true_l1:
        log_entry['correctness']['l1_correct'] = True
    else:
        return log_entry

    # --- Level 2 ---
    l2_prompt_filename = f'prompt_template_level2_{sanitize_for_filename(true_l1)}.txt'
    l2_prompt_template = prompts.get(l2_prompt_filename)
    if not l2_prompt_template:
        return log_entry

    allowed_l2 = parse_allowed_categories_from_prompt(l2_prompt_template)
    l2_full_prompt = f"{l2_prompt_template}\n\n现在，请对以下工单进行分类：\n{description}"
    log_entry['prompts']['level2'] = l2_full_prompt

    pred_l2_raw = get_prediction(l2_full_prompt)
    # 二级分类固定按非思考模式解析
    pred_l2 = extract_label_from_response(pred_l2_raw, allowed_l2)
    log_entry['predictions']['level2'] = pred_l2

    if pred_l2 == true_l2:
        log_entry['correctness']['l2_correct'] = True
    else:
        log_entry['correctness']['l2_correct'] = False
        return log_entry

    # --- Level 3 ---
    l3_prompt_filename = f'prompt_template_level3_{sanitize_for_filename(true_l2)}.txt'
    l3_prompt_template = prompts.get(l3_prompt_filename)
    if not l3_prompt_template:
        return log_entry

    allowed_l3 = parse_allowed_categories_from_prompt(l3_prompt_template)
    l3_full_prompt = f"{l3_prompt_template}\n\n现在，请对以下工单进行分类：\n{description}"
    log_entry['prompts']['level3'] = l3_full_prompt

    pred_l3_raw = get_prediction(l3_full_prompt)
    # 三级分类固定按非思考模式解析
    pred_l3 = extract_label_from_response(pred_l3_raw, allowed_l3)
    log_entry['predictions']['level3'] = pred_l3

    if pred_l3 == true_l3:
        log_entry['correctness']['l3_correct'] = True
        log_entry['correctness']['end_to_end_correct'] = True
    else:
        log_entry['correctness']['l3_correct'] = False

    return log_entry

def evaluate_hierarchical(test_file_path: str, prompt_dir: str):
    try:
        # 如果传入的是合并评估集（input/output），走新评估流程
        if test_file_path.endswith('.json'):
            with open(test_file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, list) and data and isinstance(data[0], dict) and set(['input','output']).issubset(data[0].keys()):
                evaluate_input_output_dataset(data if SAMPLES_TO_EVALUATE is None else data[:SAMPLES_TO_EVALUATE])
                return

        # 否则按旧的逐级真值格式继续
        prompts = load_prompts(prompt_dir)
        if test_file_path.endswith('.xlsx'):
            df = pd.read_excel(test_file_path)
        elif test_file_path.endswith('.json'):
            with open(test_file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            df = pd.DataFrame(data)
        else:
            raise ValueError("Unsupported file format. Please use .xlsx or .json")

        # 确保列名正确
        if '工单描述' in df.columns and '一级分类' in df.columns:
            df = df.rename(columns={'工单描述': 'description', '一级分类': 'level1', '二级分类': 'level2', '三级分类': 'level3'})
        elif set(['description','level1','level2','level3']).issubset(df.columns):
            df = df[['description','level1','level2','level3']].copy()
        elif set(['input','output']).issubset(df.columns):
            # 已在上方处理，这里只是兜底
            evaluate_input_output_dataset(df.to_dict(orient='records'))
            return
        else:
            # 尝试按列位置进行映射
            df = df.iloc[:, :4].copy()
            df.columns = ['description','level1','level2','level3']

        df.dropna(inplace=True)
        df = df.astype(str)
    except FileNotFoundError as e:
        print(f"错误: 文件未找到 - {e}")
        return
    except Exception as e:
        print(f"加载数据或提示时出错: {e}")
        return

    if SAMPLES_TO_EVALUATE is not None and len(df) > SAMPLES_TO_EVALUATE:
        df = df.sample(n=SAMPLES_TO_EVALUATE, random_state=42)

    total_samples = len(df)
    print(f"\n--- 开始对 {total_samples} 条数据进行分层评估（并发数: {MAX_WORKERS}）---")

    all_results_logs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(evaluate_single_item, row, prompts) for _, row in df.iterrows()]
        for future in tqdm(concurrent.futures.as_completed(futures), total=total_samples, desc="评估进度"):
            all_results_logs.append(future.result())

    # --- 保存详细结果到 JSON ---
    with open(OUTPUT_JSON_FILE, 'w', encoding='utf-8') as f:
        json.dump(all_results_logs, f, ensure_ascii=False, indent=4)
    print(f"\n详细评估结果已保存到: {OUTPUT_JSON_FILE}")

    # --- 统计结果 ---
    l1_category_stats = {}
    for r in all_results_logs:
        true_l1 = r['true_labels']['level1']
        if true_l1 not in l1_category_stats:
            l1_category_stats[true_l1] = {'total': 0, 'correct': 0}
        l1_category_stats[true_l1]['total'] += 1
        if r['correctness']['l1_correct']:
            l1_category_stats[true_l1]['correct'] += 1

    l1_correct_count = sum(r['correctness']['l1_correct'] for r in all_results_logs)
    l2_eligible_count = l1_correct_count
    l2_correct_count = sum(r['correctness']['l2_correct'] for r in all_results_logs if r['correctness']['l2_correct'] is not None)
    l3_eligible_count = l2_correct_count
    l3_correct_count = sum(r['correctness']['l3_correct'] for r in all_results_logs if r['correctness']['l3_correct'] is not None)
    end_to_end_correct_count = sum(r['correctness']['end_to_end_correct'] for r in all_results_logs)

    # --- 计算准确率 ---
    l1_accuracy = (l1_correct_count / total_samples) * 100 if total_samples > 0 else 0
    l2_accuracy = (l2_correct_count / l2_eligible_count) * 100 if l2_eligible_count > 0 else 0
    l3_accuracy = (l3_correct_count / l3_eligible_count) * 100 if l3_eligible_count > 0 else 0
    end_to_end_accuracy = (end_to_end_correct_count / total_samples) * 100 if total_samples > 0 else 0

    # --- 打印报告 ---
    print("\n--- 评估报告 ---")
    print(f"总评估样本数: {total_samples}\n")
    print("--- 一级分类 ---")
    print(f"  - 总体准确率: {l1_accuracy:.2f}% ({l1_correct_count}/{total_samples})")
    print("  - 各类别准确率:")
    for category, stats in sorted(l1_category_stats.items()):
        cat_accuracy = (stats['correct'] / stats['total']) * 100 if stats['total'] > 0 else 0
        print(f"    - {category}: {cat_accuracy:.2f}% ({stats['correct']}/{stats['total']})")
    print("") # 添加一个空行以提高可读性

    # --- 二级子级准确率：按一级父类分组 ---
    l2_stats_by_l1: Dict[str, Dict[str, Any]] = {}
    for r in all_results_logs:
        parent_l1 = r['true_labels']['level1']
        child_l2 = r['true_labels']['level2']
        l2c = r['correctness']['l2_correct']
        if l2c is None:
            continue  # 仅统计在一级正确后进行的二级判断
        grp = l2_stats_by_l1.setdefault(parent_l1, {'total': 0, 'correct': 0, 'children': {}})
        grp['total'] += 1
        if l2c:
            grp['correct'] += 1
        ch = grp['children'].setdefault(child_l2, {'total': 0, 'correct': 0})
        ch['total'] += 1
        if l2c:
            ch['correct'] += 1

    if l2_stats_by_l1:
        print("--- 二级分类子级准确率（按一级父类） ---")
        print("  - 前提: 一级分类正确")
        for parent, stats in sorted(l2_stats_by_l1.items()):
            total = stats['total']
            correct = stats['correct']
            acc = (correct / total * 100) if total > 0 else 0
            print(f"  ▶ 一级={parent}: {acc:.2f}% ({correct}/{total})")
            for child, st in sorted(stats['children'].items()):
                ct, cc = st['total'], st['correct']
                a = (cc / ct * 100) if ct > 0 else 0
                print(f"      - 二级={child}: {a:.2f}% ({cc}/{ct})")
        print("")

    print("--- 二级分类 (条件) ---")
    print(f"  - 前提: 一级分类正确")
    print(f"  - 准确率: {l2_accuracy:.2f}% ({l2_correct_count}/{l2_eligible_count})\n")
    # --- 三级子级准确率：按二级父类分组 ---
    l3_stats_by_l2: Dict[str, Dict[str, Any]] = {}
    for r in all_results_logs:
        parent_l2 = r['true_labels']['level2']
        child_l3 = r['true_labels']['level3']
        l3c = r['correctness']['l3_correct']
        if l3c is None:
            continue  # 仅统计在一、二级正确后进行的三级判断
        grp = l3_stats_by_l2.setdefault(parent_l2, {'total': 0, 'correct': 0, 'children': {}})
        grp['total'] += 1
        if l3c:
            grp['correct'] += 1
        ch = grp['children'].setdefault(child_l3, {'total': 0, 'correct': 0})
        ch['total'] += 1
        if l3c:
            ch['correct'] += 1

    if l3_stats_by_l2:
        print("--- 三级分类子级准确率（按二级父类） ---")
        print("  - 前提: 一、二级分类均正确")
        for parent, stats in sorted(l3_stats_by_l2.items()):
            total = stats['total']
            correct = stats['correct']
            acc = (correct / total * 100) if total > 0 else 0
            print(f"  ▶ 二级={parent}: {acc:.2f}% ({correct}/{total})")
            for child, st in sorted(stats['children'].items()):
                ct, cc = st['total'], st['correct']
                a = (cc / ct * 100) if ct > 0 else 0
                print(f"      - 三级={child}: {a:.2f}% ({cc}/{ct})")
        print("")
    print("--- 三级分类 (条件) ---")
    print(f"  - 前提: 一、二级分类均正确")
    print(f"  - 准确率: {l3_accuracy:.2f}% ({l3_correct_count}/{l3_eligible_count})\n")
    print("--- 端到端准确率 ---")
    print(f"  - 定义: 三级分类全部正确")
    print(f"  - 准确率: {end_to_end_accuracy:.2f}% ({end_to_end_correct_count}/{total_samples})")
    print("\n--- 评估完成 ---")

def default_output_file() -> Path:
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return PROJECT_ROOT / f"evaluation_results_{timestamp}.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="评估贵州/江西工单分层分类准确率。")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE, help="测试集 JSON 或 XLSX")
    parser.add_argument("--prompt-dir", type=Path, default=DEFAULT_PROMPT_DIR, help="提示词目录")
    parser.add_argument("--output", type=Path, default=None, help="评估明细 JSON 输出路径")
    parser.add_argument(
        "--max-workers",
        type=int,
        default=int(os.environ.get("EVAL_MAX_WORKERS", "32")),
        help="并发线程数",
    )
    parser.add_argument("--samples", type=int, default=1000, help="最多评估的样本数")
    return parser


def main(argv=None):
    global MAX_WORKERS, OUTPUT_JSON_FILE, SAMPLES_TO_EVALUATE

    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.test_file.is_file():
        parser.error(f"测试文件不存在: {args.test_file}")
    if not args.prompt_dir.is_dir():
        parser.error(f"提示词目录不存在: {args.prompt_dir}")
    if args.max_workers < 1:
        parser.error("--max-workers 必须大于 0")
    if args.samples is not None and args.samples < 1:
        parser.error("--samples 必须大于 0")

    output_file = args.output or default_output_file()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    MAX_WORKERS = args.max_workers
    SAMPLES_TO_EVALUATE = args.samples
    OUTPUT_JSON_FILE = str(output_file)
    evaluate_hierarchical(str(args.test_file), str(args.prompt_dir))


if __name__ == "__main__":
    main()
