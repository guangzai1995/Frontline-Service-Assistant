import os
import json
import pandas as pd
from openai import OpenAI
import concurrent.futures
from tqdm import tqdm
import re
from typing import Dict, Any
import datetime

# --- 配置 ---
API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
BASE_URL = "http://10.200.1.14:22422/v1"
MODEL_NAME = "lora1"
MAX_WORKERS = 32
SAMPLES_TO_EVALUATE = None
OUTPUT_JSON_FILE = f"evaluation_results_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

# --- 初始化 ---
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

def sanitize_for_filename(text: str) -> str:
    return re.sub(r'[\\/*?:"<>|]', "", text)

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
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"调用模型API时出错: {e}")
        return ""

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

    l1_full_prompt = f"{l1_prompt_template}\n\n现在，请对以下工单进行分类：\n{description}"
    log_entry['prompts']['level1'] = l1_full_prompt

    pred_l1 = get_prediction(l1_full_prompt)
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

    l2_full_prompt = f"{l2_prompt_template}\n\n现在，请对以下工单进行���类：\n{description}"
    log_entry['prompts']['level2'] = l2_full_prompt

    pred_l2 = get_prediction(l2_full_prompt)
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

    l3_full_prompt = f"{l3_prompt_template}\n\n现在，请对以下工单进行分类：\n{description}"
    log_entry['prompts']['level3'] = l3_full_prompt

    pred_l3 = get_prediction(l3_full_prompt)
    log_entry['predictions']['level3'] = pred_l3

    if pred_l3 == true_l3:
        log_entry['correctness']['l3_correct'] = True
        log_entry['correctness']['end_to_end_correct'] = True
    else:
        log_entry['correctness']['l3_correct'] = False

    return log_entry

def evaluate_hierarchical(test_file_path: str, prompt_dir: str):
    try:
        prompts = load_prompts(prompt_dir)
        if test_file_path.endswith('.xlsx'):
            df = pd.read_excel(test_file_path)
        elif test_file_path.endswith('.json'):
            df = pd.read_json(test_file_path, orient='records', lines=True)
        else:
            raise ValueError("Unsupported file format. Please use .xlsx or .json")

        # 确保列名正确
        if '工单描述' in df.columns and '一级分类' in df.columns:
             df = df.rename(columns={'工单描述': 'description', '一级分类': 'level1', '二级分类': 'level2', '三级分类': 'level3'})
        else:
            df.columns = ['description', 'level1', 'level2', 'level3']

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

    print("--- 二级分类 (条件) ---")
    print(f"  - 前提: 一级分类正确")
    print(f"  - 准确率: {l2_accuracy:.2f}% ({l2_correct_count}/{l2_eligible_count})\n")
    print("--- 三级分类 (条件) ---")
    print(f"  - 前提: 一、二级分类均正确")
    print(f"  - 准确率: {l3_accuracy:.2f}% ({l3_correct_count}/{l3_eligible_count})\n")
    print("--- 端到端准确率 ---")
    print(f"  - 定义: 三级分类全部正确")
    print(f"  - 准确率: {end_to_end_accuracy:.2f}% ({end_to_end_correct_count}/{total_samples})")
    print("\n--- 评估完成 ---")

if __name__ == '__main__':
    test_file = 'data/Chongqin-Work-Order/test.json'
    prompt_folder = 'prompt/Chongqin-Work-Order'
    evaluate_hierarchical(test_file, prompt_folder)
