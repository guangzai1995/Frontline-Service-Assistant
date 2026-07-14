import argparse
import concurrent.futures
import json
import os
import re
import time
from pathlib import Path
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_INPUT = PROJECT_ROOT / "data/Chongqin-Work-Order/12667-热点问题打标.xlsx"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/Chongqin-Work-Order"
DEFAULT_PROMPT_DIR = PROJECT_ROOT / "prompt/Chongqin-Work-Order"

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


# 并发与重试配置（仅在 ENABLE_L1_THOUGHT_OUTPUT=True 时生效）
L1_THOUGHT_MAX_WORKERS = 16
L1_THOUGHT_MAX_RETRIES = 3
L1_THOUGHT_RETRY_BACKOFF_SEC = 1.5

# --- 生成配置 ---
# 是否在 Level 1 训练数据的 output 字段中加入思考过程（链式推理样式）
# 说明：开启后，Level 1 的 output 将变为如下格式：
# "思考过程：\n<若干条分析要点>\n\n最终类别：<类别名称>"
# 关闭时与原逻辑一致，仅为类别名称本身。
ENABLE_L1_THOUGHT_OUTPUT = False

def sanitize_for_filename(text):
    """清理文本，使其可以安全地用作文件名。"""
    return re.sub(r'[\\/*?:"<>|]', "", text)

def generate_category_description(category_name, samples):
    """
    使用 LLM 根据样本生成类别描述。
    """
    sample_texts = "\n".join([f"- {s}" for s in samples])

    prompt = (
        f"你是一个精通业务的分析专家。请根据以下关于'{category_name}'工单类别的50个实际案例，"
        f"用一句话总结这个类别的核心定义和范围边界。描述必须清晰、简洁、准确，能够帮助他人理解这个分类。\n\n"
        f"工单示例：\n{sample_texts}\n\n"
        "请直接返回总结好的类别描述，不要包含任何其他多余的文字。"
    )

    try:
        response = get_client().chat.completions.create(
            #model="qwen3-235b-a22b",  # 使用一个较快的模型来生成描述
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            #extra_body={"enable_thinking": False},
            stream=False
        )
        description = response.choices[0].message.content.strip()
        return description
    except Exception as e:
        print(f"为类别 '{category_name}' 生成描述时出错: {e}")
        return f"与'{category_name}'相关的问题。"

def create_prompt_for_level(df, level, category_col):
    """
    为指定的层级和数据集生成类别描述字符串。
    在为一级和二级分类生成描述时，会尝试从其包含的三级分类中抽样，以保证样本覆盖度。
    """
    categories = sorted([cat for cat in df[category_col].unique() if pd.notna(cat) and cat != ''])
    category_descriptions = []

    print(f"  为 {len(categories)} 个 '{level}' 类别生成描述...")
    for i, category in enumerate(categories):
        category_df = df[df[category_col] == category]

        # 优化抽样逻辑：优先从三级类别中抽样
        samples_df = pd.DataFrame()
        if level in ['一级', '二级'] and 'level3' in category_df.columns:
            # 尝试从每个 level3 子类别中抽取一个样本
            # 使用 .sample(1) 并保留原始索引
            samples_df = category_df.groupby('level3', group_keys=False).apply(lambda x: x.sample(min(len(x), 1), random_state=42))
        # 如果样本数不足 50，用随机样本补足
        remaining_needed = 50 - len(samples_df)
        if remaining_needed > 0:
            # 从尚未被选中的样本中随机抽取
            if not samples_df.empty:
                remaining_df = category_df.drop(samples_df.index)
            else:
                remaining_df = category_df

            if len(remaining_df) > 0:
                additional_samples = remaining_df.sample(n=min(remaining_needed, len(remaining_df)), random_state=42)
                samples_df = pd.concat([samples_df, additional_samples])

        # 如果 dataframe 为空，则使用原始的随机抽样方法
        if samples_df.empty:
            samples_df = category_df.sample(n=min(len(category_df), 50), random_state=42)

        samples = samples_df['description'].tolist()
        print(samples_df)
        description = generate_category_description(category, samples)
        category_descriptions.append(f"## {category}：{description}")
        print(f"    ({i+1}/{len(categories)}) 类别 '{category}' 的描述已生成。")

    return "\n\n".join(category_descriptions)

def _parse_level1_category_blocks(prompt_text: str):
    """从一级提示词模板中解析出 {类目: 描述块文本} 映射。

    兼容两种风格：
    - 单行：## 类目：一句话描述
    - 多行块：## 类目：\n定义/边界/反例 多行
    """
    lines = (prompt_text or "").splitlines()
    header_indices = []
    categories = []
    for idx, line in enumerate(lines):
        s = line.strip()
        if s.startswith("## "):
            # 提取标题中的类目名（去掉前缀和结尾冒号/空格）
            title = s[3:].strip()
            # 去掉中文/英文冒号
            if title.endswith("：") or title.endswith(":"):
                title = title[:-1].strip()
            header_indices.append(idx)
            categories.append(title)

    blocks = {}
    for i, start in enumerate(header_indices):
        end = header_indices[i + 1] if i + 1 < len(header_indices) else len(lines)
        title = categories[i]
        block = "\n".join(lines[start:end]).strip()
        blocks[title] = block
    return blocks


def _generate_l1_thought_via_api(description: str, label: str, label_block: str) -> str:
    """调用模型API生成思考过程，最后附上“最终类别：<label>”。

    约束：
    - 不要改动给定的类别名称
    - 不要编造超出工单描述的信息
    - 思考过程不超过3条，聚焦判定锚点与排他规则
    """
    desc = (description or "").strip()
    sys_prompt = (
        "你是一名资深工单分类解释助手。给定工单描述、目标的一级类别，以及该类别的定义/边界/反例说明，"
        "请生成简洁、合规的思考过程（2-3条），说明该工单为何应归入该类别，并避免编造事实。"
    )
    user_prompt = (
        f"工单描述：\n{desc}\n\n"
        f"目标一级类别：{label}\n\n"
        f"该类别的定义与边界（供参考，不要逐字复制）：\n{label_block}\n\n"
        "请按以下格式输出：\n"
        "思考过程：\n"
        "1) <要点1>\n"
        "2) <要点2>\n"
        "[可选]3) <要点3>\n\n"
        f"最终类别：{label}"
    )
    try:
        resp = get_client().chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        text = (resp.choices[0].message.content or "").strip()
        return text
    except Exception as e:
        # 退回到本地简化版拼装，保证不中断
        print(f"[WARN] 生成思考过程API失败，使用本地降级文本。原因: {e}")
        simple = build_l1_thought_output_fallback(description, label)
        return simple


def _generate_l1_thought_via_api_with_retry(description: str, label: str, label_block: str) -> str:
    """带重试的思考过程生成（包装API调用）。"""
    last_err = None
    for attempt in range(L1_THOUGHT_MAX_RETRIES + 1):
        try:
            return _generate_l1_thought_via_api(description, label, label_block)
        except Exception as e:
            last_err = e
            if attempt < L1_THOUGHT_MAX_RETRIES:
                time.sleep(L1_THOUGHT_RETRY_BACKOFF_SEC * (attempt + 1))
            else:
                break
    print(f"[WARN] 重试用尽，降级到本地思考过程。原因: {last_err}")
    return build_l1_thought_output_fallback(description, label)


def build_l1_thought_output_fallback(description: str, label: str) -> str:
    """本地降级：在API不可用时生成一个简要、可控的思考过程。"""
    desc = (description or "").strip().replace("\n", " ")
    if len(desc) > 80:
        desc = desc[:80] + "…"
    steps = [
        f"1) 读取工单描述：{desc}",
        "2) 对照一级类别的定义与排他规则，提取与该类别匹配的关键信号。",
        f"3) 结合判定顺序，判定应归入“{label}”。",
    ]
    return "思考过程:\n" + "\n".join(steps) + f"\n\n最终类别：{label}"

def create_all_prompts(df, base_prompt_dir, force_regenerate=False, levels_to_generate=None):
    """
    为指定层级创建和保存提示词文件。
    :param levels_to_generate: 一个包含要生成的层级的列表，例如 [1, 2, 3]。如果为 None，则生成所有层级。
    """
    if levels_to_generate is None:
        levels_to_generate = [1, 2, 3]  # 默认为所有层级

    os.makedirs(base_prompt_dir, exist_ok=True)

    # --- Level 1 ---
    if 1 in levels_to_generate:
        level1_prompt_path = os.path.join(base_prompt_dir, 'prompt_template_level1.txt')
        if force_regenerate or not os.path.exists(level1_prompt_path):
            print("\n--- 生成一级分类提示词 ---")
            level1_descriptions = create_prompt_for_level(df, '一级', 'level1')
            level1_prompt = f"""你是一名资深工单分类专家。任务：仅依据给定的工单描述，在下方列出的【一级分类】中精确选择唯一一个最匹配的类别。

请严格遵守：
- 只返回类别名称本身，不要附加任何解释、标点或引号。
- 严格依据每个“## 类别：定义/边界/反例”的规则判定，优先按定义与“排他规则”执行，其次再参考关键词。
- 若多个类别均相关，优先选择覆盖范围更窄、与问题本质更贴近、且在“判定顺序”中更靠前的类别。
- 不允许创造或改写类别名称；不得多选或返回列表。
- 输出使用中文。

候选类别与定义：\n\n{level1_descriptions}"""
            with open(level1_prompt_path, 'w', encoding='utf-8') as f:
                f.write(level1_prompt)
            print(f"一级分类提示词已保存到 {level1_prompt_path}")
        else:
            print(f"跳过：从 {level1_prompt_path} 加载现有的一级提示词。")

    # --- Level 2 ---
    if 2 in levels_to_generate:
        print("\n--- 生成二级分类提示词 ---")
        level1_categories = sorted([cat for cat in df['level1'].unique() if pd.notna(cat) and cat != ''])
        for l1_cat in level1_categories:
            level2_prompt_path = os.path.join(base_prompt_dir, f'prompt_template_level2_{sanitize_for_filename(l1_cat)}.txt')
            if force_regenerate or not os.path.exists(level2_prompt_path):
                print(f"为一级分类 '{l1_cat}' 生成二级分类提示词...")
                df_l1_subset = df[df['level1'] == l1_cat]
                if not df_l1_subset.empty:
                    level2_descriptions = create_prompt_for_level(df_l1_subset, '二级', 'level2')
                    level2_prompt = f"""你是一名资深工单分类专家。任务：仅依据给定的工单描述，在下方列出的【二级分类】中精确选择唯一一个最匹配的类别。

请严格遵守：
- 只返回类别名称本身，不要附加任何解释、标点或引号。
- 依据每个“## 类别：描述”的定义与边界进行匹配，优先用定义判定，其次再参考关键词相似度。
- 若多个类别均相关，选择覆盖范围更窄且更贴近问题本质的那个。
- 不允许创造或改写类别名称；不得多选或返回列表。
- 输出使用中文。

候选类别与定义：\n\n{level2_descriptions}"""
                    with open(level2_prompt_path, 'w', encoding='utf-8') as f:
                        f.write(level2_prompt)
                    print(f"  二级分类提示词已保存到 {level2_prompt_path}")
            else:
                print(f"跳过：为一级分类 '{l1_cat}' 加载现有的二级提示词。")

    # --- Level 3 ---
    if 3 in levels_to_generate:
        print("\n--- 生成三级分类提示词 ---")
        level2_categories = sorted([cat for cat in df['level2'].unique() if pd.notna(cat) and cat != ''])
        for l2_cat in level2_categories:
            level3_prompt_path = os.path.join(base_prompt_dir, f'prompt_template_level3_{sanitize_for_filename(l2_cat)}.txt')
            if force_regenerate or not os.path.exists(level3_prompt_path):
                print(f"为二级分类 '{l2_cat}' 生成三级分类提示词...")
                df_l2_subset = df[df['level2'] == l2_cat]
                if not df_l2_subset.empty:
                    level3_descriptions = create_prompt_for_level(df_l2_subset, '三级', 'level3')
                    level3_prompt = f"""你是一名资深工单分类专家。任务：仅依据给定的工单描述，在下方列出的【三级分类】中精确选择唯一一个最匹配的类别。

请严格遵守：
- 只返回类别名称本身，不要附加任何解释、标点或引号。
- 依据每个“## 类别：描述”的定义与边界进行匹配，优先用定义判定，其次再参考关键词相似度。
- 若多个类别均相关，选择覆盖范围更窄且更贴近问题本质的那个。
- 不允许创造或改写类别名称；不得多选或返回列表。
- 输出使用中文。

候选类别与定义：\n\n{level3_descriptions}"""
                    with open(level3_prompt_path, 'w', encoding='utf-8') as f:
                        f.write(level3_prompt)
                    print(f"  三级分类提示词已保存到 {level3_prompt_path}")
            else:
                print(f"跳过：为二级分类 '{l2_cat}' 加载现有的三级提示词。")

def create_hierarchical_dataset(dataframe, output_dir, level, prompts_cache):
    """
    为指定层级创建数据集。
    """
    dataset = []
    set_type = os.path.basename(os.path.normpath(output_dir))
    print(f"\n--- 正在为 Level {level} 创建 {set_type} 数据集 ---")

    # Level 1：启用思考过程时，走并发批量生成路径
    if level == 1 and ENABLE_L1_THOUGHT_OUTPUT:
        prompt_file = 'prompt_template_level1.txt'
        prompt_template = prompts_cache.get(prompt_file)
        if not prompt_template:
            print(f"警告: 未找到提示文件 {prompt_file}")
            return
        l1_cat_block_map = _parse_level1_category_blocks(prompt_template)

        items = []
        inputs = []
        for _, row in dataframe.iterrows():
            description = row['description']
            inputs.append(f"{prompt_template}\n\n现在，请对以下工单进行分类：\n{description}")
            items.append({
                'description': description,
                'label': row['level1'],
                'label_block': l1_cat_block_map.get(row['level1'], "")
            })

        thoughts = [None] * len(items)
        with concurrent.futures.ThreadPoolExecutor(max_workers=L1_THOUGHT_MAX_WORKERS) as executor:
            futures = {executor.submit(_generate_l1_thought_via_api_with_retry, it['description'], it['label'], it['label_block']): idx for idx, it in enumerate(items)}
            for fut in concurrent.futures.as_completed(futures):
                idx = futures[fut]
                try:
                    thoughts[idx] = fut.result()
                except Exception as e:
                    print(f"[WARN] 并发生成思考过程异常，使用降级文本。原因: {e}")
                    thoughts[idx] = build_l1_thought_output_fallback(items[idx]['description'], items[idx]['label'])

        # 汇总并写出
        for i, full_prompt in enumerate(inputs):
            dataset.append({"input": full_prompt, "output": thoughts[i]})

        os.makedirs(output_dir, exist_ok=True)
        json_path = os.path.join(output_dir, f'{set_type}.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, ensure_ascii=False, indent=4)
        xlsx_path = os.path.join(output_dir, f'{set_type}.xlsx')
        pd.DataFrame(dataframe).to_excel(xlsx_path, index=False)
        print(f"已成功为 Level {level} ({set_type}) 创建 {len(dataset)} 条记录。")
        print(f"  JSON -> {json_path}")
        print(f"  XLSX -> {xlsx_path}")
        return

    # 其他情况：逐条生成
    for _, row in dataframe.iterrows():
        description = row['description']

        if level == 1:
            prompt_file = 'prompt_template_level1.txt'
            prompt_template = prompts_cache.get(prompt_file)
            if not prompt_template:
                print(f"警告: 未找到提示文件 {prompt_file}")
                continue
            full_prompt = f"{prompt_template}\n\n现在，请对以下工单进行分类：\n{description}"
            output = row['level1']

        elif level == 2:
            l1_cat = row['level1']
            prompt_file = f'prompt_template_level2_{sanitize_for_filename(l1_cat)}.txt'
            prompt_template = prompts_cache.get(prompt_file)
            if not prompt_template:
                print(f"警告: 未找到提示文件 {prompt_file} for L1 category '{l1_cat}'")
                continue
            full_prompt = f"{prompt_template}\n\n现在，请对以下工单进行分类：\n{description}"
            output = row['level2']

        elif level == 3:
            l2_cat = row['level2']
            prompt_file = f'prompt_template_level3_{sanitize_for_filename(l2_cat)}.txt'
            prompt_template = prompts_cache.get(prompt_file)
            if not prompt_template:
                print(f"警告: 未找到提示文件 {prompt_file} for L2 category '{l2_cat}'")
                continue
            full_prompt = f"{prompt_template}\n\n现在，请对以下工单进行分类：\n{description}"
            output = row['level3']

        else:
            continue

        dataset.append({"input": full_prompt, "output": output})

    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(output_dir, f'{set_type}.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=4)

    xlsx_path = os.path.join(output_dir, f'{set_type}.xlsx')
    pd.DataFrame(dataframe).to_excel(xlsx_path, index=False)

    print(f"已成功为 Level {level} ({set_type}) 创建 {len(dataset)} 条记录。")
    print(f"  JSON -> {json_path}")
    print(f"  XLSX -> {xlsx_path}")

def merge_train_datasets(base_output_dir, levels_to_merge, output_filename):
    """
    将指定层级的训练JSON文件合并成一个单一的文件。
    """
    print("\n--- 开始合并训练数据集 ---")
    merged_data = []
    for level in levels_to_merge:
        train_file_path = os.path.join(base_output_dir, f'level{level}', 'train', 'train.json')
        if os.path.exists(train_file_path):
            try:
                with open(train_file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    merged_data.extend(data)
                print(f"  已加载并合并 {len(data)} 条来自 Level {level} 的数据。")
            except Exception as e:
                print(f"  错误：无法读取或解析文件 {train_file_path}: {e}")
        else:
            print(f"  警告：未找到训练文件 {train_file_path}，跳过。")

    if merged_data:
        output_path = os.path.join(base_output_dir, output_filename)
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(merged_data, f, ensure_ascii=False, indent=4)
            print(f"\n成功合并 {len(merged_data)} 条记录到: {output_path}")
        except Exception as e:
            print(f"错误：无法写入合并后的文件 {output_path}: {e}")
    else:
        print("没有可合并的数据。")

def process_data(
    input_path,
    base_output_dir,
    force_regenerate=False,
    prompt_levels_to_generate=None,
    dataset_levels_to_generate=None,
    merge_output=False,
    base_prompt_dir=DEFAULT_PROMPT_DIR,
):
    """
    处理XLSX数据，生成分层提示，划分数据集并按层级保存。
    :param prompt_levels_to_generate: 要生成提示词的层级列表，例如 [1, 2]。
    :param dataset_levels_to_generate: 要生成数据集的层级列表，例如 [1, 2]。
    :param merge_output: 是否将生成的训练集合并成一个文件。
    """
    print("--- 开始数据处理 ---")
    df = pd.read_excel(input_path)
    df.columns = ['description', 'level1', 'level2', 'level3']
    df.dropna(subset=['description', 'level1', 'level2', 'level3'], inplace=True)
    df = df.astype(str)
    print(f"已加载 {len(df)} 条有效数据。")

    create_all_prompts(df, base_prompt_dir, force_regenerate, levels_to_generate=prompt_levels_to_generate)

    prompts_cache = {}
    print("\n--- 加载所有提示词到内存 ---")
    if not os.path.exists(base_prompt_dir):
        print(f"错误：提示目录不存在 {base_prompt_dir}")
        return

    for prompt_file in os.listdir(base_prompt_dir):
        if prompt_file.endswith('.txt'):
            with open(os.path.join(base_prompt_dir, prompt_file), 'r', encoding='utf-8') as f:
                prompts_cache[prompt_file] = f.read()
    print(f"已加载 {len(prompts_cache)} 个提示文件。")

    print("\n--- 划分训练集和测试集 ---")
    try:
        # 确保用于分层的列中没有样本过少的类别
        counts = df['level3'].value_counts()
        to_filter = counts[counts < 2].index
        stratify_df = df[~df['level3'].isin(to_filter)]
        train_df, test_df = train_test_split(stratify_df, test_size=0.1, random_state=42, stratify=stratify_df['level3'])
    except Exception:
        print("警告: 某些三级分类样本过少，无法进行分层抽样。将使用普通随机抽样。")
        train_df, test_df = train_test_split(df, test_size=0.1, random_state=42)

    print(f"训练集大小: {len(train_df)}")
    print(f"测试集大小: {len(test_df)}")

    if dataset_levels_to_generate is None:
        dataset_levels_to_generate = [1,2,3]

    for level in dataset_levels_to_generate: #, 2, 3
        train_output_dir = os.path.join(base_output_dir, f'level{level}', 'train')
        create_hierarchical_dataset(train_df, train_output_dir, level, prompts_cache)

        test_output_dir = os.path.join(base_output_dir, f'level{level}', 'test')
        create_hierarchical_dataset(test_df, test_output_dir, level, prompts_cache)

    if merge_output:
        merge_train_datasets(base_output_dir, dataset_levels_to_generate, 'merged_train.json')

    print(f"\n--- 数据处理完成 ---")
    print(f"分层数据集已保存在: {base_output_dir}")

def parse_levels(value: str) -> list[int]:
    try:
        levels = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("层级必须是整数。") from exc
    if not levels or any(level not in (1, 2, 3) for level in levels):
        raise argparse.ArgumentTypeError("层级必须是 1、2、3 的逗号分隔组合。")
    return levels


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="生成重庆工单分层提示词与训练/测试数据。")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="输入 Excel 文件")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="数据集输出目录")
    parser.add_argument("--prompt-dir", type=Path, default=DEFAULT_PROMPT_DIR, help="提示词目录")
    parser.add_argument("--force-regenerate", action="store_true", help="强制重新生成提示词")
    parser.add_argument("--prompt-levels", type=parse_levels, default=[1], help="提示词层级，如 1,2,3")
    parser.add_argument("--dataset-levels", type=parse_levels, default=[1], help="数据集层级，如 1,2,3")
    parser.add_argument("--merge-output", action="store_true", help="合并所选层级训练集")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.input.is_file():
        parser.error(f"输入文件不存在: {args.input}")

    process_data(
        str(args.input),
        str(args.output_dir),
        force_regenerate=args.force_regenerate,
        prompt_levels_to_generate=args.prompt_levels,
        dataset_levels_to_generate=args.dataset_levels,
        merge_output=args.merge_output,
        base_prompt_dir=str(args.prompt_dir),
    )


if __name__ == "__main__":
    main()
