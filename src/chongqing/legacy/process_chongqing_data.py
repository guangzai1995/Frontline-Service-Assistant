import os
import json
import pandas as pd
from openai import OpenAI
from sklearn.model_selection import train_test_split
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# --- 模型客户端初始化 ---
api_key = os.environ.get("QWEN_API_KEY", "")
base_url = os.environ.get("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
model_name = os.environ.get("QWEN_MODEL_NAME", "qwen3-235b-a22b")
client = OpenAI(api_key=api_key, base_url=base_url)

def sanitize_for_filename(text):
    """清理文本，使其可以安全地用作文件名。"""
    return re.sub(r'[\\/*?:"<>|]', "", text)

def generate_category_description(category_name, samples):
    """
    使用 LLM 根据样本生成类别描述。
    """
    sample_texts = "\n".join([f"- {s}" for s in samples])

    prompt = (
        f"你是一个精通业务的分析专家。请根据以下关于'{category_name}'工单类别的20个实际案例，"
        f"用一句话总结这个类别的核心定义和范围边界。描述必须清晰、简洁、准确，能够帮助他人理解这个分类。\n\n"
        f"工单示例：\n{sample_texts}\n\n"
        "请直接返回总结好的类别描述，不要包含任何其他多余的文字。"
    )

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            extra_body={"enable_thinking": False},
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
    """
    categories = sorted([cat for cat in df[category_col].unique() if pd.notna(cat) and cat != ''])
    category_descriptions = []

    print(f"  为 {len(categories)} 个 '{level}' 类别生成描述...")
    for i, category in enumerate(categories):
        # 从特定类别中随机抽取最多20个样本
        samples_df = df[df[category_col] == category].sample(n=min(len(df[df[category_col] == category]), 20), random_state=42)
        samples = samples_df['description'].tolist()

        description = generate_category_description(category, samples)
        category_descriptions.append(f"## {category}：{description}")
        print(f"    ({i+1}/{len(categories)}) 类别 '{category}' 的描述已生成。")

    return "\n\n".join(category_descriptions)

def create_all_prompts(df, base_prompt_dir, force_regenerate=False):
    """
    为所有层级创建和保存提示词文件。
    """
    os.makedirs(base_prompt_dir, exist_ok=True)

    # --- Level 1 ---
    level1_prompt_path = os.path.join(base_prompt_dir, 'prompt_template_level1.txt')
    if force_regenerate or not os.path.exists(level1_prompt_path):
        print("\n--- 生成一级分类提示词 ---")
        level1_descriptions = create_prompt_for_level(df, '一级', 'level1')
        level1_prompt = f"""你是一名资深工单分类专家。你的任务是：依据工单描述，从候选类别中选择最匹配的类别，并提供详细的思考过程。

请严格遵守以下格式：
1.  **思考过程**：首先，对工单内容进行分析，提取关键信息。然后根据候选类别与定义中的类别描述，分析哪一个类别最符合工单内容。最后，基于分析内容，明确指出哪个类别是最佳选择。
2.  **最终分类**：在思考过程之后，另起一行，并以“最终分类：”开头，紧接着是确切的类别名称。

**示例输出格式**：
思考过程：
1.  工单描述的核心是“无法上网”，这直接指向网络问题。
2.  分析候选类别：
    - “网络故障”：这个类别与“无法上网”高度相关，是主要考虑的选项。
    - “业务受理问题”：工单没有提到办理新业务或变更业务，因此不匹配。
    - “计费问题”：工单未提及费用或账单问题，因此不匹配。
3.  结论：最符合的类别是“网络故障”。

最终分类：网络故障

---
候选类别与定义：

{level1_descriptions}"""
        with open(level1_prompt_path, 'w', encoding='utf-8') as f:
            f.write(level1_prompt)
        print(f"一级分类提示词已保存到 {level1_prompt_path}")
    else:
        print(f"跳过：从 {level1_prompt_path} 加载现有的一级提示词。")

    # --- Level 2 ---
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

候选类别与定义：

{level2_descriptions}"""
                with open(level2_prompt_path, 'w', encoding='utf-8') as f:
                    f.write(level2_prompt)
                print(f"  二级分类提示词已保存到 {level2_prompt_path}")
        else:
            print(f"跳过：为一级分类 '{l1_cat}' 加载现有的二级提示词。")

    # --- Level 3 ---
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

候选类别与定义：

{level3_descriptions}"""
                with open(level3_prompt_path, 'w', encoding='utf-8') as f:
                    f.write(level3_prompt)
                print(f"  三级分类提示词已保存到 {level3_prompt_path}")
        else:
            print(f"跳过：为二级分类 '{l2_cat}' 加载现有的三级提示词。")

def generate_l1_thinking_output(row, prompt_template):
    """为单个L1工单生成带思考过程的输出。"""
    description = row['description']
    l1_cat = row['level1']

    try:
        level1_descriptions = prompt_template.split("候选类别与定义：")[1].strip()
    except IndexError:
        level1_descriptions = ""

    generation_prompt = (
        f"你是一个工单分类专家。请参考给定的工单描述和候选类别，生成一个详细的思考过程，最终引导至指定的分类结果。\n\n"
        f"工单描述：\n\"{description}\"\n\n"
        f"候选类别与定义：\n{level1_descriptions}\n\n"
        f"最终分类：\n{l1_cat}\n\n"
        f"请严格按照以下格式输出，不要添加任何额外的解释或标题：\n"
        "思考过程：\n"
        "1.  [对工单内容的分析]\n"
        "2.  [将工单与候选类别进行比较分析]\n"
        "3.  [得出结论]\n\n"
        "最终分类：[这里是最终分类的名称]"
    )

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": generation_prompt}],
            temperature=0.1,
            extra_body={"enable_thinking": False},
            stream=False
        )
        output = response.choices[0].message.content.strip()
        if "最终分类：" not in output:
            output = f"思考过程：\n分析略。\n\n最终分类：{l1_cat}"
    except Exception as e:
        print(f"为 L1 样本 (描述: {description[:30]}...) 生成思考过程时出错: {e}")
        output = f"思考过程：\n分析略。\n\n最终分类：{l1_cat}"

    full_prompt = f"{prompt_template}\n\n现在，请对以下工单进行分类：\n{description}"
    return {"input": full_prompt, "output": output}

def create_hierarchical_dataset(dataframe, output_dir, level, prompts_cache, debug_limit=None):
    """
    为指定层级创建数据集。
    """
    set_type = os.path.basename(os.path.normpath(output_dir))
    print(f"\n--- 正在为 Level {level} 创建 {set_type} 数据集 ---")

    if debug_limit:
        dataframe = dataframe.head(debug_limit)
        print(f"*** 调试模式：仅处理前 {debug_limit} 条记录。 ***")

    dataset = []
    if level == 1:
        prompt_file = 'prompt_template_level1.txt'
        prompt_template = prompts_cache.get(prompt_file)
        if not prompt_template:
            print(f"错误: 未找到提示文件 {prompt_file}")
            return

        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(generate_l1_thinking_output, row, prompt_template) for _, row in dataframe.iterrows()]

            for future in tqdm(as_completed(futures), total=len(futures), desc=f"  生成 L1 {set_type} 数据"):
                try:
                    result = future.result()
                    if result:
                        dataset.append(result)
                except Exception as e:
                    print(f"处理 L1 样本时发生意外错误: {e}")

    else: # Levels 2 and 3 (sequential)
        for _, row in tqdm(dataframe.iterrows(), total=len(dataframe), desc=f"  生成 L{level} {set_type} 数据"):
            description = row['description']
            output = None
            full_prompt = None

            if level == 2:
                l1_cat = row['level1']
                prompt_file = f'prompt_template_level2_{sanitize_for_filename(l1_cat)}.txt'
                prompt_template = prompts_cache.get(prompt_file)
                if not prompt_template:
                    # print(f"警告: 未找到提示文件 {prompt_file} for L1 category '{l1_cat}'")
                    continue
                full_prompt = f"{prompt_template}\n\n现在，请对以下工单进行分类：\n{description}"
                output = row['level2']

            elif level == 3:
                l2_cat = row['level2']
                prompt_file = f'prompt_template_level3_{sanitize_for_filename(l2_cat)}.txt'
                prompt_template = prompts_cache.get(prompt_file)
                if not prompt_template:
                    # print(f"警告: 未找到提示文件 {prompt_file} for L2 category '{l2_cat}'")
                    continue
                full_prompt = f"{prompt_template}\n\n现在，请对以下工单进行分类：\n{description}"
                output = row['level3']

            if full_prompt and output is not None:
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

def process_data(input_path, base_output_dir, force_regenerate=False, debug_limit=None):
    """
    处理JSON数据，生成分层提示，划分数据集并按层级保存。
    """
    base_prompt_dir = 'prompt/Chongqin-Work-Order'

    print("--- 开始数据处理 ---")
    try:
        df = pd.read_json(input_path, orient='records', lines=True)
    except ValueError:
        # 如果逐行读取失败，尝试作为标准JSON数组读取
        print("逐行读取JSON失败，尝试作为标准JSON数组读取...")
        df = pd.read_json(input_path)

    # 确保列存在
    expected_columns = ['description', 'level1', 'level2', 'level3']
    if not all(col in df.columns for col in expected_columns):
        print(f"错误：JSON文件必须包含以下列: {expected_columns}")
        return

    df.dropna(subset=['description', 'level1', 'level2', 'level3'], inplace=True)
    df = df.astype(str)
    print(f"已加载 {len(df)} 条有效数据。")

    create_all_prompts(df, base_prompt_dir, force_regenerate)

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

    for level in [1, 2, 3]:
        train_output_dir = os.path.join(base_output_dir, f'level{level}', 'train')
        create_hierarchical_dataset(train_df, train_output_dir, level, prompts_cache)

        test_output_dir = os.path.join(base_output_dir, f'level{level}', 'test')
        create_hierarchical_dataset(test_df, test_output_dir, level, prompts_cache)

    print(f"\n--- 数据处理完成 ---")
    print(f"分层数据集已保存在: {base_output_dir}")

if __name__ == '__main__':
    # 假设JSON文件与XLSX文件在同一目录下且文件名相同（扩展名除外）
    input_file = 'data/Chongqin-Work-Order/12667-热点问题打标.json'
    output_dir = 'data/Chongqin-Work-Order'
    # 设置为 True 将强制重新生成所有提示词和数据集
    # 设置 debug_limit 为一个较小的数字（如 20）以进行快速调试
    process_data(input_file, output_dir, force_regenerate=False, debug_limit=None)
