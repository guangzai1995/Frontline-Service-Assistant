import os
import json
import pandas as pd
from openai import OpenAI
from sklearn.model_selection import train_test_split



# --- 模型客户端初始化 ---
# 使用与 evaluate.py 相同的配置
api_key = os.environ.get("QWEN_API_KEY", "")
base_url = os.environ.get("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
model_name = os.environ.get("QWEN_MODEL_NAME", "qwen3-235b-a22b")
client = OpenAI(api_key=api_key, base_url=base_url)

def generate_category_description(category_name, samples):
    """
    使用 LLM 根据样本生成类别描述。
    """
    sample_texts = "\n".join([f"- {s}" for s in samples])

    prompt = (
        f"你是一个精通业务的分析专家。请根据以下关于'{category_name}'工单类别的15个实际案例，"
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
        return f"与'{category_name}'相关的问题。" # 出错时使用默认描述

def create_prompt(df, template_path='prompt/Guizhou-Work-Order/prompt_template.txt'):
    """
    从文件加载提示词模板，为每个类别生成描述并填充.
    """
    print("开始为每个类别生成描述...")
    with open(template_path, 'r', encoding='utf-8') as f:
        prompt_template = f.read()

    categories = df['category'].unique()
    category_descriptions = []

    for i, category in enumerate(categories):
        # 为每个类别选取5个样例
        samples_df = df[df['category'] == category].sample(min(len(df[df['category'] == category]), 15))
        samples = samples_df['description'].tolist()

        # 生成描述
        description = generate_category_description(category, samples)
        category_descriptions.append(f"## {category}：{description}")
        print(f"  ({i+1}/{len(categories)}) 类别 '{category}' 的描述已生成。")


    categories_str = "\n\n".join(category_descriptions)

    # 使用生成的描述列表格式化提示
    full_prompt = prompt_template.format(categories=categories_str)

    print("所有类别描述生成完毕！")
    return full_prompt

def process_data(input_path, train_output_path, test_output_path, force_regenerate=False):
    """
    处理XLSX数据，生成提示，划分数据集并保存为JSON。
    如果提示文件已存在，则直接使用，否则会生成新的。
    """
    generated_prompt_path = 'prompt/Guizhou-Work-Order/generated_prompt.txt'

    # 读取数据
    df = pd.read_excel(input_path)
    df.columns = ['description', 'category']

    # 检查是否强制重新生成或提示文件不存在
    if force_regenerate or not os.path.exists(generated_prompt_path):
        print("未找到现有提示词或被强制更新，开始生成新的提示词...")
        full_prompt = create_prompt(df)
        # 保存生成的完整提示词
        with open(generated_prompt_path, 'w', encoding='utf-8') as f:
            f.write(full_prompt)
        print(f"完整的提示词已保存到 {generated_prompt_path}")
    else:
        print(f"从 {generated_prompt_path} 加载现有提示词...")
        with open(generated_prompt_path, 'r', encoding='utf-8') as f:
            full_prompt = f.read()

    # 划分训练集和测试集
    train_df, test_df = train_test_split(df, test_size=0.1, random_state=42, stratify=df['category'])

    print("\n训练集各类别数量:")
    print(train_df['category'].value_counts())

    print("\n测试集各类别数量:")
    print(test_df['category'].value_counts())

    # 保存为XLSX
    train_xlsx_path = train_output_path.replace('.json', '.xlsx')
    test_xlsx_path = test_output_path.replace('.json', '.xlsx')
    train_df.to_excel(train_xlsx_path, index=False)
    test_df.to_excel(test_xlsx_path, index=False)

    # 处理并保存训练集
    train_data = []
    for index, row in train_df.iterrows():
        train_data.append({
            "input": full_prompt + row['description'],
            "output": row['category']
        })

    with open(train_output_path, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=4)

    # 处理并保存测试集
    test_data = []
    for index, row in test_df.iterrows():
        test_data.append({
            "input": full_prompt + row['description'],
            "output": row['category']
        })

    with open(test_output_path, 'w', encoding='utf-8') as f:
        json.dump(test_data, f, ensure_ascii=False, indent=4)

    print(f"数据处理完成，训练集保存在 {train_output_path}，测试集保存在 {test_output_path}")

if __name__ == '__main__':
    input_file = 'data/Guizhou-Work-Order/贵州工单数据V0.3.xlsx'
    train_file = 'data/Guizhou-Work-Order/train.json'
    test_file = 'data/Guizhou-Work-Order/test.json'
    # 设置为 True 可强制重新生成提示词
    process_data(input_file, train_file, test_file, force_regenerate=False)
