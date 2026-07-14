import json
import os
from openai import OpenAI
import concurrent.futures
from tqdm import tqdm

api_key = os.environ.get("QWEN_API_KEY", "")
base_url = os.environ.get("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
model_name = os.environ.get("QWEN_MODEL_NAME", "qwen2.5-7b-instruct")
client = OpenAI(api_key=api_key,
                base_url=base_url)

def process_item(item):
    """
    处理单个测试项，调用模型并返回预测是否正确。
    """
    input_prompt = item.get("input")
    true_label = item.get("output")

    if not input_prompt or not true_label:
        # 对于格式不正确的项，我们返回 None，以便后续过滤
        return None

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "user", "content": input_prompt}
            ],
            temperature=0, # 为了获得确定性结果，将温度设置为 0
            extra_body={"enable_thinking": False},
            stream=False  # 非流式调用
        )

        predicted_label = response.choices[0].message.content.strip()

        # 可以在这里打印单项结果，但为了并发下的整洁输出，可以考虑只在最后总结
        # print(f"预测: {predicted_label} | 真实: {true_label} | {'正确' if predicted_label == true_label else '错误'}")

        return predicted_label == true_label
    except Exception as e:
        print(f"处理项目时出错: {e}")
        return None

def evaluate_model(test_file_path, max_workers=4):
    """
    读取测试数据，并发调用 OpenAI 模型进行评估，并计算准确率。
    """
    try:
        with open(test_file_path, 'r', encoding='utf-8') as f:
            test_data = json.load(f)
    except FileNotFoundError:
        print(f"错误: 测试文件 {test_file_path} 未找到。")
        return
    except json.JSONDecodeError:
        print(f"错误: {test_file_path} 文件格式不正确。")
        return

    # 从测试集中选取200条进行评估
    if len(test_data) > 200:
        test_data = test_data[:200]

    total_samples = len(test_data)
    print(f"开始评估 {total_samples} 条测试数据，使用 {max_workers} 个并发线程...")

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 使用tqdm来包装executor.map以显示进度条
        future_to_item = {executor.submit(process_item, item): item for item in test_data}
        for future in tqdm(concurrent.futures.as_completed(future_to_item), total=total_samples, desc="评估进度"):
            results.append(future.result())

    # 过滤掉处理失败或格式不正确的项 (结果为 None)
    valid_results = [r for r in results if r is not None]

    correct_predictions = sum(valid_results)
    total_predictions = len(valid_results)

    if total_predictions > 0:
        accuracy = (correct_predictions / total_predictions) * 100
        print("\n评估完成！")
        print(f"总评估样本数: {total_predictions}")
        print(f"正确预测数: {correct_predictions}")
        print(f"总体准确率: {accuracy:.2f}%")
    else:
        print("没有可用于评估的数据。")

if __name__ == '__main__':

    test_file = 'data/Binary-Classification/test.json'
    evaluate_model(test_file)
