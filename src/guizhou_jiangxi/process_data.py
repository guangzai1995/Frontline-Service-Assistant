import argparse
import json
import os
import re

from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import pandas as pd
from openai import OpenAI
from sklearn.model_selection import train_test_split
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

DEFAULT_INPUT = (
    PROJECT_ROOT
    / "data/jiangxi_guizhou/地市_处理/工单列表@贵州@202509（1110已检查）_六盘水分公司_质量校验.xlsx"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/jiangxi_guizhou/results/guizhou_processed_data"
DEFAULT_PROMPT_DIR = PROJECT_ROOT / "prompt/jiangxi_guizhou"

class LLMClient:
    """封装 LLM 客户端与调用逻辑。"""

    def __init__(self, api_key: str, base_url: str, model: str = "deepseek-chat", temperature: float = 0.2):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def generate_category_description(self, category_name: str, samples: List[str]) -> str:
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
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                stream=False,
            )
            description = response.choices[0].message.content.strip()
            return description
        except Exception as e:
            print(f"为类别 '{category_name}' 生成描述时出错: {e}")
            return f"与'{category_name}'相关的问题。"


def sanitize_for_filename(text: str) -> str:
    """清理文本，使其可以安全地用作文件名。"""
    return re.sub(r'[\\/*?:"<>|]', "", text)

def load_xlsx_with_label_path(
    input_path: str,
    desc_col: str = '问题描述',
    label_col: str = '省份问题分类',
    sep: str = '->',
    require_full_path: bool = True,
) -> Optional[pd.DataFrame]:
    """
    将包含“问题描述/省份问题分类”的表转换为标准列：description, level1, level2, level3。
    当找不到指定列时返回 None。
    支持缺失的二/三级标签：
    - 默认保留并填充为空字符串（兼容只做一级或二级任务）。
    - 若 require_full_path=True，则直接丢弃未提供完整三级路径的记录。
    """
    raw = pd.read_excel(input_path)
    if (desc_col not in raw.columns) or (label_col not in raw.columns):
        return None

    descs = raw[desc_col].astype(str).fillna("")
    labels = raw[label_col].astype(str).fillna("")
    parts = labels.str.split(sep, n=2, expand=True)
    for i in range(3):
        if i not in parts.columns:
            parts[i] = ''
    parts = parts[[0, 1, 2]].fillna('').astype(str)
    parts = parts.applymap(lambda x: x.strip())

    df = pd.DataFrame({
        'description': descs,
        'level1': parts[0],
        'level2': parts[1],
        'level3': parts[2],
    })

    # 仅丢弃无描述的记录
    df['description'] = df['description'].astype(str).fillna('').str.strip()
    for col in ['level1', 'level2', 'level3']:
        df[col] = df[col].astype(str).fillna('').str.strip()

    if require_full_path:
        before = len(df)
        df = df[(df['level1'] != '') & (df['level2'] != '') & (df['level3'] != '')]
        print(f"过滤掉缺失任一层级的记录 {before - len(df)} 条 (require_full_path=True)。")
    df = df[df['description'] != '']
    return df

@dataclass
class PromptConfig:
    base_prompt_dir: str
    force_regenerate: bool = False
    levels_to_generate: Optional[List[int]] = None

class PromptGenerator:
    """负责生成并保存不同层级的提示词。"""

    def __init__(self, llm: LLMClient, config: PromptConfig):
        self.llm = llm
        self.config = config
        os.makedirs(self.config.base_prompt_dir, exist_ok=True)

    @staticmethod
    def _sample_for_category(category_df: pd.DataFrame, level: str) -> List[str]:
        """优化抽样逻辑，保证覆盖度并限制至 50 条样本。"""
        samples_df = pd.DataFrame()
        if level in ['一级', '二级'] and 'level3' in category_df.columns:
            # 仅使用非空的 level3 进行覆盖抽样
            filtered = category_df[category_df['level3'].notna() & (category_df['level3'] != '')]
            if not filtered.empty:
                samples_df = filtered.groupby('level3', group_keys=False).apply(
                    lambda x: x.sample(min(len(x), 1), random_state=42)
                )
        remaining_needed = 50 - len(samples_df)
        if remaining_needed > 0:
            remaining_df = category_df.drop(samples_df.index) if not samples_df.empty else category_df
            if len(remaining_df) > 0:
                additional = remaining_df.sample(n=min(remaining_needed, len(remaining_df)), random_state=42)
                samples_df = pd.concat([samples_df, additional])
        if samples_df.empty:
            samples_df = category_df.sample(n=min(len(category_df), 50), random_state=42)
        return samples_df['description'].tolist()

    def _create_prompt_for_level(self, df: pd.DataFrame, level: str, category_col: str) -> str:
        categories = sorted([cat for cat in df[category_col].unique() if pd.notna(cat) and cat != ''])
        category_descriptions: List[str] = []
        print(f"  为 {len(categories)} 个 '{level}' 类别生成描述...")
        for i, category in enumerate(categories):
            category_df = df[df[category_col] == category]
            samples = self._sample_for_category(category_df, level)
            description = self.llm.generate_category_description(category, samples)
            category_descriptions.append(f"## {category}：{description}")
            print(f"    ({i+1}/{len(categories)}) 类别 '{category}' 的描述已生成。")
        return "\n\n".join(category_descriptions)

    def create_all_prompts(self, df: pd.DataFrame) -> None:
        levels = self.config.levels_to_generate or [1, 2, 3]

        # Level 1
        if 1 in levels:
            level1_path = os.path.join(self.config.base_prompt_dir, 'prompt_template_level1.txt')
            if self.config.force_regenerate or not os.path.exists(level1_path):
                print("\n--- 生成一级分类提示词 ---")
                l1_desc = self._create_prompt_for_level(df, '一级', 'level1')
                level1_prompt = (
                    "你是一名资深工单分类专家。任务：仅依据给定的工单描述，在下方列出的【一级分类】中精确选择唯一一个最匹配的类别。\n\n"
                    "请严格遵守：\n"
                    "- 只返回类别名称本身，不要附加任何解释、标点或引号。\n"
                    "- 严格依据每个“## 类别：定义/边界/反例”的规则判定，优先按定义与“排他规则”执行，其次再参考关键词。\n"
                    "- 若多个类别均相关，优先选择覆盖范围更窄、与问题本质更贴近、且在“判定顺序”中更靠前的类别。\n"
                    "- 不允许创造或改写类别名称；不得多选或返回列表。\n"
                    "- 输出使用中文。\n\n"
                    f"候选类别与定义：\n\n{l1_desc}"
                )
                with open(level1_path, 'w', encoding='utf-8') as f:
                    f.write(level1_prompt)
                print(f"一级分类提示词已保存到 {level1_path}")
            else:
                print(f"跳过：从 {level1_path} 加载现有的一级提示词。")

        # Level 2
        if 2 in levels:
            print("\n--- 生成二级分类提示词 ---")
            level1_categories = sorted([cat for cat in df['level1'].unique() if pd.notna(cat) and cat != ''])
            for l1_cat in level1_categories:
                level2_path = os.path.join(self.config.base_prompt_dir, f'prompt_template_level2_{sanitize_for_filename(l1_cat)}.txt')
                if self.config.force_regenerate or not os.path.exists(level2_path):
                    print(f"为一级分类 '{l1_cat}' 生成二级分类提示词...")
                    df_l1 = df[df['level1'] == l1_cat]
                    if not df_l1.empty:
                        l2_desc = self._create_prompt_for_level(df_l1, '二级', 'level2')
                        level2_prompt = (
                            "你是一名资深工单分类专家。任务：仅依据给定的工单描述，在下方列出的【二级分类】中精确选择唯一一个最匹配的类别。\n\n"
                            "请严格遵守：\n"
                            "- 只返回类别名称本身，不要附加任何解释、标点或引号。\n"
                            "- 依据每个“## 类别：描述”的定义与边界进行匹配，优先用定义判定，其次再参考关键词相似度。\n"
                            "- 若多个类别均相关，选择覆盖范围更窄且更贴近问题本质的那个。\n"
                            "- 不允许创造或改写类别名称；不得多选或返回列表。\n"
                            "- 输出使用中文。\n\n"
                            f"候选类别与定义：\n\n{l2_desc}"
                        )
                        with open(level2_path, 'w', encoding='utf-8') as f:
                            f.write(level2_prompt)
                        print(f"  二级分类提示词已保存到 {level2_path}")
                else:
                    print(f"跳过：为一级分类 '{l1_cat}' 加载现有的二级提示词。")

        # Level 3
        if 3 in levels:
            print("\n--- 生成三级分类提示词 ---")
            level2_categories = sorted([cat for cat in df['level2'].unique() if pd.notna(cat) and cat != ''])
            for l2_cat in level2_categories:
                level3_path = os.path.join(self.config.base_prompt_dir, f'prompt_template_level3_{sanitize_for_filename(l2_cat)}.txt')
                if self.config.force_regenerate or not os.path.exists(level3_path):
                    print(f"为二级分类 '{l2_cat}' 生成三级分类提示词...")
                    df_l2 = df[df['level2'] == l2_cat]
                    if not df_l2.empty:
                        l3_desc = self._create_prompt_for_level(df_l2, '三级', 'level3')
                        level3_prompt = (
                            "你是一名资深工单分类专家。任务：仅依据给定的工单描述，在下方列出的【三级分类】中精确选择唯一一个最匹配的类别。\n\n"
                            "请严格遵守：\n"
                            "- 只返回类别名称本身，不要附加任何解释、标点或引号。\n"
                            "- 依据每个“## 类别：描述”的定义与边界进行匹配，优先用定义判定，其次再参考关键词相似度。\n"
                            "- 若多个类别均相关，选择覆盖范围更窄且更贴近问题本质的那个。\n"
                            "- 不允许创造或改写类别名称；不得多选或返回列表。\n"
                            "- 输出使用中文。\n\n"
                            f"候选类别与定义：\n\n{l3_desc}"
                        )
                        with open(level3_path, 'w', encoding='utf-8') as f:
                            f.write(level3_prompt)
                        print(f"  三级分类提示词已保存到 {level3_path}")
                else:
                    print(f"跳过：为二级分类 '{l2_cat}' 加载现有的三级提示词。")

class DatasetBuilder:
    """负责构建分层数据集并持久化到文件。"""

    def __init__(self, prompts_cache: Dict[str, str]):
        self.prompts_cache = prompts_cache

    def _full_prompt(self, description: str, level: int, row: pd.Series) -> Tuple[str, Optional[str]]:
        if level == 1:
            prompt_file = 'prompt_template_level1.txt'
            tmpl = self.prompts_cache.get(prompt_file)
            label = row['level1']
        elif level == 2:
            prompt_file = f"prompt_template_level2_{sanitize_for_filename(row['level1'])}.txt"
            tmpl = self.prompts_cache.get(prompt_file)
            label = row['level2']
        elif level == 3:
            prompt_file = f"prompt_template_level3_{sanitize_for_filename(row['level2'])}.txt"
            tmpl = self.prompts_cache.get(prompt_file)
            label = row['level3']
        else:
            return "", None

        # 缺少模板或标签为空则跳过该样本
        if not tmpl:
            print(f"警告: 未找到提示文件 {prompt_file}")
            return "", None
        if label is None or str(label).strip() == "":
            return "", None
        return f"{tmpl}\n\n现在，请对以下工单进行分类：\n{description}", label

    def create_hierarchical_dataset(self, dataframe: pd.DataFrame, output_dir: str, level: int) -> None:
        dataset: List[Dict[str, str]] = []
        set_type = os.path.basename(os.path.normpath(output_dir))
        print(f"\n--- 正在为 Level {level} 创建 {set_type} 数据集 ---")

        for _, row in dataframe.iterrows():
            description = row['description']
            full_prompt, output = self._full_prompt(description, level, row)
            if not full_prompt:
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


@dataclass
class SplitConfig:
    test_size: float = 0.1
    random_state: int = 42

class DataProcessor:
    """协调数据加载、提示生成、数据集构建与合并。"""

    def __init__(self, llm: LLMClient, prompt_config: PromptConfig, split_config: SplitConfig):
        self.llm = llm
        self.prompt_gen = PromptGenerator(llm, prompt_config)
        self.split_config = split_config

    @staticmethod
    def _load_dataframe(input_path: str) -> pd.DataFrame:
        print("--- 开始数据处理 ---")
        # 优先尝试使用统一解析方法
        df = load_xlsx_with_label_path(input_path)
        if df is None:
            print("未检测到问题描述/省份问题分类列，按默认列解析……")
            raw = pd.read_excel(input_path)
            tmp = raw.copy()
            expected = ['description', 'level1', 'level2', 'level3']
            if all(col in tmp.columns for col in expected):
                df = tmp[expected].copy()
            else:
                need = min(4, len(tmp.columns))
                df = tmp.iloc[:, :need].copy()
                df.columns = expected[:need]
                for col in expected:
                    if col not in df.columns:
                        df[col] = ''

        # 清洗：仅丢弃空描述，其余层级允许缺失
        df['description'] = df['description'].astype(str).fillna('').str.strip()
        for col in ['level1', 'level2', 'level3']:
            if col in df.columns:
                df[col] = df[col].astype(str).fillna('').str.strip()
        df = df[df['description'] != '']

        print(f"已加载 {len(df)} 条有效数据（允许缺失二/三级标签）。")
        return df

    @staticmethod
    def _load_prompts_cache(base_prompt_dir: str) -> Dict[str, str]:
        prompts_cache: Dict[str, str] = {}
        print("\n--- 加载所有提示词到内存 ---")
        if not os.path.exists(base_prompt_dir):
            print(f"错误：提示目录不存在 {base_prompt_dir}")
            return prompts_cache
        for prompt_file in os.listdir(base_prompt_dir):
            if prompt_file.endswith('.txt'):
                with open(os.path.join(base_prompt_dir, prompt_file), 'r', encoding='utf-8') as f:
                    prompts_cache[prompt_file] = f.read()
        print(f"已加载 {len(prompts_cache)} 个提示文件。")
        return prompts_cache

    def _split_train_test(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        print("\n--- 划分训练集和测试集 ---")
        try:
            # 仅对非空的 level3 做分层，且保证每类至少2条
            non_empty_l3 = df[df['level3'].astype(str).str.len() > 0]
            counts = non_empty_l3['level3'].value_counts()
            valid_classes = counts[counts >= 2].index
            stratify_df = non_empty_l3[non_empty_l3['level3'].isin(valid_classes)]
            train_df, test_df = train_test_split(
                stratify_df,
                test_size=self.split_config.test_size,
                random_state=self.split_config.random_state,
                stratify=stratify_df['level3']
            )
        except Exception:
            print("警告: 某些三级分类样本过少，无法进行分层抽样。将使用普通随机抽样。")
            train_df, test_df = train_test_split(
                df,
                test_size=self.split_config.test_size,
                random_state=self.split_config.random_state
            )
        print(f"训练集大小: {len(train_df)}")
        print(f"测试集大小: {len(test_df)}")
        return train_df, test_df

    @staticmethod
    def merge_train_datasets(base_output_dir: str, levels_to_merge: List[int], output_filename: str) -> None:
        print("\n--- 开始合并训练数据集 ---")
        merged_data: List[Dict[str, str]] = []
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

    @staticmethod
    def merge_eval_datasets(base_output_dir: str, levels_to_merge: List[int], output_filename: str) -> None:
        """合并指定层级的评估（测试）数据集为单一文件。输入已包含完整提示，无需后处理。"""
        print("\n--- 开始合并评估数据集 ---")
        merged_data: List[Dict[str, str]] = []
        for level in levels_to_merge:
            test_file_path = os.path.join(base_output_dir, f'level{level}', 'test', 'test.json')
            if os.path.exists(test_file_path):
                try:
                    with open(test_file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        merged_data.extend(data)
                    print(f"  已加载并合并 {len(data)} 条来自 Level {level} 的评估数据。")
                except Exception as e:
                    print(f"  错误：无法读取或解析文件 {test_file_path}: {e}")
            else:
                print(f"  警告：未找到评估文件 {test_file_path}，跳过。")

        if merged_data:
            output_path = os.path.join(base_output_dir, output_filename)
            try:
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(merged_data, f, ensure_ascii=False, indent=4)
                print(f"\n成功合并 {len(merged_data)} 条评估记录到: {output_path}")
            except Exception as e:
                print(f"错误：无法写入合并后的评估文件 {output_path}: {e}")
        else:
            print("没有可合并的评估数据。")

    def process(
        self,
        input_path: str,
        base_output_dir: str,
        prompt_levels_to_generate: Optional[List[int]] = None,
        dataset_levels_to_generate: Optional[List[int]] = None,
        merge_output: bool = False,
        drop_incomplete: bool = False,
        merge_eval: bool = False,
    ) -> None:
        df = self._load_dataframe(input_path)

        # 根据需求决定是否丢弃缺失标签的行（动态而不是在加载时一刀切）
        levels_needed = set((prompt_levels_to_generate or []) + (dataset_levels_to_generate or []))
        if drop_incomplete and levels_needed:
            before = len(df)
            # 若需要 level2 则过滤缺失 level2；需要 level3 则过滤缺失 level3；一级始终保留非空描述
            if 2 in levels_needed:
                df = df[df['level2'] != '']
            if 3 in levels_needed:
                df = df[df['level3'] != '']
            after = len(df)
            print(f"按需求过滤缺失层级数据: {before - after} 条被丢弃 (目标层级={sorted(levels_needed)}).")

        # 生成提示词
        self.prompt_gen.config.levels_to_generate = prompt_levels_to_generate
        self.prompt_gen.create_all_prompts(df)

        # 加载提示缓存
        prompts_cache = self._load_prompts_cache(self.prompt_gen.config.base_prompt_dir)
        builder = DatasetBuilder(prompts_cache)

        # 训练/测试划分
        train_df, test_df = self._split_train_test(df)

        # 生成数据集
        dataset_levels = dataset_levels_to_generate or [1, 2, 3]
        for level in dataset_levels:
            train_output_dir = os.path.join(base_output_dir, f'level{level}', 'train')
            builder.create_hierarchical_dataset(train_df, train_output_dir, level)
            test_output_dir = os.path.join(base_output_dir, f'level{level}', 'test')
            builder.create_hierarchical_dataset(test_df, test_output_dir, level)

        # 合并输出
        if merge_output:
            self.merge_train_datasets(base_output_dir, dataset_levels, 'merged_train.json')
        if merge_eval:
            self.merge_eval_datasets(base_output_dir, dataset_levels, 'merged_eval.json')

        print(f"\n--- 数据处理完成 ---")
        print(f"分层数据集已保存在: {base_output_dir}")


def _default_llm_client() -> LLMClient:
    """从环境变量读取密钥与URL，避免硬编码。"""
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    model = os.environ.get("DEEPSEEK_MODEL_NAME", "deepseek-chat")
    if not api_key:
        raise RuntimeError("未设置 DEEPSEEK_API_KEY，请在根目录 .env 中配置。")
    return LLMClient(api_key=api_key, base_url=base_url, model=model)

def process_data(
    input_path: str,
    base_output_dir: str,
    force_regenerate: bool = False,
    prompt_levels_to_generate: Optional[List[int]] = None,
    dataset_levels_to_generate: Optional[List[int]] = None,
    merge_output: bool = False,
    drop_incomplete: bool = False,
    merge_eval: bool = False,
    prompt_dir=DEFAULT_PROMPT_DIR,
) -> None:
    llm = _default_llm_client()
    prompt_cfg = PromptConfig(base_prompt_dir=str(prompt_dir), force_regenerate=force_regenerate)
    split_cfg = SplitConfig(test_size=0.1, random_state=42)
    processor = DataProcessor(llm=llm, prompt_config=prompt_cfg, split_config=split_cfg)
    processor.process(
        input_path=input_path,
        base_output_dir=base_output_dir,
        prompt_levels_to_generate=prompt_levels_to_generate,
        dataset_levels_to_generate=dataset_levels_to_generate,
        merge_output=merge_output,
        drop_incomplete=drop_incomplete,
        merge_eval=merge_eval,
    )

def parse_levels(value: str) -> list[int]:
    try:
        levels = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("层级必须是整数。") from exc
    if not levels or any(level not in (1, 2, 3) for level in levels):
        raise argparse.ArgumentTypeError("层级必须是 1、2、3 的逗号分隔组合。")
    return levels


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="生成贵州/江西工单分层提示词与训练/测试数据。")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="输入 Excel 文件")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="数据集输出目录")
    parser.add_argument("--prompt-dir", type=Path, default=DEFAULT_PROMPT_DIR, help="提示词目录")
    parser.add_argument("--force-regenerate", action="store_true", help="强制重新生成提示词")
    parser.add_argument("--prompt-levels", type=parse_levels, default=[1, 2, 3], help="提示词层级，如 1,2,3")
    parser.add_argument("--dataset-levels", type=parse_levels, default=[1, 2, 3], help="数据集层级，如 1,2,3")
    parser.add_argument("--merge-output", action="store_true", help="合并训练集")
    parser.add_argument("--merge-eval", action="store_true", help="合并评估集")
    parser.add_argument("--drop-incomplete", action="store_true", help="丢弃层级标签不完整的数据")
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
        drop_incomplete=args.drop_incomplete,
        merge_eval=args.merge_eval,
        prompt_dir=str(args.prompt_dir),
    )


if __name__ == "__main__":
    main()
