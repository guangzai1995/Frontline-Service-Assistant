import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DESC_MARKER = "现在，请对以下工单进行分类：\n"


def sanitize_for_filename(text: str) -> str:
    """清理文本，使其可以安全地用作文件名（与 process_data 中逻辑保持一致）。"""
    import re

    text = text or ""
    # 去除文件系统不支持的字符
    text = re.sub(r'[\\/*?:"<>|]', "", text)
    # 去掉首尾空白
    return text.strip()


def extract_description_from_input(full_input: str) -> str:
    """从训练json的input字段中抽取工单原始描述。"""
    if not isinstance(full_input, str):
        return ""
    if DESC_MARKER not in full_input:
        return ""
    prefix, marker, tail = full_input.partition(DESC_MARKER)
    # tail 即为描述文本（可能包含换行和尾部空白）
    return tail.strip()


def load_level_train_json(base_dir: str, level: int):
    """加载某一层级的原始train.json，并返回样本列表及描述->索引映射/标签映射。"""
    json_path = os.path.join(base_dir, f"level{level}", "train", "train.json")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"未找到原始训练文件: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = list(data)
    desc_to_indices: dict[str, list[int]] = defaultdict(list)
    desc_to_label: dict[str, str] = {}

    for idx, item in enumerate(samples):
        full_input = item.get("input", "")
        desc = extract_description_from_input(full_input)
        label = str(item.get("output", "")).strip()
        key = desc.strip()
        if not key:
            continue
        desc_to_indices[key].append(idx)
        # 若同一描述出现多次且label不同，后续再做校验，这里只记录第一个
        if key not in desc_to_label:
            desc_to_label[key] = label

    return samples, desc_to_indices, desc_to_label, json_path


def check_label_consistency(orig_label: str | None, aug_label: str | None, level_name: str, desc: str, method: str):
    """校验增强数据中的标签与原始标签是否一致，不一致时打印告警。"""
    if orig_label is None or aug_label is None:
        return
    o = str(orig_label).strip()
    a = str(aug_label).strip()
    if not o or not a:
        return
    if o != a:
        print(
            f"[WARN] 标签不一致 (增强方式={method}, 层级={level_name})：描述=『{desc}』 原始标签='{o}' 增强标签='{a}'"
        )


def build_augmented_datasets(
    excel_path: str,
    base_output_dir: str,
    sheet_name: str = "增强后训练数据",
):
    """
    根据增强Excel，将原有训练json中的描述替换为增强后的文本，
    并按“增强方式”分别生成新的json训练数据。

    - 对于存在增强数据的原始样本：用该样本的所有增强文本替换原文本（原文本不再保留）。
    - 对于不存在增强数据的原始样本：保留原始样本。
    - 输出路径：data/Chongqin-Work-Order/levelX/train/train_<增强方式>.json
    """

    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"未找到增强数据Excel: {excel_path}")

    print(f"读取增强数据: {excel_path} (sheet='{sheet_name}')")
    df = pd.read_excel(excel_path, sheet_name=sheet_name)

    # 预期列名
    col_original = "原始文本"
    col_method = "增强方式"
    col_aug_text = "增强文本"
    col_l1 = "一级热点"
    col_l2 = "二级热点"
    col_l3 = "三级热点"

    for col in [col_original, col_method, col_aug_text, col_l1, col_l2, col_l3]:
        if col not in df.columns:
            raise ValueError(f"增强数据缺少必需列: {col}")

    # 去除原始文本为空的行
    df[col_original] = df[col_original].astype(str).str.strip()
    df[col_aug_text] = df[col_aug_text].astype(str).str.strip()
    df = df[df[col_original] != ""]

    # 按增强方式分组
    method_groups = df.groupby(col_method)

    # 汇总一个“全量增强”映射：不区分增强方式，后面生成一份“所有增强方式都加上的”训练集
    all_aug_by_desc: dict[str, list[dict]] = defaultdict(list)
    for _, row in df.iterrows():
        orig = str(row[col_original]).strip()
        if not orig:
            continue
        all_aug_by_desc[orig].append(row.to_dict())

    # 先把三层原始train.json和索引/标签映射全部加载进来
    print("加载原始三层训练数据……")
    base_dir = base_output_dir
    (l1_samples, l1_desc_to_idx, l1_desc_to_label, l1_train_path) = load_level_train_json(base_dir, 1)
    (l2_samples, l2_desc_to_idx, l2_desc_to_label, l2_train_path) = load_level_train_json(base_dir, 2)
    (l3_samples, l3_desc_to_idx, l3_desc_to_label, l3_train_path) = load_level_train_json(base_dir, 3)

    print(f"Level1 样本数: {len(l1_samples)}")
    print(f"Level2 样本数: {len(l2_samples)}")
    print(f"Level3 样本数: {len(l3_samples)}")

    level_meta = {
        1: {
            "samples": l1_samples,
            "desc_to_idx": l1_desc_to_idx,
            "desc_to_label": l1_desc_to_label,
            "label_col": col_l1,
            "name": "一级",
        },
        2: {
            "samples": l2_samples,
            "desc_to_idx": l2_desc_to_idx,
            "desc_to_label": l2_desc_to_label,
            "label_col": col_l2,
            "name": "二级",
        },
        3: {
            "samples": l3_samples,
            "desc_to_idx": l3_desc_to_idx,
            "desc_to_label": l3_desc_to_label,
            "label_col": col_l3,
            "name": "三级",
        },
    }

    # 为了统计覆盖情况，提前构建所有原始描述集合
    all_original_descs = set(l1_desc_to_idx.keys()) | set(l2_desc_to_idx.keys()) | set(l3_desc_to_idx.keys())

    print(f"总共有 {len(all_original_descs)} 条不同的原始描述（去重后）。")

    for method, g in method_groups:
        method_str = str(method).strip() or "未命名方式"
        print("\n==============================")
        print(f"处理增强方式: {method_str}")

        # 当前增强方式下，按原始文本聚合
        aug_by_desc: dict[str, list[dict]] = defaultdict(list)
        for _, row in g.iterrows():
            orig = str(row[col_original]).strip()
            if not orig:
                continue
            aug_by_desc[orig].append(row.to_dict())

        print(f"该增强方式涉及的原始文本数: {len(aug_by_desc)}")

        method_safe = sanitize_for_filename(method_str)

        # 针对每一个层级分别生成新的训练json
        for level in (1, 2, 3):
            meta = level_meta[level]
            original_samples = meta["samples"]
            desc_to_idx = meta["desc_to_idx"]
            desc_to_label = meta["desc_to_label"]
            label_col = meta["label_col"]
            level_name = meta["name"]

            new_samples = []
            replaced_count = 0
            expanded_count = 0
            not_found_in_excel = 0

            for desc_key, indices in desc_to_idx.items():
                # 这个原始描述在当前增强方式下是否有增强
                aug_rows = aug_by_desc.get(desc_key, [])

                if not aug_rows:
                    # 没有增强数据：保留原始样本（可能有多条索引）
                    for idx in indices:
                        new_samples.append(original_samples[idx])
                        not_found_in_excel += 1
                    continue

                # 存在增强数据：用所有增强文本替换原文本
                orig_label = desc_to_label.get(desc_key)
                for row in aug_rows:
                    aug_text = str(row.get(col_aug_text, "")).strip()
                    if not aug_text:
                        continue

                    # 校验标签一致性
                    aug_label_col_val = row.get(label_col, None)
                    check_label_consistency(orig_label, aug_label_col_val, level_name, desc_key, method_str)

                    # 以第一个索引处的样本为模板（相同描述下其它索引应结构一致）
                    base_sample = original_samples[indices[0]]
                    full_input = base_sample.get("input", "")
                    prefix, marker, tail = full_input.partition(DESC_MARKER)
                    if not marker:
                        # 找不到分隔符，保留原文以免破坏数据
                        new_samples.append(base_sample)
                        continue
                    new_input = prefix + marker + aug_text

                    new_item = {
                        "input": new_input,
                        "output": base_sample.get("output"),
                    }
                    new_samples.append(new_item)
                    expanded_count += 1

                replaced_count += 1

            out_dir = os.path.join(base_output_dir, f"level{level}", "train")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"train_{method_safe}.json")

            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(new_samples, f, ensure_ascii=False, indent=4)

            print(
                f"  Level{level}({level_name}) -> {out_path} | 原始样本={len(original_samples)} 新样本={len(new_samples)} "
                f"替换了{replaced_count}个原始描述，新增增强样本{expanded_count}条，无增强保留原样{not_found_in_excel}条。"
            )

    # 生成一份“全量增强”的训练集：将所有增强方式的样本都叠加进来
    print("\n==============================")
    print("生成汇总的全量增强训练集（所有增强方式一起应用）……")

    for level in (1, 2, 3):
        meta = level_meta[level]
        original_samples = meta["samples"]
        desc_to_idx = meta["desc_to_idx"]
        desc_to_label = meta["desc_to_label"]
        label_col = meta["label_col"]
        level_name = meta["name"]

        new_samples_all = []
        replaced_count = 0
        expanded_count = 0
        not_found_in_excel = 0

        for desc_key, indices in desc_to_idx.items():
            aug_rows_all = all_aug_by_desc.get(desc_key, [])

            if not aug_rows_all:
                # 没有任何增强：保留原始样本
                for idx in indices:
                    new_samples_all.append(original_samples[idx])
                    not_found_in_excel += 1
                continue

            # 有至少一条增强：用所有增强文本替换原文本
            orig_label = desc_to_label.get(desc_key)
            for row in aug_rows_all:
                aug_text = str(row.get(col_aug_text, "")).strip()
                if not aug_text:
                    continue

                # 校验标签一致性（method 使用 ALL 标识汇总）
                aug_label_col_val = row.get(label_col, None)
                check_label_consistency(orig_label, aug_label_col_val, level_name, desc_key, "ALL")

                base_sample = original_samples[indices[0]]
                full_input = base_sample.get("input", "")
                prefix, marker, tail = full_input.partition(DESC_MARKER)
                if not marker:
                    new_samples_all.append(base_sample)
                    continue
                new_input = prefix + marker + aug_text

                new_item = {
                    "input": new_input,
                    "output": base_sample.get("output"),
                }
                new_samples_all.append(new_item)
                expanded_count += 1

            replaced_count += 1

        out_dir = os.path.join(base_output_dir, f"level{level}", "train")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "train_all_augment.json")

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(new_samples_all, f, ensure_ascii=False, indent=4)

        print(
            f"  Level{level}({level_name}) -> {out_path} | 原始样本={len(original_samples)} 新样本={len(new_samples_all)} "
            f"替换了{replaced_count}个原始描述，新增增强样本{expanded_count}条，无增强保留原样{not_found_in_excel}条。"
        )

    print("\n全部增强方式处理完成（含单独方式与全量增强）。")


def build_parser() -> argparse.ArgumentParser:
    default_output_dir = PROJECT_ROOT / "data/Chongqin-Work-Order"
    parser = argparse.ArgumentParser(description="将增强 Excel 应用到重庆分层训练集。")
    parser.add_argument(
        "--excel",
        type=Path,
        default=default_output_dir / "【数据增强】数据增强原型开发与AB验证排期.xlsx",
        help="增强数据 Excel",
    )
    parser.add_argument("--output-dir", type=Path, default=default_output_dir, help="分层训练集目录")
    parser.add_argument("--sheet-name", default="增强后训练数据", help="增强数据工作表名称")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.excel.is_file():
        parser.error(f"增强数据 Excel 不存在: {args.excel}")

    build_augmented_datasets(
        excel_path=str(args.excel),
        base_output_dir=str(args.output_dir),
        sheet_name=args.sheet_name,
    )


if __name__ == "__main__":
    main()
