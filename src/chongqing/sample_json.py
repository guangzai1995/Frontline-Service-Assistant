#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
随机从 JSON/JSONL 文件中抽取 N 条记录并输出为 JSON/JSONL。
- 自动识别输入是否为 JSON 数组或 JSON Lines（按行记录）。
- 默认输出与输入格式保持一致。
- 提供 --seed 以复现实验。

用法示例：
python3 src/sample_json.py \
  --input data/Chongqin-Work-Order/level1/test/test.json \
  --output data/Chongqin-Work-Order/level1/test/test_sample_200.json \
  --n 200 --seed 42
"""

import argparse
import json
import random
import sys
from pathlib import Path


def detect_format(path: Path) -> str:
    """检测文件格式："json" 或 "jsonl"。简单基于首字符判断。"""
    with path.open('r', encoding='utf-8') as f:
        first = f.read(1)
        if first == '[':
            return 'json'
        return 'jsonl'


def read_records(path: Path):
    fmt = detect_format(path)
    if fmt == 'json':
        with path.open('r', encoding='utf-8') as f:
            return json.load(f), fmt
    else:
        records = []
        with path.open('r', encoding='utf-8') as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                records.append(json.loads(s))
        return records, fmt


def write_records(path: Path, records, fmt: str):
    if fmt == 'json':
        with path.open('w', encoding='utf-8') as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
    else:
        with path.open('w', encoding='utf-8') as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description='从 JSON/JSONL 随机抽样 N 条记录')
    parser.add_argument('--input', required=True, help='输入文件路径（JSON 或 JSONL）')
    parser.add_argument('--output', required=True, help='输出文件路径（与输入格式一致）')
    parser.add_argument('--n', type=int, required=True, help='抽样条数')
    parser.add_argument('--seed', type=int, default=42, help='随机种子（默认 42）')
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)

    if not in_path.exists():
        print(f'输入文件不存在: {in_path}', file=sys.stderr)
        sys.exit(1)

    records, fmt = read_records(in_path)

    total = len(records)
    if total == 0:
        print('输入文件为空，无可抽样记录', file=sys.stderr)
        sys.exit(1)

    k = min(args.n, total)
    random.seed(args.seed)
    sample = random.sample(records, k)

    # 确保输出目录存在
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_records(out_path, sample, fmt)

    print(f'已从 {in_path} 随机抽取 {k}/{total} 条记录，写入 {out_path} （格式：{fmt}）。')


if __name__ == '__main__':
    main()
