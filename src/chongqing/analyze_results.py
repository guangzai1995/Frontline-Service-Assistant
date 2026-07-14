import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def normalize_label(s: str) -> str:
    if s is None:
        return ""
    return str(s).strip().replace("\u3000", " ").replace("\xa0", " ")


def load_results(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="汇总重庆评估结果中的准确率与混淆项。")
    parser.add_argument("result_file", type=Path, help="evaluation_results JSON 文件")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    path = args.result_file
    if not path.is_file():
        parser.error(f"评估结果文件不存在: {path}")

    data = load_results(path)

    # Collect stats
    l1_confusion = defaultdict(Counter)
    l1_errors = []
    l2_confusion = defaultdict(Counter)
    l2_errors = []
    api_errors = 0
    total = 0

    for r in data:
        total += 1
        true_l1 = normalize_label(r.get('true_labels', {}).get('level1'))
        pred_l1 = normalize_label(r.get('predictions', {}).get('level1'))
        true_l2 = normalize_label(r.get('true_labels', {}).get('level2'))
        pred_l2 = normalize_label(r.get('predictions', {}).get('level2'))

        if pred_l1 == "":
            api_errors += 1
        if true_l1 and pred_l1:
            l1_confusion[true_l1][pred_l1] += 1
        if true_l1 != pred_l1:
            l1_errors.append({
                'description': r.get('description', '')[:120],
                'true_l1': true_l1,
                'pred_l1': pred_l1
            })

        # L2 stats only when eligible (脚本策略：仅在L1正确时统计L2)
        if true_l1 and pred_l1 and (true_l1 == pred_l1):
            if true_l2 and pred_l2:
                l2_confusion[true_l2][pred_l2] += 1
            if true_l2 != pred_l2:
                l2_errors.append({
                    'description': r.get('description', '')[:120],
                    'true_l1': true_l1,
                    'true_l2': true_l2,
                    'pred_l2': pred_l2
                })

    # Print summary
    print(f"Total samples: {total}")
    print(f"Empty/failed L1 predictions: {api_errors}")

    # Overall accuracy from confusion
    correct = sum(l1_confusion[c][c] for c in l1_confusion)
    acc = (correct / total * 100) if total else 0.0
    print(f"L1 accuracy (recomputed): {acc:.2f}%  ({correct}/{total})")

    # L2 accuracy conditional on L1 correct
    l1_correct_total = correct
    l2_correct = sum(l2_confusion[c][c] for c in l2_confusion)
    l2_acc = (l2_correct / l1_correct_total * 100) if l1_correct_total else 0.0
    print(f"L2 accuracy (cond on L1 correct): {l2_acc:.2f}%  ({l2_correct}/{l1_correct_total})")

    # Top confusions
    print("\nTop L1 confusions (true -> predicted):")
    pairs = Counter()
    for t, preds in l1_confusion.items():
        for p, n in preds.items():
            if t != p:
                pairs[(t, p)] += n
    for (t, p), n in pairs.most_common(20):
        print(f"  {t} -> {p}: {n}")

    # Show a few error examples per top confusion
    examples_per_pair = defaultdict(list)
    for e in l1_errors:
        key = (e['true_l1'], e['pred_l1'])
        if len(examples_per_pair[key]) < 3:
            examples_per_pair[key].append(e['description'])

    print("\nExamples:")
    shown = 0
    for (t, p), _ in pairs.most_common(8):
        print(f"\n-- {t} -> {p} --")
        for ex in examples_per_pair[(t, p)]:
            print(f"  - {ex}")
        shown += 1
        if shown >= 8:
            break

    # Category coverage check
    print("\nCategory coverage (true labels seen):")
    for t in sorted(l1_confusion.keys()):
        total_t = sum(l1_confusion[t].values())
        correct_t = l1_confusion[t][t]
        acc_t = (correct_t / total_t * 100) if total_t else 0.0
        print(f"  {t}: {acc_t:.1f}%  ({correct_t}/{total_t})")

    # L2 confusion summary
    if l2_confusion:
        print("\nTop L2 confusions (true -> predicted) [only L1-correct samples considered]:")
        l2_pairs = Counter()
        for t, preds in l2_confusion.items():
            for p, n in preds.items():
                if t != p:
                    l2_pairs[(t, p)] += n
        for (t, p), n in l2_pairs.most_common(20):
            print(f"  {t} -> {p}: {n}")

        l2_examples_per_pair = defaultdict(list)
        for e in l2_errors:
            key = (e['true_l2'], e['pred_l2'])
            if len(l2_examples_per_pair[key]) < 3:
                l2_examples_per_pair[key].append(e['description'])

        print("\nL2 error examples:")
        shown2 = 0
        for (t, p), _ in l2_pairs.most_common(8):
            print(f"\n-- {t} -> {p} --")
            for ex in l2_examples_per_pair[(t, p)]:
                print(f"  - {ex}")
            shown2 += 1
            if shown2 >= 8:
                break


if __name__ == "__main__":
    main()
