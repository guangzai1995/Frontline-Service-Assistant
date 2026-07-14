# Frontline Service Assistant

面向一线工单场景的分层分类数据处理与大模型评估脚本集合。项目目前包含重庆、贵州/江西两条独立流程，支持提示词生成、训练/测试集构建、分层评估、数据增强和评估结果分析。

## 目录结构

```text
.
├── src/
│   ├── chongqing/              # 重庆工单处理、评估和辅助脚本
│   │   └── legacy/             # 保留的历史实现，不作为推荐入口
│   └── guizhou_jiangxi/        # 贵州/江西工单处理与评估脚本
├── prompt/                     # 可版本化的提示词模板
├── data/                       # 本地原始数据与生成结果，不提交 Git
├── env.example                 # 环境变量示例
└── README.md
```

活动入口：

| 脚本 | 用途 |
|---|---|
| `src/chongqing/process_data.py` | 生成重庆分层提示词并构建训练/测试集 |
| `src/chongqing/evaluate.py` | 评估重庆三级分类效果 |
| `src/chongqing/augment_data.py` | 将增强 Excel 应用到重庆训练集 |
| `src/chongqing/analyze_results.py` | 汇总评估准确率和主要混淆项 |
| `src/guizhou_jiangxi/process_data.py` | 构建贵州/江西分层数据集 |
| `src/guizhou_jiangxi/evaluate.py` | 评估贵州/江西分层分类效果 |

## 环境要求

- Python 3.10+
- pandas、scikit-learn、openai、tqdm、openpyxl、python-dotenv

安装依赖：

```bash
python3 -m pip install pandas scikit-learn openai tqdm openpyxl python-dotenv
```

## 模型配置

复制示例配置并填写实际值：

```bash
cp env.example .env
```

| 变量 | 用途 |
|---|---|
| `DEEPSEEK_API_KEY` | DeepSeek 或兼容服务的访问密钥 |
| `DEEPSEEK_BASE_URL` | DeepSeek 兼容接口地址 |
| `DEEPSEEK_MODEL_NAME` | 数据处理与评估使用的模型名 |
| `QWEN_API_KEY` | 通义千问兼容服务的访问密钥，供历史流程使用 |
| `QWEN_BASE_URL` | 通义千问兼容接口地址 |
| `QWEN_MODEL_NAME` | 通义千问模型名 |
| `EVAL_MAX_WORKERS` | 评估并发数，默认 `32` |

不要提交 `.env`。如果某个 API Key 曾写入脚本、文档或 Git 历史，请立即在服务端轮换。

## 数据准备

`data/` 仅用于本地原始工单和生成结果，已被 `.gitignore` 排除。不要将真实工单或包含客户信息的数据上传到 Git。

- 重庆默认输入：`data/Chongqin-Work-Order/12667-热点问题打标.xlsx`
- 贵州/江西默认输入：`data/jiangxi_guizhou/地市_处理/工单列表@贵州@202509（1110已检查）_六盘水分公司_质量校验.xlsx`

重庆输入表需要依次包含工单描述、一级分类、二级分类和三级分类。贵州/江西流程从表头中的分类路径构建各层级标签。可通过各脚本的命令行参数覆盖默认路径。

## 重庆流程

查看参数：

```bash
python3 src/chongqing/process_data.py --help
python3 src/chongqing/evaluate.py --help
python3 src/chongqing/augment_data.py --help
python3 src/chongqing/analyze_results.py --help
```

使用默认路径生成一级提示词和数据集：

```bash
python3 src/chongqing/process_data.py
```

生成全部层级并合并训练集：

```bash
python3 src/chongqing/process_data.py \
  --prompt-levels 1,2,3 \
  --dataset-levels 1,2,3 \
  --merge-output
```

运行评估并指定输出文件：

```bash
python3 src/chongqing/evaluate.py \
  --output evaluation_results_chongqing.json \
  --max-workers 8
```

应用数据增强并分析评估结果：

```bash
python3 src/chongqing/augment_data.py
python3 src/chongqing/analyze_results.py evaluation_results_chongqing.json
```

## 贵州/江西流程

查看参数：

```bash
python3 src/guizhou_jiangxi/process_data.py --help
python3 src/guizhou_jiangxi/evaluate.py --help
```

生成三层数据集和合并评估集：

```bash
python3 src/guizhou_jiangxi/process_data.py \
  --prompt-levels 1,2,3 \
  --dataset-levels 1,2,3 \
  --merge-output \
  --merge-eval \
  --drop-incomplete
```

运行合并评估：

```bash
python3 src/guizhou_jiangxi/evaluate.py \
  --output evaluation_results_guizhou_jiangxi.json
```

## 辅助脚本

重庆目录还包含两个独立工具：

```bash
python3 src/chongqing/convert_xlsx_to_json.py --help
python3 src/chongqing/sample_json.py --help
```

前者将 Excel 转为 JSON，后者从 JSON 数组或 JSONL 中可复现地抽样。

## 输出与版本控制

数据处理脚本按层级生成 `train/`、`test/` 下的 JSON/XLSX，可选生成 `merged_train.json` 和 `merged_eval.json`。评估脚本生成 `evaluation_results_*.json`。

以下内容不会进入 Git：

- `data/` 中的原始工单和生成数据；
- `.env` 与其他本地环境配置；
- `generated_prompt.txt`、评估结果和日志；
- Excel、压缩包、Python 缓存和虚拟环境。

源码、README、`env.example` 和可复用的 prompt 模板会纳入版本控制。
