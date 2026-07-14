# `src` 脚本整理设计

## 背景

项目当前同时包含重庆、贵州/江西两套工单处理脚本。实际目录与 README 描述不一致，活动脚本和历史脚本混放，部分文件名存在 `evalutation`、`chongqin` 等拼写问题；部分入口依赖当前工作目录或固定的 `/work/project/...` 路径。仓库还没有 `.gitignore`，本地约 4.6 GB 的工单数据、生成结果、缓存和环境变量文件不适合进入 Git。

扫描还发现示例环境文件和部分 Python 脚本包含真实 API 凭据。此次整理必须在首次推送前移除这些凭据，并确保本地 `.env` 不会被提交。

## 目标

1. 保持重庆与贵州/江西两条业务链路独立，按脚本职责统一命名。
2. 将活动脚本与历史脚本明确分开，不删除历史实现。
3. 让主要入口不依赖启动时的当前目录，并允许通过命令行覆盖输入、输出和提示词路径。
4. 统一从环境变量加载模型配置，缺少必要配置时给出清晰错误。
5. 重写 README，使目录、配置和运行命令与实际项目一致。
6. 新建 `.gitignore`，仅把源码、提示词模板、示例配置和文档纳入首次推送。

## 不在本次范围内

- 不合并重庆与贵州/江西的业务逻辑。
- 不抽取跨地区公共 Python 包。
- 不调整分类、提示词生成、数据增强或评估算法。
- 不迁移、清洗或提交本地工单数据和模型生成结果。
- 不删除历史脚本和本地数据。

## 目录与命名

整理后的活动脚本结构如下：

```text
src/
├── chongqing/
│   ├── analyze_results.py
│   ├── augment_data.py
│   ├── convert_xlsx_to_json.py
│   ├── evaluate.py
│   ├── process_data.py
│   ├── sample_json.py
│   └── legacy/
│       ├── evaluate.py
│       ├── evaluate_hierarchical.py
│       ├── process_chongqing_data.py
│       └── process_data.py
└── guizhou_jiangxi/
    ├── evaluate.py
    └── process_data.py
```

文件映射：

- `src/chongqing/process_chongqin_data.py` → `src/chongqing/process_data.py`
- `src/chongqing/evalutation.py` → `src/chongqing/evaluate.py`
- `src/chongqing/apply_chongqin_augmentation.py` → `src/chongqing/augment_data.py`
- `src/chongqing/analyze_eval_results.py` → `src/chongqing/analyze_results.py`
- `src/chongqing/bak/` → `src/chongqing/legacy/`
- `src/chongqing/legacy/process_chongqin_data.py` → `src/chongqing/legacy/process_chongqing_data.py`
- `src/guizhou_jiangxi/evalutation.py` → `src/guizhou_jiangxi/evaluate.py`

## 路径与命令行接口

主要数据处理和评估入口使用 `pathlib.Path(__file__)` 推导项目根目录，默认路径保持现有业务含义：

- 重庆：`data/Chongqin-Work-Order` 与 `prompt/Chongqin-Work-Order`
- 贵州/江西：`data/jiangxi_guizhou` 与 `prompt/jiangxi_guizhou`

现有函数接口保持兼容；脚本入口增加 `argparse` 参数，以便覆盖输入文件、输出目录、提示词目录、并发数和是否强制生成提示词等常用配置。辅助脚本已有的参数语义保持不变。

输入文件不存在、JSON 格式不支持、模型配置缺失等情况继续以非零状态退出，并显示包含具体路径或变量名的错误信息。整理不改变模型调用的数据流和输出结构。

## 模型与密钥配置

活动脚本统一支持以下变量：

- `DEEPSEEK_API_KEY`
- `DEEPSEEK_BASE_URL`
- `DEEPSEEK_MODEL_NAME`
- `QWEN_API_KEY`
- `QWEN_BASE_URL`
- `QWEN_MODEL_NAME`
- `EVAL_MAX_WORKERS`

根目录 `.env` 是推荐位置；为兼容现有本地环境，贵州/江西目录下的 `.env` 可作为临时回退，但会被忽略。`env.example` 中只保留无效占位值，不保留任何真实 token。活动脚本中的硬编码 key 全部移除；历史脚本中的硬编码 key 同样清理，避免首次提交泄露凭据。

## README 与忽略规则

README 将包含：项目用途、真实目录树、各脚本职责、Python 依赖安装方式、环境变量配置、数据准备、重庆与贵州/江西运行示例、输出说明和安全提示。

`.gitignore` 至少排除：

- Python 缓存、测试/类型检查缓存、虚拟环境；
- `.env` 和其他本地环境文件，但保留 `env.example`；
- IDE 与操作系统文件；
- `data/`、根目录数据文件、Excel/压缩包；
- 生成的 prompt、评估结果、日志和备份 prompt 目录。

提示词模板目录保留在版本控制中，`generated_prompt.txt` 和带时间戳的临时生成目录不提交。

## 验证

实现后执行以下检查：

1. 对全部 Python 文件执行 `compileall` 语法检查。
2. 对带命令行接口的活动脚本执行 `--help` 冒烟检查。
3. 扫描源码和示例配置，确认不存在疑似 API key。
4. 使用 `git check-ignore` 验证 `.env`、`data/`、缓存和生成结果均被忽略，同时源码、模板和 README 可被提交。
5. 检查首次提交文件清单及体积，确保没有工单数据、生成数据或本地密钥。

## GitHub 发布

目标仓库 `guangzai1995/Frontline-Service-Assistant` 当前为空，且当前账号具有管理员权限。由于没有可作为 PR 基线的默认分支，本次将在本地初始化 `main`，先提交设计说明，再提交实现，最后直接首次推送 `main`。工作区的 `.git` 是平台只读占位目录，因此本次使用 `/tmp` 中的外置 Git 元数据管理同一工作树；该限制不影响远端提交内容和历史。
