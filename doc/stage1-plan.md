# Stage 1 计划：Qwen3-4B Verilog & MARS 最小 Diff 修复 SFT

> 本计划遵循 **Karpathy Guidelines**（先暴露假设与权衡、极简优先、范围克制、目标驱动可验证）。
> **唯一目标**：用真实学生提交数据对 `Qwen/Qwen3-4B` 做 BF16 LoRA SFT，使模型在 **Verilog 与 MARS（MIPS 汇编）** 题目上输出**可精确应用、功能正确且最小改动（防过度编辑）的 Patch**。
> **当前阶段重心**：先把**数据准备、清洗过滤与本地验证闭环**彻底做好；训练算力不再绑定 Colab A100，改为面向 **AutoDL 单卡（如 RTX 4090 24GB / A100）**，通过标准 LLaMA-Factory 配置保持平台无关。

---

## 0. 范围界定与已确认决策（Locked Decisions）

### 已锁定决策
- **基座模型**：统一为 **`Qwen/Qwen3-4B`**（BF16 LoRA SFT，单卡 24GB RTX 4090 即可训练，AutoDL 成本低、易租卡）。
- **配对规则**：同一 `(edx_username, problem_id)` 下的**任意相邻 `Fail → AC` 提交对**，依靠后续的最小改动 diff 阈值过滤掉整文件重写噪音。
- **Patch 输出格式**：确定采用 **Search/Replace 块格式**（行号无关、精确子串替换、天然最小改动）；评测脚本自动将其 apply 到原代码后，再生成标准 unified diff 计算精确编辑距离。

### Stage 1 做什么 / 不做什么（Surgical Scope）
- **做**：仅覆盖 `trebuchet-production` 中的 **Verilog (`problem_type='ise'`)** 与 **MARS (`problem_type='mars'`)**；仅训练与评测 **Task 1：最小修复，输出 Patch**。
- **不做（Out of Scope）**：不做 Stage 2（自然语言提示、防泄题、Student-Model Validation）；不做 RL / DRO / GRPO / DPO；不做 Logisim / Python / C / 选择填空题；Baseline 阶段不先引入教师模型大规模蒸馏复杂 `<think>` 推理链（零 API 成本先跑通真实学生最小 diff Baseline，后续再做短 CoT 消融）。

---

## 1. 剩余待确认假设与权衡（Think Before Coding）

| 编号 | 假设 / 风险点 | 当前事实 | 决策 / 备选方案 |
| :--- | :--- | :--- | :--- |
| **A1** | **测试点桶权限未验证（当前最大待确认项）** | `data/download/config.yaml` 仅配置了学生提交桶 `cscore-submission`，未确认该 MinIO 凭证能否下载 `judge_adminuploadedfile`（测试点 `.zip`）。 | Step 1 首要探测测试点下载权限。**若无权限**：功能验证备选为「用学生自身 AC 提交作黄金参考 + 自动生成/对拍测试激励（Verilog 构造简易 testbench 比较端口输出；MARS 构造标准输入对比 stdout）」。 |
| **A2** | **单文件先跑通 vs 多文件 CPU 延后** | 库内全部相邻 `Fail → AC` 对（不限时间）：<br>• **Verilog 单文件（Pre/P1, `.v`）**：**28,132 对**（132 题，3,455 学生）<br>• **MARS 单文件（P2, `.asm`）**：**13,109 对**（102 题，3,504 学生）<br>• **Verilog CPU 多文件（P4–P7, `.zip`）**：**43,685 对**（405 题，含 10–20 个 `.v` 文件，上下文极长） | **先完成 Phase 1A（单文件 Pre/P1 `.v` + P2 `.asm`，共 41,241 候选对）**，单样本 < 4K tokens，本地 `iverilog` + `Mars.jar` 可秒级验证。1A 闭环达标后，再在 **Phase 1B** 仅抽取 P4–P7 `.zip` 中实际改动的 1–3 个 `.v` 文件扩展。 |
| **A3** | **仿真器一致性** | 本地已安装 `iverilog` / `vvp` / `java`；线上 Verilog 为 Xilinx ISim/VCS，MARS 为课程版 `Mars.jar`。 | Phase 1A 单文件 Verilog 基本兼容 `iverilog -g2005`；MARS 需准备一份 `Mars4_5.jar`（或课程定制版 `Mars.jar`）供本地离线汇编与运行验证。 |

---

## 2. 极简技术方案（Simplicity First）

### 2.1 数据构造：只用「真实相邻 Fail → AC 最小修复对」
直接从 `trebuchet-production` + MinIO 抽取并清洗，不写复杂合成器：

1. **SQL 筛选条件**（排除 66 GB 的 `raw_output`，秒级查询）：
   - `problem_type IN ('ise', 'mars')`；Phase 1A 仅取 `is_cpu = false` 且提交文件后缀为 `.v` 或 `.asm`。
   - 同一 `(edx_username, problem_id)` 按 `(submitted_at, id)` 排序，取相邻满足 `fail (judge_result=1) → ac (judge_result=0)` 的配对（不限时间差）。
   - 关联抓取该次失败提交在 `judge_testcasejudgerecord` 中的首条非通过 `comment`（如 `HDLCompiler` 报错、语法错误或失败反馈，**严禁读取 `raw_output`**）。
2. **源码下载与去噪清洗（根治过度编辑的核心）**：
   - 复用 `data/download/config.py` 的 `connect_minio()` 批量拉取配对源码并处理 UTF-8 / GBK 编码。
   - **最小改动过滤规则**（因为不限时间窗口，严格用 diff 门槛剔除整文件重写/换思路提交）：
     - 去除纯注释与空行改动后，实际代码改动行数 `1 ≤ changed_lines ≤ 15`；
     - 归一化 Token Levenshtein 编辑比 `0 < edit_distance / len(tokens_fail) ≤ 0.25`；
     - 代码长度 `≤ 300 行`（单样本总 token 控制在 `≤ 4,096`）；
     - 同一学生同一题最多保留 1 对，并对 `(problem_id, buggy_code_hash)` 去重，同时限制单题最大样本占比（防止少数热门题主导分布）。
3. **目标数据规模与防泄漏切分**：
   - 从 **41,241** 候选对中精选清洗后，目标得到 **4,000–6,000 条高质量样本**（Verilog 与 MARS 均衡配比约 `1.5:1` 或 `1:1`，涵盖编译错误 CE 与功能错误 WA 两类）。
   - **严格按 `problem_id` + `edx_username` 切分（严禁随机按行切分）**：
     - **Train**：约 80% 题目（~3,500–4,500 条）
     - **Val**：约 10% 题目（~300–500 条）
     - **Test-Unseen**：独立 10% 未见题目（~200–300 条，检验泛化到新题）
     - **Test-Seen**：从 Train 题目中按**未见学生（`edx_username` 隔离）**留出 ~200 条（检验老题新学生表现）

### 2.2 统一 I/O 格式（Search/Replace Patch）

**System Prompt（极简固定）**：
```text
你是 Verilog 与 MIPS (MARS) 代码最小修复专家。根据题目描述、学生错误代码与评测反馈，仅输出修复所需的最小 Search/Replace 补丁块，严禁重写无关代码，不要输出多余解释。
```

**User Input**：
```markdown
## 题目类型
Verilog (或 MIPS/MARS)

## 题目描述
{problem_description}

## 评测反馈
{judge_result_type}: {first_failure_comment}

## 学生代码
```{lang}
{buggy_code}
```
```

**Assistant Target（确定性由 `difflib` 生成，100% 可还原）**：
```text
<<<<<<< SEARCH
{exact_buggy_snippet_with_2_to_3_context_lines}
=======
{exact_fixed_snippet}
>>>>>>> REPLACE
```
- 单处修复只输出 1 个块，最多允许 3 个连续最小块（自动合并邻近 hunk，并校验在原代码中唯一匹配）。
- 评测脚本先将模型输出的 Search/Replace 块 apply 到 `buggy_code` 得到 `repaired_code`，再生成 `(buggy_code, repaired_code)` 的标准 unified diff 来计算精确 `REdit`（编辑距离与改动行数）。
- Stage 1 Baseline 采用 **non-thinking 直接输出补丁**；等 Baseline 跑出分数后，再决定是否做短 `<think>` 消融。

### 2.3 代码与目录极简设计（现阶段聚焦数据与评测脚本）

```text
verilog-sft/
├── configs/
│   └── qwen3_4b_stage1_lora.yaml   # LLaMA-Factory BF16 LoRA SFT 配置（AutoDL 单卡直跑）
├── scripts/
│   ├── build_stage1_pairs.py       # 查 DB + 拉 MinIO + 过滤最小 diff + 生成标准 JSONL
│   ├── verify_patch.py             # Search/Replace apply + 生成 unified diff + iverilog/Mars 校验 + REdit
│   ├── eval_stage1.py              # 批量推理（Base vs SFT）并输出指标汇总表
│   └── download_model.py           # 下载 Qwen/Qwen3-4B（支持 HF 镜像 / ModelScope，适配 AutoDL）
└── data/
    ├── dataset_info.json           # LLaMA-Factory 数据集注册
    └── smoke_test.jsonl            # 50 条极小冒烟集（用于上卡前快速跑通）
```

### 2.4 Qwen3-4B LoRA SFT 基线配置（AutoDL 单卡）
- **推荐卡型**：AutoDL 单卡 **RTX 4090 (24GB)** 或 **A100 (40GB)**（`Qwen3-4B` BF16 权重约 8GB + LoRA + 4096 序列 + gradient checkpointing，24GB 显存充裕）。
- **核心超参**（LLaMA-Factory 标准 YAML）：
  - `model_name_or_path`: 本地 `Qwen/Qwen3-4B` 目录（国内 AutoDL 可用 ModelScope 或 HF Mirror 快速拉取）
  - `finetuning_type`: `lora`，`lora_rank`: `16`，`lora_alpha`: `32`，`lora_dropout`: `0.05`，`lora_target`: `all`
  - `bf16`: `true`，`flash_attn`: `sdpa`，`gradient_checkpointing`: `true`
  - `cutoff_len`: `4096`，`per_device_train_batch_size`: `2`（4090）或 `4`（A100），`gradient_accumulation_steps`: `16` / `8`（等效 batch=32）
  - `learning_rate`: `1e-4`，`lr_scheduler_type`: `cosine`，`warmup_ratio`: `0.05`，`num_train_epochs`: `3`
  - Checkpoint 存至数据盘 `/root/autodl-tmp/saves/stage1_qwen3_4b`（训练完同步/下载 LoRA adapter）。

---

## 3. 目标驱动执行步骤与验收标准（Goal-Driven Execution）

### 第一部分：现阶段本地即可完成（零 GPU 费用）

```text
Step 1. 探测 MinIO 源码与测试点可达性 + 补齐 Mars.jar（先抽 20 条探路）
  - 写最小探测脚本拉取 10 对 Verilog (.v) + 10 对 MARS (.asm) 相邻 Fail→AC 源码，
    同时探测当前 MinIO 凭证能否列出/下载测试点桶（judge_adminuploadedfile）
  - 确认本地 Mars.jar 路径
  → Verify:
    1) 20 对学生源码全部成功下载、正确解码，且 difflib 生成的 Search/Replace 块 100% 能唯一匹配并精确还原为 AC 代码
    2) 明确测试点桶权限结论，确定功能验证采用“真实测试集”还是“AC 对拍”
    3) 本地 `iverilog -g2005` 与 `java -jar <Mars.jar> a` 均可对下载样例正常执行语法/汇编检查

Step 2. 构建并冻结 Phase 1A 数据集（build_stage1_pairs.py + verify_patch.py）
  - 从 41,241 候选对中拉取、清洗、去重，生成 4,000–6,000 条高质量最小 diff 样本
  - 按 problem_id + edx_username 严格切分 Train / Val / Test-Seen / Test-Unseen
  - 同步生成 data/smoke_test.jsonl（50 条）、data/dataset_info.json 与统计报告
  → Verify:
    1) 泄漏检查：Train 与 Test-Unseen 的 `problem_id` 交集 = 0；Train 与 Test-Seen 的 `edx_username` 交集 = 0
    2) 确定性检查：100% 样本的 Search/Replace 块经 `verify_patch.py` 应用后与真实 `ac_code` 完全一致；
       全部满足 `1 <= changed_lines <= 15`、`edit_ratio <= 0.25`、token 长度 <= 4096 占比 > 99%
    3) 人工抽检 20 条（10 Verilog + 10 MARS）：无乱码、无整段重写噪音、评测反馈清晰有效

Step 3. 编写训练配置与评测脚本并完成本地离线自测（准备上 AutoDL）
  - 完成 configs/qwen3_4b_stage1_lora.yaml、scripts/download_model.py、scripts/eval_stage1.py
  - 用真实 ground-truth patch 作为 mock 输出跑通 `eval_stage1.py` 全流程，确认打包上传 AutoDL 所需文件清单
  → Verify:
    1) `eval_stage1.py` 对 ground-truth mock 输出跑出 Patch Apply Rate = 100%、unified diff 与 REdit 计算无异常
    2) 编译/功能校验器在 Test-Seen / Test-Unseen 的 AC 样本上通过率符合预期（排查环境差异导致的假阴性）
```

### 第二部分：租用 AutoDL 单卡后执行（开机即跑，缩短计费时间）

```text
Step 4. 建立零微调 Base 评测基准（eval_stage1.py）
  - 在 AutoDL 下载 Qwen/Qwen3-4B，在 Test-Seen 与 Test-Unseen 上跑未微调基座（k=1, k=3）
  → Verify:
    产出基线报表：Patch Apply Rate、Compile/Assemble Pass Rate、RPass@1 / RPass@3、
    Mean REdit（基于 unified diff 计算）与 Over-Edit Rate（编辑比 > 0.35 的占比）

Step 5. 冒烟训练 + 正式 BF16 LoRA SFT
  - 先用 smoke_test.jsonl（50 条）跑 1 epoch 确认无 OOM、模板无误、Loss 下降
  - 全量 Train 跑 3 epochs，按 Val Loss 选最优 Checkpoint，保存 LoRA adapter
  → Verify:
    1) Train/Val Loss 平滑下降，无 NaN 或严重过拟合
    2) 最优 LoRA adapter 可独立加载推理

Step 6. SFT 评测与误差分析（Stage 1 验收门禁）
  - 用同一套 `eval_stage1.py` 评测 SFT 模型（k=1, k=3）并与 Step 4 基座逐项对比
  - 导出前 30 条失败样例归因（Patch 格式错 / 编译错 / 逻辑修错 / 过度编辑）
  → Verify（Stage 1 达标门槛）:
    1) Patch Apply Rate >= 95%（显著高于 Base）
    2) Over-Edit Rate 较 Base 相对下降 >= 50%，且 Mean REdit 贴近真实学生最小修复距离
    3) Compile/Assemble Pass Rate >= 90%，RPass@1 与 RPass@3 在 Test-Seen 与 Test-Unseen 上均显著高于 Base（目标 RPass@3 >= 70%–80%）
```

---

## 4. Phase 1B 扩展预案（仅在 Step 6 达标后触发）

单文件 Phase 1A 达标后，再扩展到 **P4–P7 多文件 Verilog CPU 工程（`.zip`，43,685 候选对）**：
1. 解压相邻 `Fail → AC` 两个 `.zip`，按文件名对齐，**仅保留发生 diff 的 1–3 个 `.v` 文件**（改动涉及 > 3 个文件或总 diff > 25 行则过滤）；
2. Prompt 提供：`题目规格` + `首条失败指令 diff（@PC: $reg <= val）或 HDLCompiler 报错` + `涉及修改的目标 .v 文件全文`（其余模块仅附模块名与端口声明，控制上下文长度）；
3. 输出格式沿用 Search/Replace 块（仅增加 `FILE: xxx.v` 头标识）。
