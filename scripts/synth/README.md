# Codex CLI 数据合成流水线与 P0.0 题面规范化方法文档

> 本目录实现 `Qwen/Qwen3-4B` BF16 LoRA SFT（Verilog + MARS 最小 Diff 修复 & 不泄题教学提示）的 **Generate-First, Verify-Later** 并发合成管线。  
> 相关规划文档：[data/problem_description_plan.md](../../data/problem_description_plan.md) · [data/cleaning_plan.md](../../data/cleaning_plan.md)

---

## 1. 流水线全景与脚本职责

| 阶段 | 脚本 | 产物文件（`data/synthetic/`） | 核心目标 |
| :--- | :--- | :--- | :--- |
| **P0.0** | `p0_specs_and_taxonomy.py` + `waveform_extractor.py` | `p0_canonical_problems.jsonl` | **全量 246 题 SFT 规范化重写**（去死链图片、波形转表、缺题面重建、统一模板） |
| **P0.1** | `p0_specs_and_taxonomy.py` | `p0_bug_taxonomy.json` | 从真实小 Diff 中提炼北航 Verilog / MARS 高频错因分类表 |
| **P0.2** | `p0_tail_augment.py` | `p0_tail_ac.jsonl` | 为长尾题（样本 `<30` 对）生成多风格参考 AC |
| **P0.3** | `p0_tail_augment.py` | `p0_tail_bugs.jsonl` | 按真实错因表对参考 AC 做增量 `inject_blocks` Bug 注入，反向生成最小 Patch + CoT + 分级提示 |
| **P1** | `p1_rescue_big_diff.py` | `p1_rescued_minimal.jsonl` | 救活大 Diff（`>15` 行重写）学生错代码，输出沿原思路的最小 Patch + CoT + 提示 |
| **P2** | `p2_distill_cot_hints.py` | `p2_distilled_cot_hints.jsonl` | 联合蒸馏已有真实小 Diff 样本，产出短 CoT + `hint_l1`/`hint_l2` + DPO 负例 |
| **公共引擎** | `codex_runner.py`、`schemas.py`、`run_all.py` | — | Codex CLI 并发调用、指数退避重试、JSONL 断点续传、严格 Schema 与汇总看板 |

---

## 2. P0.0 全量题面规范化：设计动机与完整方法步骤

### 2.1 为什么全量 246 题统一改写（而不只补 78 道缺题面）
原始 `data/{verilog,mars}/problems.json` 存在四大训练隐患：
1. **残缺题面（80 题，`<60` 字）**：Verilog 47 题 + MARS 33 题缺少完整题目描述。
2. **离线死链图片严重（84 / 168 非空原题，共 111 处死链）**：Verilog 高达 **81.7%**（76/93，103 图）、MARS **10.7%**（8/75，8 图），全部为校内相对路径或内网 IP，纯文本 LLM 不可见。
3. **16 道高危 Verilog 题端口规格只画在死链图里**：如 `Verilog_字符自动机`、`Verilog_计数器`、`P1_L0_ALU` 等，正文无 Markdown 端口表，直接删图会导致规格残缺。
4. **分布割裂与格式噪音**：原题混杂 HTML 标签、```` ```none ```` 围栏、教学闲话；若仅重建缺题面题，会导致“原生题 vs 重建题”风格迥异，引入 SFT 分布偏移。

### 2.2 P0.0 数据流与处理流程图

```mermaid
flowchart TD
    A["原始题库 (246题)<br/>problems.json + testcases/*.zip + s1_normalized.jsonl"] --> B["Step 1: 四层分类<br/>Tier A(80) / B1(16) / B2(68) / C(82)"]
    B --> C["Step 2: 本地物理证据提取<br/>waveform_extractor.py"]
    C --> C1["Verilog: 去ISE头 tb.v + 端口解析<br/>+ forbidden.txt + iverilog实测真值表"]
    C --> C2["MARS: 全量测试点规模统计<br/>+ 最短1-2组真实样例"]
    C1 --> D["Step 3: 分域 Canonical Prompt + 精选 AC<br/>Codex CLI --output-schema 严格 JSON"]
    C2 --> D
    D --> E["Step 4: 5 项确定性门控校验<br/>validate_canonical_problem"]
    E -- 未通过 --> F["自动携带失败原因执行 1 次针对性修复重试"]
    F --> E
    E -- 通过/记录 --> G["Step 5: 原子追加落盘<br/>data/synthetic/p0_canonical_problems.jsonl"]
    G --> H["Step 6: 下游统一消费<br/>codex_runner.load_effective_descriptions()"]
```

### 2.3 分步方法细则

#### Step 1：按信息完整度与死链情况四层分类（`classify_problem_tier`）
- **Tier A（80 题：Verilog 47 + MARS 33）**：原始 `len(description) < 60`，全证据逆向重建。
- **Tier B1（16 题：Verilog 16）**：原题含图片死链且正文无 Markdown 表格，高优先级恢复端口表与波形/状态表。
- **Tier B2（68 题：Verilog 60 + MARS 8）**：原题含图片死链（Verilog 波形/状态图，MARS 矩阵/迷宫/公式/伪代码图），保真去图并转为纯文本表格/公式/ASCII 网格。
- **Tier C（82 题：Verilog 15 + MARS 67）**：原题为纯文本无图，保真统一模板结构并清理 HTML/杂音（MARS 43 道自带 C 语言参考代码的题目完整保留 ```` ```c ```` 逻辑）。

#### Step 2：本地确定性证据提取与波形真值表生成（`scripts/synth/waveform_extractor.py`）
所有证据均在本地零额度生成（全库 246 题仅需 **3.5 秒**）：
1. **Verilog 证据（`extract_verilog_evidence`）**：
   - **去头与端口解析**：剥离 `tb.v` 中 ~25 行 Xilinx ISE 模板注释头，解析 UUT 顶层模块名、例化绑定与位宽，并与 AC 模块头交叉校正（全库解析率 **138/138**）。
   - **硬禁令收集**：遍历该题全部测试点 zip 收集 `forbidden.txt`（准确抓出 6 道禁用 `>` / `<` 的比较器题，含缺题面的 `pid=31, 58`），同步读取 `argv.txt`、`code.txt` 及跳过 ISim 启动 banner 的 `standard.txt`。
   - **零幻觉波形表（`simulate_verilog_waveform_table`）**：解压第 1 个测试点全部文件至临时目录，优先选取模块名匹配的真实 AC 与官方 `tb.v` 拼接轻量 `$display("__WAVE__|...")` 探针（时序题在 `posedge clk` 后 `#1` 采样、组合题在输入变化后 `#1` 采样，内置 `$finish` 防死循环，`$stop→$finish` 防挂起），调用本机 `iverilog + vvp`（`-g2012` 优先，失败回退 `-g2005`）运行 ≤4s 仿真，去重静止拍后格式化为 8–12 行 Markdown 真值表（8 位字符端口自动附注 ASCII 字符）。
2. **MARS 证据（`extract_mars_evidence`）**：
   - 扫描该题全部 `.zip` 的 `input.txt` / `standard.txt`，统计测试点数、输入/输出行数、首行整数范围、整数值域、是否含负数/英文字母；
   - 按文本长度排序挑选最短的 1–2 个测试点作为真实样例素材，消除模型盲猜范围。

#### Step 3：分域参考 AC 控量与 Canonical Template Prompt
- 从 `s1_normalized.jsonl` 按代码长度分位挑选最多 3 份不同风格 AC（Verilog 优先匹配 `tb.v` 顶层模块名），按 Tier 控量喂入 Prompt（Tier A/B1 给 ≤3 份，B2 给 ≤1 份，C 给 0 份以保真降噪）。
- **Verilog Canonical Template（固定 5 节）**：`## 题目描述` → `## 模块规格`（模块名 + `信号名/方向/位宽/描述` 表格）→ `## 功能要求`（核心逻辑/时序与复位/边界条件）→ `## 输入输出示例`（时序题用实测周期级表，组合题用样例表）→ `## 提交要求`（含 `$display` 与 `forbidden.txt` 禁令）。
- **MARS Canonical Template（固定 6 节 + 1 可选节）**：`## 题目描述` → `## 输入格式` → `## 输出格式` → `## 数据范围与约定` → `## 输入输出样例`（统一 ```` ```text ````）→ `## 参考逻辑（C 语言）`（仅原题自带时保留）→ `## 提交要求`（禁 `.globl main`、不考虑延迟槽、退出 `syscall`、Compact 内存布局）。
- **元叙述隔离设计**：通过 `CANONICAL_PROBLEM_SCHEMA` 将面向学生的 `canonical_description` 与面向人工复查的 `audit_notes` 物理隔离，彻底杜绝正文中出现“根据测试材料推断”等出戏表述。

#### Step 4：5 项确定性硬门控与自动修复闭环（`validate_canonical_problem`）
每条 Codex 输出落盘前必须通过以下 5 项检查；任一项不通过则立即将具体失败原因连同上一版草稿发回 Codex 执行 **1 次针对性修复重试**：
1. **死链与残留检查**：禁止 `![`、`<img`、`/assets/cscore-image`、`10.212.`、`http://`、```` ```none ````，以及剥离代码块后的 HTML 标签（`<br/>`、`<sub>`、`<sup>`、`<p>` 等，防止误判 C 代码 `j<p`）。
2. **反视觉指代与反元叙述**：禁止 `见下图`、`如下图所示`、`以波形图所示为准` 及 `测试材料`、`参考代码显示`、`据推定`、`无法从材料中确认` 等短语。
3. **模板结构完整性**：逐项核对分域必需的 `##` 章节标题及 Verilog Markdown 表格存在性。
4. **Verilog 物理事实交叉校验**：`top_module_name` 与 `tb.v` 一致；`tb.v` 全部端口名同时出现在 JSON `ports` 与正文中；`forbidden.txt` 全部禁用符出现在正文中；禁止正文泄露 `endmodule` / `always @(...) begin`。
5. **MARS 保真与防泄题**：原题含 C 参考代码时核对 ```` ```c ```` 保留情况；剥离退出 `syscall` 后禁止正文出现 MIPS 指令泄露。

#### Step 5：落盘契约与下游接入
- 产物按 JSONL 原子追加写入 `data/synthetic/p0_canonical_problems.jsonl`，每条记录包含 `job_id`、`problem_id`、`domain`、`tier`、`title_cn`、`canonical_description`、`top_module_name`、`ports`、`forbidden_tokens`、`has_waveform_table`、`confidence`、`audit_notes`、`sim_table_used`、`gate_ok`、`gate_issues`、`repaired_once` 及 `_codex_meta`。
- 下游所有阶段（P0.2 / P0.3 / P1 / P2）统一调用 `codex_runner.load_effective_descriptions()`，自动优先加载 `p0_canonical_problems.jsonl` 中的 `# {title_cn}\n\n{canonical_description}`（不再拼接额外后缀），实现全库 246 题零分布差消费。

---

## 3. P0.0 实际产出验收记录（2026-12-02）

- **总完成数**：**246 / 246（100.0%）**（Verilog `138/138` + MARS `108/108`，无重复、无遗漏）。
- **门控通过率**：**246 / 246（100.0%）**（245 题一次通过，1 题自动修复重试通过）。
- **物理真值表覆盖**：Verilog `127 / 138` 题成功使用本地 `iverilog` 实测真值表（占 132 道有 AC 题的 **96.2%**），全库 `171 / 246` 题含 Markdown 时序/样例表。
- **置信度分布**：`high = 191`，`medium = 53`，`low = 2`。
  - 需人工复查关注的 2 道 `low` 置信度题（均为原题面完全为空的 Tier A 题）：
    1. `mars_261`（`P2_L10_full2`，0 AC）：仅有 `n=2` 测试点，无法唯一确认 `n≥3` 的排列枚举顺序（已暂按逆字典序书写并记入 `audit_notes`）。
    2. `mars_395`（`P2_L0_dfs`，2 AC）：历史学生 AC 与现存测试点样例 2 对边权 `0` 是否连通存在冲突（正文以官方测试点 `standard.txt` 为准并记入 `audit_notes`）。
- **已知局限（待后续迭代优化）**：
  - `waveform_extractor.py` 当前仅对第 1 个测试点 `.zip` 跑本地 `iverilog` 探针仿真并截取前 12 行（全库 114/138 道 Verilog 题有多个测试点）。当不同操作码/边界场景拆分在多个测试点时（如 `P1_L6_ALU` 的 `ALUOp=4..7` 在第 2、3 个 zip），实测表仅覆盖第 1 个测试点。后续应升级为**全测试点仿真 + 覆盖导向抽样**：组合逻辑按控制/选择信号取值全覆盖分层采样；时序逻辑跨测试点抓取正常触发、复位/清零与异常分支等典型连续窗口。

---

## 4. 常用复查与运行命令

```bash
# 1) 本地证据提取与 iverilog 真值表自测（纯本地，0 额度，~3.5s）
python3 scripts/synth/waveform_extractor.py --self-test
python3 scripts/synth/waveform_extractor.py --preview verilog_25

# 2) 查看全阶段合成产物汇总看板
python3 -c "from scripts.synth.run_all import print_summary; print_summary()"

# 3) 抽查单道已生成的规范题面
python3 -c '
import json
rows = {r["job_id"]: r for r in map(json.loads, open("data/synthetic/p0_canonical_problems.jsonl"))}
r = rows["verilog_6"]
print(r["canonical_description"])
print("\n[audit_notes]:", r["audit_notes"])
'

# 4) P0.0 单独跑冒烟或断点续传（默认单次超时 120s 防代理卡死）
python3 scripts/synth/p0_specs_and_taxonomy.py --only spec --smoke --workers 4 --timeout 120
python3 scripts/synth/p0_specs_and_taxonomy.py --only spec --workers 6 --timeout 120

# 5) 启动后续阶段 P0.1 -> P0.2 -> P0.3 -> P1 -> P2 全量批跑
python3 scripts/synth/run_all.py --stages p0_tax,p0_ac,p0_bug,p1,p2 --workers 6
```
