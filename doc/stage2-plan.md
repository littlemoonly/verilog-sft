# Stage 2 计划：本地可执行回放验证（Verilog 优先）

> **目标**：构建轻量、可复用的本地 **Execute Pipeline**，对 Stage 1 清洗后的 Verilog `Fail → AC` 候选对执行双端真值回放（`exec(ac) == PASS` 且 `exec(fail) == FAIL`），完成 CE 报错同源回填、失联测试点重验证与垃圾/作弊过滤，产出高质量 `data/cleaned/cache/s2_exec_verified.jsonl`。
>
> **范围约束**：
> - 本期仅实现 **Verilog（Phase 1A 单文件，103 道规范题 / 500 个官方测试点）**；MARS 执行封装后续按同一接口补齐。
> - **长尾题种子池校验（原计划第 6 项）本期暂不执行**，但评测核心模块 `scripts/exec/verilog_judge.py` 按无状态可复用接口设计，后续下载种子及 Stage 2.5 / Stage 4 / 最终 SFT 评测可直接调用。
> - 代码严格归属 **Execute Pipeline**（`scripts/exec/` 与 `scripts/stage2_verify.py`），**不混入** `scripts/synth/` 或 `data/synthetic/`。
> - **先跑 10% 分层冒烟测试**，完成仿真器一致性审计与异常核查后，再执行全量。

---

## 0. 执行前关键实测发现（Pre-Flight Findings）

在制定本计划前，已直接扫描 `data/verilog/problems.json`、`data/verilog/testcases/` 与 `data/cleaned/cache/s1_normalized.jsonl`，发现 4 项必须提前处理的真实情况：

1. **`s1_normalized.jsonl` 文件截断告警（必须先修复）**：
   - `s1_audit.md`（`2026-12-02 19:30`）记录 Stage 1 保留了 `39,620` 条（Verilog `27,425` + MARS `12,195`），但当前磁盘上的 `data/cleaned/cache/s1_normalized.jsonl`（修改于 `12-03 10:28`）仅剩 `357` 行（全部为 `pid=2`）。
   - **前置动作**：运行 Stage 2 冒烟前，须先重跑 `python3 scripts/stage1_clean.py` 恢复完整的 `39,620` 条记录并确认行数守恒。
2. **隐性语法禁令不止 `forbidden.txt`，还包括 `judge_parameter.universal.match_regexes`**：
   - 扫描 103 道规范 Verilog 题（500 个测试点）发现：有 **4 题 / 9 个测试点**在 `judge_parameter.universal` 中配置了 `match_regexes` + `suggestions`（`pid=33` 禁 `for`、`pid=397` 禁 `*`/`%`、`pid=326` 与 `pid=202` 禁 `<`/`>`），仅 `pid=202` 同时带 `forbidden.txt`。
   - 原始数据中有 `115` 条 `CONSTRAINT`（`tc_result=5`）样本，Stage 2 评测前必须统一先检 `match_regexes` 与 `forbidden.txt`，否则这些合法失败会被误判为“FAIL 本地跑过了”。
3. **测试点 `tb.v` 的 `$finish` 与 `` `timescale `` 分布**：
   - 590 个测试点中，`321` 个（`54.4%`）不含 `$finish`/`$stop`（带 `always #50 Clk=~Clk;` 无限时钟）；
   - 500 个规范测试点的 `simulating_time` 单位均为 `ns`（最大 `253,520ns`），但 `tb.v` 中存在 `1` 个 `1ps/1ps`（`pid=1065`）和 `3` 个未写 `` `timescale `` 的文件，因此定时停止辅助模块必须自带 `` `timescale 1ns / 1ps ``。
   - `standard.txt` 在 133 个测试点含 Xilinx ISim Banner，实测所有 500 个测试点的 `output_regex` 在 Banner 区命中数为 `0`、在正文区均有匹配，直接按 `output_regex` 提取并归一化空白即可准确比对。
4. **已提前命中首个 ISim vs `iverilog` 方言差异**：
   - 实测 `pid=2` 首条真实 AC 代码采用混合写法 `module adder(..., output [3:0] Sum); reg [3:0] Sum;`，Xilinx ISim 放行，而 `iverilog` 全方言（`-g2001/-g2005/-g2012`）均报 `'Sum' has already been declared in this scope.`。这进一步说明先跑 10% 冒烟做仿真器一致性审计非常必要。

---

## 1. 关键设计决策（回应 【REVIEW】 与 【ASK】）

### 1.1 【REVIEW】学生提交的 `code.txt` 是否直接忽略？
- **结论：直接忽略，永远以官方测试点 `.zip` 内的 `code.txt`（及 `code_*.txt`）为唯一真值。**
- **事实依据**：
  - 当前 Phase 1A（`data/verilog/pairs.jsonl`）全部 `55,198` 份提交均为单文件 `.v`，根本不含 `.zip` 或 `code.txt`；
  - 规范题库中有 `283` 个测试点自带 `code.txt`/`code_*.txt`（`242` 个由 `tb.v` 通过 `$readmem` 读取，`41` 个通过 `$fopen` 读取），属于官方输入激励/ROM/IM 数据；
  - 为兼容未来 Phase 1B 多文件 CPU `.zip`，评测封装采用**只读测试点目录 + 学生 `.v` 白名单隔离**机制：学生侧只读取 `.v`/`.vh`（且排除同名 `tb.v`），运行 `vvp` 时 `cwd` 切至官方只读测试点解压目录，天然杜绝学生自带 `code.txt` 污染或覆盖评测数据。

### 1.2 【ASK】单测点 `5s` 超时从何而来？`$finish` 与超时机制如何协同？
这两者分别管辖**虚拟仿真时间**与**真实墙钟时间**，缺一不可：

1. **虚拟仿真时间与 `$finish` 机制**：
   - Verilog 仿真器内部维护离散事件队列和虚拟时钟。若 `tb.v` 含无限时钟翻转（如 `always #50 Clk = ~Clk;`）且无 `$finish`，事件队列永远不空。
   - 线上 Xilinx ISim 通过命令 `run <simulating_time>`（来自 `judge_parameter.universal.simulating_time`，如 `1000ns`）在指定虚拟时刻停机；`iverilog/vvp` 无等价命令行参数，因此通过注入极简独立顶层模块 `_stop.v` 模拟：
     ```verilog
     `timescale 1ns / 1ps
     module __sim_stop__;
         initial begin #<sim_ns>; #0; $finish(0); end
     endmodule
     ```
   - 编译命令通过双顶层 `-s <top_module> -s __sim_stop__` 同时实例化官方 `tb` 与停机模块：
     - 独立 `` `timescale 1ns / 1ps `` 保证 `#<sim_ns>` 严格等于 `sim_ns` 纳秒，不受 `tb.v` 自身 timescale（如 `1ps/1ps` 或缺失）影响；
     - `#0;` 将停机排入该时刻的 inactive 事件区，避免抢在同拍 `$display` 之前退出；
     - `$finish(0)` 静默退出，不向 stdout 打印额外的 `$finish called at ...` 杂讯。
2. **墙钟超时 `5s` 的来源与必要性**：
   - **来源**：工程经验阈值（非 OJ 原值；线上 `judge_parameter.universal.timeout` 为 `90s`，是考虑重型 ISim 启动与在线并发排队）。本地 `vvp` 跑完 `1000ns–253520ns` 通常仅需 `5–80ms`，`5s` 相比最长正常测点仍有 >50 倍安全余量。
   - **为什么有了 `$finish` 仍需 `5s` 墙钟超时**：当学生代码存在**零延迟组合环路**（如 `assign a = ~a;`、`always @(*) x = x + 1;`）或 `while(1)` 死循环时，仿真器虚拟时间会**永久卡在当前时刻（如 `t=0ns`）无法推进**，永远到达不了 `#<sim_ns>`，`$finish` 根本不会触发。此时必须由 `subprocess.run(..., timeout=5)` 从操作系统层强杀进程并判为 `TLE`，同时避免单批死循环把全量任务拖死。

### 1.3 【REVIEW】`ac_code` 意外 FAIL 与 `fail_code` 意外 PASS 的记录与审计策略
原则：**不散落碎片日志，只维护 1 份结构化汇总（`s2_audit.{json,md}`）+ 1 份紧凑异常明细（`s2_anomalies.jsonl`）**。

- **1）汇总层（复用现有 `scripts/audit_utils.py` 的 `StageAudit`）**：
  - `ac_code` 失败按细粒度归入 `drop_reason`：`ac_fail_ce` / `ac_fail_wa` / `ac_fail_tle` / `ac_fail_constraint` / `ac_fail_re`；
  - `fail_code` 全过归入 `drop_reason`：`fail_passed_all_tcs`；
  - 每类剔除原因自动做蓄水池均匀抽样（`sample_size=8`）渲染进 `s2_audit.md`；
  - 在 `extras` 中输出两张核心诊断表：
    - `ac_fail_diagnostics`：按 `(error_signature, problem_id)` 聚合 Top 20（如重定义报错、未声明标识符、端口不匹配、输出差 1 拍、含 `x/z` 等），直接服务仿真器一致性决策；
    - `fail_passed_breakdown`：按 `orig_error_type`（`WA/CE/TLE/CONSTRAINT/PARSE/RE`）× `is_missing_orig_tc` × Top 15 `problem_id` 交叉统计，快速识别是“判题封装过松”还是“旧测试点变迁导致不可复现”。
- **2）明细层（单一只写异常样本的 `data/cleaned/audit/s2_anomalies.jsonl`）**：
  - 正常通过样本不写入，仅 `ac_failed` 和 `fail_passed` 逐行追加；
  - 每行仅存轻量化可复盘字段（不重复拷贝整份源码，通过 `fail_file`/`ac_file` 指针可随时回查原文）：
    ```json
    {
      "anomaly_type": "ac_failed | fail_passed",
      "pair_id": "verilog_2_110_120",
      "problem_id": 2,
      "raw_problem_id": 2,
      "orig_error_type": "WA",
      "orig_fail_tc_id": 3,
      "orig_tc_in_current": true,
      "ac_submitted_at": "2017-09-05T15:58:53+08:00",
      "local_result": "CE",
      "failed_tc_id": 3,
      "error_sig": "already_declared_in_scope",
      "local_detail": "solution.v:2: error: 'Sum' has already been declared in this scope.",
      "orig_fail_comment": "...",
      "fail_file": "files/2/120.v",
      "ac_file": "files/2/131.v"
    }
    ```

### 1.4 【REVIEW】Verilog CE 报错（回填 `fail_comment`）提纯与截断规范
- **截断与提纯的原因**：
  1. `iverilog` 在遇到 1 个语法错（漏分号/漏 `end`）后常产生数十行级联错误，且开启 `-Wall` 时 stderr 头部可能被大量无害 `warning:` 占满——若直接硬截前 10 行，极易把真正的 `error:` 截丢；
  2. 保持与 Stage 1 全库反馈长度同分布（`<= 10 行` 且 `<= 800 字符`），防止刷屏报错浪费 4K 上下文预算并干扰模型聚焦首个根因。
- **处理流水线（先提纯、再规范路径、后截断、留审计）**：
  1. **路径规范化**：将临时目录前缀剥离为 `solution.v` / `tb.v`（隐藏内部 `_stop.v`）；
  2. **去噪提纯（仅在编译失败 `rc != 0` 时）**：
     - 丢弃 `warning:` 行（及仅属于 warning 的延续行）；
     - 丢弃无信息汇总尾行（如 `N error(s) during elaboration.`、`I give up.` 之前的重复空行）；
     - 保留 `error:`、`syntax error`、及其紧随的定位说明行（如 `     : It was declared here as a net.`）；若过滤后为空则回退原始 stderr；
  3. **确定性截断**：按最多 `10` 行、最多 `800` 字符截断；触发截断时末尾追加 `... (truncated)`，并在 `s2_audit` 记录 `ce_truncated` 计数与前后抽样（便于人工确认截断未丢失首处根因）。

### 1.5 【REVIEW】WA 标准反馈格式来源与 `error_type` 统一汇报
- **格式来源**：直接提取自 `data/verilog/pairs.jsonl` 中北航计组 OJ 线上真实 `fail_comment` 分布（`20,415` 条 WA 中 `19,160` 条即 `93.9%` 使用该模板），目的在于保证**本地回放生成的反馈与线上保留反馈 100% 同分布**，避免 SFT 模型面对两种割裂的反馈格式。
- **完整 4 种 WA 同源对齐模板**（按线上实际频次覆盖全部边界）：
  1. 0 条有效输出：`We got no valid output.`（线上 835+ 条）
  2. 第 `k` 条值不匹配（1-indexed）：`Wrong answer:We got '<actual>' when we expected '<expected>'. Total valid output(s): <N>.`（线上 19,160 条，`<N>` 为实际提取到的总有效输出条数）
  3. 前缀全匹配但输出偏少：`Wrong answer:We got '' when we expected '<expected>'. Your outputs are fewer than the standard answer. Total valid output(s): <N>.`（线上 167 条）
  4. 前缀全匹配但输出偏多：`Your outputs are more than the standard answer. Total valid output(s): <N>.`（线上 33 条）
- **`error_type` 一等汇报**：所有报告、日志与输出 JSONL 均直接以语义化的 **`error_type`**（`WA` / `CE` / `TLE` / `RE` / `CONSTRAINT` / `PARSE`）汇报，并同步维护数字码 `fail_tc_result`（`1/6/4/2/5/7`）以保持与下游兼容。

---

## 2. 模块与目录设计（Execute Pipeline，极简无冗余）

仅新增 **2 个核心文件**，完全独立于 `scripts/synth/`：

```text
scripts/
├── exec/
│   ├── __init__.py
│   └── verilog_judge.py          # 独立可复用的 Verilog 评测引擎（Stage 2 / 2.5 / 4 / eval 共用）
└── stage2_verify.py              # Stage 2 批处理与审计入口（支持冒烟/全量、多进程并行）
```

产物与日志仅保留最小必要集合：
- **10% 冒烟产物**（不覆盖正式 cache）：
  - `data/cleaned/audit/s2_smoke_audit.{json,md}`
  - `data/cleaned/audit/s2_smoke_anomalies.jsonl`
- **全量产物**：
  - `data/cleaned/cache/s2_exec_verified.jsonl`
  - `data/cleaned/audit/s2_audit.{json,md}`（并自动刷新 `data/cleaned/cleaning_report.{json,md}`）
  - `data/cleaned/audit/s2_anomalies.jsonl`

---

## 3. 核心实现流程

### 3.1 测试点预加载缓存（`TestcaseCache`，单次解压 + 并发零拷贝）
启动时针对 `problem_dedup_map.json` 归并后的 103 道规范 Verilog 题（500 个测试点）一次性构建内存索引与只读临时解压目录 `tc_root/<pid>/<tc_id>/`：
- 解析 `judge_parameter`（兼容 JSON 字符串与 dict），读取 `universal` 下的：`top_module`、`simulating_time`（解析为 `sim_ns: int`）、`output_regex`（预编译正则）、`match_regexes`、`suggestions`；
- 解压测试点 `.zip` 全部文件（排除 `__MACOSX/`）至 `tc_root/<pid>/<tc_id>/`；
- 若 zip 内含 `forbidden.txt`，解析禁用字符列表作为约束补充；
- 预处理 `standard.txt`：统一 `\r\n -> \n`，用 `output_regex` 执行 `findall` 并对每条输出做空白归一化（`re.sub(r"\s+", " ", s.strip())`），缓存为 `expected_outputs: list[str]`；
- 从 `tb.v`（去注释后）解析所例化的 UUT 模块名 `uut_module`（用于第 3.4 节垃圾文件过滤）；
- 进程退出时自动清理临时 `tc_root`。

### 3.2 单测试点判定逻辑（`judge_single_tc(code, tc)`）
严格按以下顺序执行，与线上 OJ 判题语义对齐：
1. **语法禁令预检（`CONSTRAINT`, code=5）**：
   - 仅当测试点存在 `match_regexes` 或 `forbidden.txt` 时执行；
   - **关键细节（已基于全部 4 道约束题 1,119 对实证实测确认）**：原题面明确提示评测机对源码字符直接匹配（如 `pid=397` 写明「评测时会检查文件是否出现了 `*` 和 `%`」，`pid=202/326` 写明禁用 `<`/`>` 含 `<=`）；实测 4 题全部 `1,119` 份 AC 代码中，全文匹配与去注释匹配的命中数完全一致（`0/25`、`1/261`、`0/146`、`0/687`，零额外误杀 AC），而全文匹配可 `115/115`（`100%`）忠实复现线上 `CONSTRAINT` 失败（其中因注释含禁用符导致的纯注释修改，后续在 Stage 3 去注释零语义改动门控中自然过滤）。因此统一对源码全文匹配 `match_regexes` / `forbidden.txt`，命中即返回 `CONSTRAINT` 及对应 `suggestion`。
2. **编译（`CE`, code=6）**：
   - 在轻量独立临时目录写入 `solution.v` 与 `_stop.v`（含 `` `timescale 1ns / 1ps ``、`#<sim_ns>; #0; $finish(0);`）；
   - 执行：
     ```bash
     iverilog -g2005 -Wall -s <top_module> -s __sim_stop__ -o <tmp>/sim.out <tmp>/solution.v <tc_dir>/tb.v <tmp>/_stop.v
     ```
   - 设编译超时 `10s`；若 `returncode != 0`，按第 1.4 节提纯、路径归一化并截断 stderr，返回 `CE`（记录 `ce_truncated` 标记）。
3. **仿真（`TLE` code=4 / `RE` code=2）**：
   - 执行 `vvp <tmp>/sim.out`，设置 **`cwd=<tc_dir>`**（直接支持 `$readmem`/`$fopen` 相对路径读取官方 `code.txt` 等文件）与 **墙钟超时 `5s`**；
   - 超时 → 返回 `TLE`（`Time limit exceeded.`）；非零退出码 → 返回 `RE`（`Runtime error.`）。
4. **输出比对（`PASS` code=0 / `WA` code=1）**：
   - 对 `vvp` stdout 统一 `\r\n -> \n`，用预编译 `output_regex` 执行 `findall`，并对每条匹配做空白归一化得到 `actual_outputs`；
   - 逐项比对 `actual_outputs` 与 `expected_outputs`：完全一致返回 `PASS`，否则按第 1.5 节 4 种 OJ 同源模板生成 `comment` 并返回 `WA`。

> **注**：对外同时提供 `judge_all_tcs(code, problem_tcs, priority_tc_id=None, stop_on_first_fail=True)` 接口，便于所有下游阶段一键复用。

### 3.3 历史接口迁移预处理（仅限 `pid == 24`）
- 仅在 `problem_id == 24`（`P1_L0_表达式状态机`）且代码存在 `module string` 时触发；
- 使用词法扫描器（跳过 `"..."` 字符串、`//...` 行注释与 `/*...*/` 块注释）：
  - 若 `fail_code` 与 `ac_code` 均定义 `module string`，双端同步将 `\bmodule\s+string\b` 替换为 `module expr`；
  - 检查去注释/去字符串后的代码区：若除模块声明外仍残留独立标识符 `\bstring\b`（极少数内部信号或例化引用），直接剔除（`drop_reason = "pid24_residual_string_ref"`），不强行做不完整改名；
  - 在 `s2_meta` 中记录 `module_renamed: "string->expr"`。

### 3.4 领域垃圾文件与作弊过滤（执行前后结合，高精度防误杀）
1. **误交 Testbench / 网表过滤**（在仿真前执行，省算力）：
   - 提取 `ac_code` 去注释后的全部 `module <name>` 声明；
   - 若不包含 `uut_module`（官方 `tb.v` 所例化模块名），或包含 `$dumpfile`/`$dumpvars`/`$finish`/`$stop` 激励语句且缺少 `uut_module`，剔除（`drop_reason = "garbage_tb_or_missing_uut"`）。
2. **极短空壳与明显打表特判过滤**（保守规则，冒烟期审计确认 0 误杀）：
   - 有效代码行（去注释/空行）`< 3` 行，或无任何驱动逻辑（`assign` / `always` / 子模块例化）→ 剔除（`drop_reason = "trivial_empty_shell"`）；
   - 打表特判初筛：检测 `ac_code` 相比 `fail_code` 是否新增大量仅匹配大位宽（`>= 8bit`）特定常量的硬编码输出分支（例如新增 `>= 3` 条 `if (in == <large_const>) out = <const>;` 且无通用运算），先在 10% 冒烟期作为审计标签抽检人工复核，确认精准后再决定硬剔除。

### 3.5 双端状态核验与同源回填规则
对每条通过预处理与垃圾初筛的样本：
1. **核验 `ac_code`（必须全量 PASS）**：
   - 遍历当前规范题目的全部官方测试点（若原 `fail_testcase_id` 仍在当前测试点中则排首位优先测，加速剪枝）；
   - 任一测试点未 PASS → 剔除（记 `ac_fail_<type>`），写 `s2_anomalies.jsonl`。
2. **核验 `fail_code`（必须复现 FAIL）**：
   - 遍历当前规范题目的全部官方测试点（同样原 `fail_testcase_id` 优先）；
   - **命中首个 FAIL（CE / WA / TLE / RE / CONSTRAINT）即停止并判定有效**；
   - 若全量测试点均 PASS → 剔除（记 `fail_passed_all_tcs`），写 `s2_anomalies.jsonl`。
3. **报错与反馈同源回填**：
   - **情况 A（原 `error_type == "CE"`）**：
     - 要求本地复现结果也为 `CE`（若本地未复现 CE，如变成 WA 或 PASS，按 `ce_not_reproduced_as_ce` 剔除并记入异常审计，绝不回退旧报错）；
     - 用本地提纯截断后的 `iverilog` 报错回填 `fail_comment`，同步 `fail_testcase_id` 为命中测点。
   - **情况 B（失联测试点重验证：`fail_testcase_id not in current_tcs`）**：
     - **一律抛弃旧测试点的 `fail_comment`**，使用本地回放命中的首个当前测试点完整覆写 `fail_testcase_id`、`fail_tc_result`、`error_type`、`fail_comment`，并标记 `s2_meta.replayed_on_new_tc = true`。
   - **情况 C（非 CE 且原 `fail_testcase_id in current_tcs`）**：
     - 若本地命中的就是原 `fail_testcase_id` 且 `error_type` 一致：保留 Stage 1 清洗后的原 `fail_comment`（含教学提示如 `Possible reason:`）；
     - 若本地是在**其他当前测试点**才复现失败，或本地失败类型与线上不一致（如线上 `PARSE` 本地实为 `CE`）：用本次本地命中的测试点信息覆写 `fail_testcase_id`、`fail_tc_result`、`error_type`、`fail_comment`，保证“反馈与实际失败点 100% 一致”，并在 `s2_meta` 中记录 `feedback_overwritten: true`。

---

## 4. 两阶段执行与验收门控

### Phase A：10% 分层冒烟测试 & 仿真器一致性审计（优先执行）
- **抽样策略**：固定随机种子 `seed=42`，按 `problem_id` 分层抽取 `10%`（约 `2,740` 条，每道题至少抽 `1` 条，确保覆盖全部 102 道有提交题、`pid=24`、`match_regexes` 约束题与失联测试点题）。
- **并发配置**：`ProcessPoolExecutor`（默认 `workers = min(8, os.cpu_count())`），预计耗时 `30–60s`。
- **冒烟核心验收项（决定是否修正封装）**：
  1. **AC 复现率**：统计 `ac_pass_rate = ac_passed / entered`（目标 `>= 90%`）；
  2. **仿真器一致性归因**：查看 `s2_smoke_audit.md` 中的 `ac_fail_diagnostics` Top 20：
     - 若发现**评测封装缺陷**（如空白比对、`$finish` 竞态、路径/正则问题）→ 立即修复封装并重跑冒烟；
     - 若发现**标准方言可兼容项**（如 SystemVerilog 语法需 `-g2012`）→ 评估后统一调整参数；
     - 若发现**ISim 非标准方言**（如 `output [3:0] Sum; reg [3:0] Sum;`）→ 核对其占比：若占比低（`< 5%`）直接作为非标准语法自然过滤（避免教模型写非标准 Verilog）；若占比偏高（`> 10%`）再讨论是否做双端规范化预处理。
  3. **`fail_passed_all_tcs` 审计**：核查 `fail_passed_breakdown`，确认无整题级漏判（如 `CONSTRAINT` 全漏或 `output_regex` 过松）；
  4. **CE 回填与失联测试点抽检**：人工扫读 `s2_smoke_audit.md` 中 `ce_backfilled`、`ce_truncated`、`replayed_on_new_tc`、`pid24_renamed` 各 5 条抽样，确认报错干净、无临时路径残留、无截断丢根因。

### Phase B：全量 Verilog 执行与验收门控
冒烟全部达标后，执行全量 `27,425` 条 Verilog 样本（预计耗时 `5–12 min`），输出 `s2_exec_verified.jsonl` 及 `s2_audit.{json,md}`、`s2_anomalies.jsonl`，并自动执行以下 **6 项硬断言**：
1. 漏斗计数守恒：`entered == kept + dropped`；
2. 保留样本 `100%` 满足 `ac_pass == True` 且 `fail_reproduced == True`；
3. 保留样本 `100%` 的 `fail_testcase_id` 属于当前规范题目的官方测试点集合；
4. 保留样本 `100%` 的 `fail_comment` 非空，且 `0` 临时路径（`/var/folders/`、`/tmp/`、`/opt/`）残留；
5. `error_type` 与 `fail_tc_result` 映射 `100%` 一致（`WA/CE/TLE/RE/CONSTRAINT/PARSE`）；
6. `pid == 24` 保留样本中 `0` 条残留 `module string`。

---

## 5. 输出 Schema 增量约定（`s2_exec_verified.jsonl`）

保留 Stage 1 全部字段，仅同步更新/追加必要字段：
- **更新字段**：`fail_testcase_id`、`fail_tc_result`、`error_type`、`fail_comment`（以及 `pid=24` 改名后的 `fail_code`、`ac_code`）；
- **新增字段 `s2_meta`**：
  ```json
  {
    "verified_tcs": 5,
    "local_fail_tc_id": 120,
    "local_fail_error_type": "WA",
    "replayed_on_new_tc": false,
    "feedback_overwritten": false,
    "ce_backfilled": false,
    "ce_truncated": false,
    "module_renamed": null
  }
  ```
