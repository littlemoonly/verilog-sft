# 项目规范

## 代码注释规范
- 本仓库中所有代码注释（包括行内注释、块注释以及模块/函数/类的文档字符串 docstring）均须使用**中文**编写。
- 注释应清晰、简洁，重点说明设计意图、关键边界条件及数据处理逻辑。

## 文档与回复写作规范
- **适用范围**：所有给用户的回复，以及仓库内编写或修改的 Markdown 文档。
- **使用自然、直白的人类语言**：清楚说明“做了什么、怎么做、为什么这么做”，避免生硬黑话、过度缩写或中英混杂的造词（例如用“自动过滤规则”而非“确定性 Code Evaluators 硬门控”，用“保存到”而非“落盘”，用“自动化测试”而非“回归单测”，用“避免误删”而非“防误杀”，用“整理出的参考样本”而非“沉淀的金标”）。
- **准确且简洁**：保留必要的技术细节（文件路径、参数、阈值、字段名等），首次出现较抽象的概念时用一两句话点明其含义，但不要反复铺垫或写得过于啰嗦。

## LLM / Codex 调用轨迹记录规范
- **适用范围**：本仓库中凡调用 `codex exec` 或任意外部模型 API（OpenAI / Gemini / Anthropic / 自建推理服务等）的脚本，均须完整、有条理地落盘交互轨迹，禁止静默丢弃输入 `prompt` 与原始返回。
- **统一目录结构**（位于 `logs/llm_traces/`，已被 `.gitignore` 忽略，禁止在根目录或 `data/` 下散落零碎日志）：
  ```text
  logs/llm_traces/
  ├── index.jsonl                         # 全局运行索引：每次运行追加 1 行元信息（run_id/时间/阶段/模型/状态/路径）
  └── <YYYYMMDD>/
      └── <HHMMSS>_<stage>_<provider>/    # 按日期 + 阶段 + 提供方分组（如 110500_p0_tail_ac_codex）
          ├── summary.md                  # 人类可读简明说明（用途、命令与参数、成功/失败统计、耗时、Token 用量）
          ├── traces.jsonl                # 完整调用轨迹（JSONL 逐行追加，禁止每条请求单独建文件导致目录杂乱）
          └── errors.jsonl                # 失败或异常调用记录（无错可为空/不生成，便于快速定位）
  ```
- **单条轨迹必备字段**（`traces.jsonl`）：`ts`、`trace_id`、`job_id`/`tag`、`provider`、`model`、`params`（如 `effort`/`temperature`）、`prompt`、`raw_response`（`codex exec` 须启用 `--json` 记录完整事件流，API 保留原始响应体）、`parsed_output`、`usage`、`elapsed_sec`、`attempt`、`status`、`error`。
- **隔离与安全**：
  - 调用 `codex exec` 时继续保留 `--ephemeral`，避免污染用户全局 `~/.codex/sessions/`，轨迹统一收口在项目 `logs/llm_traces/`；
  - 写入轨迹前必须剔除任何 API Key、`Authorization` Header、Cookie 等敏感凭据。


## 数据清洗脚本编写规范
- **只做核心功能，不生成 Markdown 报告**：本仓库后续所有数据清洗与处理脚本只负责数据处理和结构化输出（如 JSONL 数据、JSON 统计文件或终端摘要），不要在清洗脚本里拼接或生成 `.md` 报告。