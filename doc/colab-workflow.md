# 本地与 Google Colab A100 实验工作流

本文档记录从本地准备代码与数据、等待分配 GPU、通过 Google Colab MCP 远程执行实验到回收结果与释放算力的标准操作流程。

---

## 整体流程

```text
1. 本地改代码 / 调提示词 / 打包数据  ──▶  git push 到 GitHub
2. 本地运行 scripts/watch_colab_gpu.py  ──▶  抢到 A100 后自动保活并弹窗通知
3. 通过 Google Colab MCP 连接该运行时   ──▶  远端 git pull 拉代码 + HTTP 上传数据包
4. 在远端以独立后台进程运行实验脚本     ──▶  随时查看日志与显卡占用，支持 --resume 断点续跑
5. 拉回 runs/、registry/ 与权重存档     ──▶  删除远端运行时，停止扣费
```

> 如果更习惯浏览器操作，也可以直接打开 [colab/verilog_clean_v1_baseline.ipynb](../colab/verilog_clean_v1_baseline.ipynb)，通过 Google Drive 存放数据包与实验结果。两条路径底层调用的都是同一套实验脚本。

---

## 一、使用脚本等待并锁定 GPU

Google Colab 高配卡（尤其是 A100）经常无余量，可先在本地启动轮询脚本，等抢到卡后再开始远程操作：

```bash
# 默认按 A100(高内存) -> A100(标准) -> L4(标准) 优先级每 30 秒尝试申请一次
# 申请成功后会自动保留该运行时，并发出 macOS 系统通知与提示音
python3 scripts/watch_colab_gpu.py

# 只抢 A100（推荐用于正式 SFT 与全量推理，满足配置里的 >=35GB 显存要求）
python3 scripts/watch_colab_gpu.py --gpus A100:SHAPE_HIGHMEM A100:SHAPE_STANDARD

# 仅探测当前有没有卡，抢到后立刻释放（不占卡）
python3 scripts/watch_colab_gpu.py --once --release
```

- **认证来源**：脚本自动读取本机 `~/.config/colab-cli/colab_token.py` 中的 OAuth 凭据访问 `https://colaboratory.googleapis.com`，令牌过期时自动刷新。
- **防重复开卡**：每轮探测前会先检查账号下是否已有匹配的目标 GPU 运行时，若已存在则直接通知并退出。

---

## 二、连接远端与同步代码、数据资产

### 1. 通过 Google Colab MCP 操作远端环境
本地助手通过已接入的 **Colab MCP 服务**直接管理远端运行时，无需打开浏览器：
- `list_runtimes` / `create_runtime` / `delete_runtime`：查看、申请或释放 GPU 运行时；
- `create_session` / `execute_code`：在远端 Jupyter 内核中执行 Python 或 Shell 命令；
- `get_runtime`：获取运行时的代理地址 `connectionInfo.url` 与临时访问令牌 `X-Colab-Runtime-Proxy-Token`（约 1 小时有效，用于高速传输文件）。

### 2. 代码同步（走 GitHub 仓库）
- **本地**：修改脚本、提示词（`prompts/*.yaml`）或实验配置（`configs/exp/*.yaml`）后，执行 `git push` 推送到 GitHub。
- **远端**：在 `/content/verilog-sft` 中执行 `git clone`（首次）或 `git pull --ff-only`（后续更新）；`LLaMA-Factory` 版本由 `configs/base_qwen3_4b_a100.yaml` 中的提交哈希锁定，避免上游变动影响复现。

### 3. 数据资产准备与传输
本地需要准备两个压缩包（均已被 `.gitignore` 忽略，不提交到 GitHub）：

| 数据包 | 本地生成命令 | 何时需要重新打包 |
| :--- | :--- | :--- |
| `data/cleaned/v2_clean_v1.zip` | `python3 scripts/v2_step5_pack_v1.py --prompt-file prompts/verilog_repair_v2.yaml` 后压缩 `v2_clean_v1/` | 清洗数据变化，或**确定用于 SFT 训练的提示词**有变化时 |
| `data/cleaned/eval_assets.zip` | `python3 scripts/pack_eval_assets.py` | 评测集涉及的题目或官方测试点有增删时（通常只需打一次） |

**传输方式**：
- **Colab MCP 路径（无 Google Drive）**：通过 `get_runtime` 拿到的代理地址和令牌，用 HTTP `PUT {url}/api/contents/{path}` 上传到 `/content/`，再解压到 `/content/verilog_sft_work/v2_clean_v1` 和 `/content/verilog_sft_work/eval_assets`。
- **浏览器 Notebook 路径**：手动上传到 Google Drive 的 `/MyDrive/verilog_sft/assets/datasets/v2_clean_v1.zip` 与 `/MyDrive/verilog_sft/assets/eval_assets.zip`，由 Notebook Cell 2 自动解压到本地高速盘。

> **更新数据时的注意点**：若复用同一个远端运行时，更新 `v2_clean_v1.zip` 后务必先删除旧的 `/content/verilog_sft_work/v2_clean_v1` 目录再重新解压，避免残留旧数据。

---

## 三、在 A100 上以独立后台会话运行实验

### 1. 为什么用独立后台进程
Colab MCP 的单次 `execute_code` 调用最长 **600 秒**就会触发超时，而全量 `dev` 推理或 3 轮 LoRA SFT 通常需要 10～40 分钟。将实验脚本放到远端独立的后台会话中运行，可以彻底避开调用超时，同时保持 Jupyter 会话随时可用。

### 2. 标准启动与监控方式
在远端通过 `nohup`（或 Python `subprocess.Popen(..., start_new_session=True)`）脱离当前会话启动训练或评测脚本，并将输出写入日志文件：

```bash
# 示例一：后台运行零样本基线评测（e00）
mkdir -p /content/verilog_sft_runs/runs/e00_qwen3_4b_2507_zeroshot
nohup python3 /content/verilog-sft/scripts/eval/run_eval.py \
  --config /content/verilog-sft/configs/exp/e00_zeroshot.yaml \
  --dataset-dir /content/verilog_sft_work/v2_clean_v1 \
  --eval-assets-dir /content/verilog_sft_work/eval_assets \
  --runs-root /content/verilog_sft_runs/runs \
  --registry-file /content/verilog_sft_runs/registry/experiments.jsonl \
  --resume \
  > /content/verilog_sft_runs/runs/e00_qwen3_4b_2507_zeroshot/run.log 2>&1 &

# 示例二：后台运行 LoRA SFT 训练（e01），完成后再用 scripts/eval/run_eval.py 评测
mkdir -p /content/verilog_sft_runs/runs/e01_qwen3_4b_2507_cleanv1_bs16
nohup python3 /content/verilog-sft/scripts/train/sft_train.py \
  --config /content/verilog-sft/configs/exp/e01_clean_v1_bs16.yaml \
  --dataset-dir /content/verilog_sft_work/v2_clean_v1 \
  --runs-root /content/verilog_sft_runs/runs \
  --llamafactory-dir /content/LLaMA-Factory \
  --resume \
  --prune-optimizer \
  > /content/verilog_sft_runs/runs/e01_qwen3_4b_2507_cleanv1_bs16/train_bg.log 2>&1 &
```

启动后可随时查看状态：
```bash
ps -ef | grep -E "sft_train|run_eval"     # 查看进程是否存活
nvidia-smi                                # 查看显存与 GPU 利用率
tail -n 40 /content/verilog_sft_runs/runs/<exp_id>/run.log
```

### 3. 断点续跑与快速调提示词
- **断点续跑（`--resume`）**：若中途中断，重新带上 `--resume` 执行同一命令会自动从最新 `checkpoint-<step>` 续训，并跳过已完成且提示词指纹一致的预测与评测结果。
- **零样本快速调提示词**：评测集已保留原始题面与反馈字段。调整零样本提示词时，只需修改 `prompts/*.yaml` 并传入 `--prompt-file prompts/你的配置.yaml`，先跑 `--splits smoke`（50 条）验证效果，**不需要重新打包上传数据集**；定稿准备 SFT 训练时再统一重打包。

---

## 四、实验收尾：拉回产物与释放算力

Colab MCP 启动的运行时文件存在远端 `/content/` 本地盘中，**释放或被回收后数据会全部清空**，实验完成后务必按顺序执行：

1. **拉回结果到本地**：通过代理 HTTP `GET {url}/files/{path}`（或打包后一次性下载）取回：
   - `runs/<exp_id>/`（含 `manifest.json`、`config_resolved.yaml`、`preds/`、`eval/` 及需要的 LoRA 权重）；
   - `registry/experiments.jsonl`（全局横向对比总表）。
2. **确认 W&B 记录**：在项目 `verilog-sft` 核对曲线与汇总表是否已同步。
3. **释放运行时**：调用 `delete_runtime`（或在 Colab 网页端断开并删除运行时），避免空转消耗计算单元。

---

## 五、日常必看的核心文件清单

需要查阅或修改实验逻辑时，只需关注以下核心文件：

| 类别 | 文件 | 作用 |
| :--- | :--- | :--- |
| 提示词 | [prompts/verilog_repair_v2.yaml](../prompts/verilog_repair_v2.yaml) | 系统提示词与用户输入模板（支持独立版本化） |
| 实验配置 | [configs/base_qwen3_4b_a100.yaml](../configs/base_qwen3_4b_a100.yaml) 与 `configs/exp/*.yaml` | 模型、LoRA、采样参数与提示词路径配置 |
| 核心模块 | [src/verilog_sft/](../src/verilog_sft/) | 补丁生成与匹配（`patch.py`）、配置与标签（`config.py`）、推理（`infer.py`）、仿真与指标（`judge.py`/`metrics.py`）、W&B 上报（`wandb_logger.py`） |
| 数据打包 | [scripts/v2_step5_pack_v1.py](../scripts/v2_step5_pack_v1.py) | 打包 `train/dev/test/smoke`、4096 长度过滤与防泄漏核验 |
| 训练入口 | [scripts/train/sft_train.py](../scripts/train/sft_train.py) | 串联硬件检查、提示词指纹核验、LLaMA-Factory 训练与优化器状态清理 |
| 评测入口 | [scripts/eval/run_eval.py](../scripts/eval/run_eval.py) | 串联 vLLM 推理（`scripts/eval/infer_vllm.py`）、`iverilog` 仿真（`scripts/eval/judge_preds.py`）、W&B 独立评测记录与总表更新 |
| 结果对比 | [scripts/analysis/show_registry.py](../scripts/analysis/show_registry.py) | 查看 `registry/experiments.jsonl` 跨实验对比表格 |
