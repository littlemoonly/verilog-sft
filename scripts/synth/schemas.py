"""各合成阶段的严格 JSON Schema 定义（适配 OpenAI / Codex `--output-schema`）。

所有对象均显式声明 `additionalProperties: false` 且 `required` 覆盖全部字段，
保证 `codex exec --output-schema` 输出可直接无损反序列化。
"""

from __future__ import annotations

# 通用 Search/Replace 补丁块结构（可用于最小修复或精准 Bug 注入）
PATCH_BLOCK_SCHEMA = {
    "type": "object",
    "properties": {
        "search": {
            "type": "string",
            "description": "原代码中逐字符完全一致的连续片段（含 2-3 行上下文以保证唯一匹配）",
        },
        "replace": {
            "type": "string",
            "description": "替换后的目标代码片段",
        },
    },
    "required": ["search", "replace"],
    "additionalProperties": False,
}

# P0.0：全量 246 题 SFT 规范化题目描述 Schema（替代旧版缺题面重建）
CANONICAL_PROBLEM_SCHEMA = {
    "type": "object",
    "properties": {
        "problem_id": {"type": "string"},
        "domain": {"type": "string", "enum": ["verilog", "mars"]},
        "tier": {"type": "string", "enum": ["A", "B1", "B2", "C"]},
        "title_cn": {"type": "string", "description": "简洁准确的中文题目标题"},
        "canonical_description": {
            "type": "string",
            "description": "严格符合分域 SFT Canonical Template 的即用型中文题面（零死链图片、零 HTML、零逆向元叙述、零解题代码泄露）",
        },
        "top_module_name": {
            "type": "string",
            "description": "Verilog 顶层模块名（必须与 tb.v 精确一致）；MARS 题置空字符串",
        },
        "ports": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "direction": {"type": "string", "enum": ["I", "O", "IO"]},
                    "width": {"type": "string", "description": "位宽数值字符串，如 1、4、8、32"},
                },
                "required": ["name", "direction", "width"],
                "additionalProperties": False,
            },
            "description": "Verilog 顶层端口列表；MARS 题返回空数组",
        },
        "forbidden_tokens": {
            "type": "array",
            "items": {"type": "string"},
            "description": "该题明确禁止使用的语法符号或指令，如 >, <, <=, $display, .globl main",
        },
        "has_waveform_table": {
            "type": "boolean",
            "description": "canonical_description 中是否包含周期级时序表或输入输出样例表",
        },
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "audit_notes": {
            "type": "string",
            "description": "仅内部审计用：说明死链图片替换方式、推断依据或原题存疑点（绝不混入 canonical_description）",
        },
    },
    "required": [
        "problem_id",
        "domain",
        "tier",
        "title_cn",
        "canonical_description",
        "top_module_name",
        "ports",
        "forbidden_tokens",
        "has_waveform_table",
        "confidence",
        "audit_notes",
    ],
    "additionalProperties": False,
}

# 旧版 P0.0 Schema（保留以兼容历史脚本引用）
SPEC_RECONSTRUCT_SCHEMA = {
    "type": "object",
    "properties": {
        "problem_id": {"type": "string"},
        "domain": {"type": "string", "enum": ["verilog", "mars"]},
        "title_cn": {"type": "string", "description": "简洁准确的中文题目标题"},
        "reconstructed_description": {
            "type": "string",
            "description": "完整清晰的中文题目规格说明（含功能要求、端口/输入输出格式、位宽/时序/复位/边界条件，严禁泄露具体实现代码）",
        },
        "interface_summary": {
            "type": "string",
            "description": "Verilog 顶层模块名与端口列表，或 MARS 输入输出格式与特殊约束",
        },
        "key_edge_cases": {
            "type": "array",
            "items": {"type": "string"},
            "description": "2-5 条关键边界条件或易错规格要求",
        },
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": [
        "problem_id",
        "domain",
        "title_cn",
        "reconstructed_description",
        "interface_summary",
        "key_edge_cases",
        "confidence",
    ],
    "additionalProperties": False,
}

# P0.1：北航真实学生高频错因 Taxonomy Schema
TAXONOMY_SCHEMA = {
    "type": "object",
    "properties": {
        "domain": {"type": "string", "enum": ["verilog", "mars"]},
        "categories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "英文蛇形唯一标识，如 blocking_in_seq"},
                    "name_cn": {"type": "string", "description": "中文错因类别名"},
                    "error_mode": {
                        "type": "string",
                        "enum": ["WA", "CE", "RE", "TLE", "MIXED"],
                        "description": "该类错误主要触发的评测结果类型",
                    },
                    "cognitive_misconception": {
                        "type": "string",
                        "description": "学生产生此类错误的真实教学/认知误区",
                    },
                    "injection_recipe": {
                        "type": "string",
                        "description": "如何在正确代码中最小且真实地注入此类错误的构造指导",
                    },
                    "typical_symptoms": {
                        "type": "string",
                        "description": "典型评测报错或输出异常表现",
                    },
                },
                "required": [
                    "id",
                    "name_cn",
                    "error_mode",
                    "cognitive_misconception",
                    "injection_recipe",
                    "typical_symptoms",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": ["domain", "categories"],
    "additionalProperties": False,
}

# P0.2：长尾题多样化参考 AC 代码生成 Schema
TAIL_AC_SCHEMA = {
    "type": "object",
    "properties": {
        "problem_id": {"type": "string"},
        "domain": {"type": "string", "enum": ["verilog", "mars"]},
        "solutions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "style_tag": {
                        "type": "string",
                        "description": "实现风格标签，如 three_block_fsm / behavioral_assign / recursive_stack / iterative_loop",
                    },
                    "design_notes": {
                        "type": "string",
                        "description": "一句话简述该实现与其它风格的架构差异",
                    },
                    "code": {
                        "type": "string",
                        "description": "完整、可直接编译/汇编并通过全部测试点的源代码（不含 Markdown 围栏）",
                    },
                },
                "required": ["style_tag", "design_notes", "code"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["problem_id", "domain", "solutions"],
    "additionalProperties": False,
}

# P0.3：基于参考 AC 的真实错因定向 Bug 注入 Schema（采用增量替换块，天然最小 diff）
TAIL_BUGS_SCHEMA = {
    "type": "object",
    "properties": {
        "problem_id": {"type": "string"},
        "domain": {"type": "string", "enum": ["verilog", "mars"]},
        "injected_bugs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "bug_category": {
                        "type": "string",
                        "description": "对应错因 Taxonomy 中的类别 id",
                    },
                    "expected_error_type": {
                        "type": "string",
                        "enum": ["WA", "CE", "RE", "TLE"],
                    },
                    "simulated_feedback": {
                        "type": "string",
                        "description": "简短逼真的预期评测失败反馈或现象描述（供无回放前预览，后续本地验证会替换为真实报错）",
                    },
                    "inject_blocks": {
                        "type": "array",
                        "items": PATCH_BLOCK_SCHEMA,
                        "description": "将正确 AC 代码变为学生错误代码的 1-2 个精确替换块（search 必须逐字符唯一匹配参考 AC 代码）",
                    },
                    "short_cot": {
                        "type": "string",
                        "description": "站在修复者视角：从错误代码出发定位根因并做最小修复的精炼思考过程（80-180 字中文）",
                    },
                    "hint_l1": {
                        "type": "string",
                        "description": "Level-1 概念启发提示（纯中文，苏格拉底式引导，严禁包含任何代码片段或直接答案）",
                    },
                    "hint_l2": {
                        "type": "string",
                        "description": "Level-2 局部排查提示（指出需检查的模块/逻辑环节或边界条件，仍严禁给出修复代码）",
                    },
                },
                "required": [
                    "bug_category",
                    "expected_error_type",
                    "simulated_feedback",
                    "inject_blocks",
                    "short_cot",
                    "hint_l1",
                    "hint_l2",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": ["problem_id", "domain", "injected_bugs"],
    "additionalProperties": False,
}

# P1：微批救活大 Diff 真实学生错误代码 Schema
RESCUE_MINIMAL_BATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "pair_id": {"type": "string"},
                    "can_minimal_fix": {
                        "type": "boolean",
                        "description": "学生代码是否具备完整基本框架、可通过 <=15 行最小改动修好（若为空壳或完全偏题则为 false）",
                    },
                    "root_cause_category": {
                        "type": "string",
                        "description": "对应错因分类 id（如位宽错、复位漏写、栈帧未恢复等）",
                    },
                    "short_cot": {
                        "type": "string",
                        "description": "精炼的 3-5 步根因定位与最小改动分析（80-200 字中文）",
                    },
                    "patch_blocks": {
                        "type": "array",
                        "items": PATCH_BLOCK_SCHEMA,
                        "description": "沿学生原思路做最小修复的 1-3 个 Search/Replace 块；若 can_minimal_fix=false 则返回空数组",
                    },
                    "hint_l1": {
                        "type": "string",
                        "description": "Level-1 概念启发提示（不泄题、不含代码）",
                    },
                    "hint_l2": {
                        "type": "string",
                        "description": "Level-2 局部排查引导提示（指出具体排查方向但严禁给出修复代码）",
                    },
                },
                "required": [
                    "pair_id",
                    "can_minimal_fix",
                    "root_cause_category",
                    "short_cot",
                    "patch_blocks",
                    "hint_l1",
                    "hint_l2",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}

# P2：微批联合蒸馏已有真实小 Diff 样本（短 CoT + 分级教学提示 + 负例）Schema
DISTILL_BATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "pair_id": {"type": "string"},
                    "root_cause_category": {
                        "type": "string",
                        "description": "细粒度错因类别 id",
                    },
                    "difficulty": {
                        "type": "string",
                        "enum": ["easy", "medium", "hard"],
                    },
                    "is_valid_minimal_pair": {
                        "type": "boolean",
                        "description": "该真实 diff 是否为有教学价值的合理最小修复（若纯无意义噪音/乱改则为 false）",
                    },
                    "short_cot": {
                        "type": "string",
                        "description": "从学生错误代码与报错出发、定位根因并得出最小补丁的精炼推理（80-180 字中文）",
                    },
                    "hint_l1": {
                        "type": "string",
                        "description": "Level-1 概念/思维启发提示（纯自然语言，严禁透露答案或写代码）",
                    },
                    "hint_l2": {
                        "type": "string",
                        "description": "Level-2 局部定位提示（缩小排查范围，指出具体变量/逻辑/边界误区，仍严禁直接给出修改后代码）",
                    },
                    "negative_hint": {
                        "type": "string",
                        "description": "反面负例（直接泄题给出修复代码或建议整段重写），用于后续 DPO/偏好对齐训练",
                    },
                },
                "required": [
                    "pair_id",
                    "root_cause_category",
                    "difficulty",
                    "is_valid_minimal_pair",
                    "short_cot",
                    "hint_l1",
                    "hint_l2",
                    "negative_hint",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}
