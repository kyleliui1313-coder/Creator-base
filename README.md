# Creator-base

Creator-base 是面向模块化 3D 拼装的决策模型。模型从零件网格建立动态词表，逐步选择零件和连接端口，预测旋转与位移。物理验证器按 0.05 mm 穿透容差检查候选，拼装过程可导出为 Assembly Action IR。

**Stage 1B v1.0 已封板** · [源码标签 `stage1b-v1`](https://github.com/kyleliui1313-coder/Creator-base/tree/stage1b-v1) · [Stage 1 评测方法](docs/STAGE1_EVALUATION.md) · [Stage 2A 训练与评测](docs/STAGE2_EVALUATION.md)

## Stage 1B · 无图拼装基线

在 10 轮训练中，第 6 轮的综合验证分最高。选用该轮权重和 D 组搜索配置，作为后续视觉条件训练的无图对照。Stage 2A 将检验目标图能否改善零件、端口和姿态选择。

| 评测 | 结果 | 范围 |
|---|---|---|
| 指定零件与端口的姿态预测（L2） | 全样本通过率 62.4% | `2113cb6`，194 套，每套 4 步，共 776 步 |
| L2 角度候选 | 首选通过率 70.0%，前 4 个中至少一个通过的比例为 86.0% | 仅统计原始姿态通过物理检查的 666 步 |
| 指定零件、模型选端口（L3） | 首选端口对通过率 48.6% | 全部 776 步 |
| D 组严格闭环 | **16/20 局完成 20 步（80%）** | `76302c3`，保留全部起始件。验证器判定可拼的子集为 16/16 |
| D 组零件多样性 | 放置 29 种零件，最高频的 4 种占 46.9% | 同一批起始件下，A 组为 15 种、73.1%，也完成 16/20 局 |
| 50 步压力测试 | D 组 ep10 完成 50 步，前 20 步动作与原版一致 | [PR #22](https://github.com/kyleliui1313-coder/Creator-base/pull/22) 单局复测，每步上限 64 个候选，未触发上限 |

姿态通过率衡量物理可行性，无法单独衡量造型还原度。PR #22 在 100 个相同候选上复核了判定一致性。E 组 ep17 和 ep02 限额复测分别在第 17、11 步停止，均未完成。合并后尚未重跑全部六组，单局结果也无法估计 50 步总体成功率。

### 复现 D 组

Git 标签固定源码提交 `c7e8de6`。权重、数据和零件库需另行准备，未随源码发布。第 6 轮 `best_stage1.pt` 的 SHA-256 为
`f2fee497a9956c144947ee0501107c75cb0e47ff81332dc22e92f5c45089f297`。

安装 `pip install -e ".[ldraw]"`，将 `steps_train.pt` 放在 `part_bank.pt` 同一目录。以下 Bash 示例使用训练集高频 512 件，关闭兜底和姿态微调。请按实际位置替换资产路径。

```bash
python -m creator_base.cli eval-stage1-rollout \
  --ckpt checkpoints/stage1b_v1/best_stage1.pt \
  --part-bank runs/stage1b_data/part_bank.pt \
  --ldraw-dir runs/ep6_review/assets/ldraw \
  --connector-dir runs/ep6_review/assets/function_pilot \
  --device cpu --seed 42 --episodes 20 --steps 20 --num-loops 2 \
  --vocab-order freq --max-vocab-parts 512 \
  --strict-only --require-compatible-contact --no-compliance-settling \
  --adaptive-search --top-a 1 --adaptive-max-a 4 \
  --vocab-repeat-penalty 0.5 --vocab-repeat-window 8 --vocab-temperature 0 \
  --export-dir runs/stage1b_v1_D --out-json runs/stage1b_v1_D/result.json
```

确认输出中的 `vocab_order_used` 为 `freq`。缺少训练步文件时，程序会改按文件名排序，起始件与候选词表都会变化。新建 Stage 2A 训练时使用 `--init-stage1 checkpoints/stage1b_v1/best_stage1.pt`，将输出写入新目录。

## 文档导航

- 完整架构设计规格书：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- 默认 ~40M 架构配置：[configs/creator2_40m.yaml](configs/creator2_40m.yaml)

---

## 目录结构

```text
Creator-base/
├── configs/
│   └── creator2_40m.yaml             # Creator 2 (~39M) 标准参数配置
├── creator_base/
│   ├── config.py                     # 全模块配置 Dataclasses 与物理常量 (50 mm / 0.05 mm)
│   ├── geometry/
│   │   ├── mesh_io.py                # 任意 .glb/.fbx/.stl/.dat 读取 + 零件表面与棱边采样
│   │   └── kinematics.py             # 3D 刚体运动学 + 任意 360° 接触流形位姿解算
│   ├── vocab/
│   │   └── dynamic_vocab.py          # 动态词表 E_vocab[V_dyn, 448] + 3D BPE 递归子组件折叠
│   ├── context/
│   │   └── multiscale_window.py      # 恒定 O(1) 多尺度视野 (≤256 局部件 + 64 宏观块 + 24D 3D 相对特征)
│   ├── models/
│   │   ├── layers.py                 # RMSNorm / SwiGLU / QK-Norm Attention (纯标准 ONNX 算子)
│   │   ├── mesh2token.py             # 模块 1: Mesh2Token (4,483,924) + Stage 0 Occupancy/接触辅助头
│   │   ├── vision_stem.py            # 模块 2: 640×640 ConvNeXt-Pico + Pose-Free 可变形高清凝视
│   │   ├── backbone.py               # 模块 3: 物理 8 层循环深度主干 (Prelude 2L + Core 4L×R + Coda 2L)
│   │   ├── action_heads.py           # 模块 4: Focus/Edit + 动态词表检索 + 任意角流形 + MTP(k=2) + 3D Critic
│   │   └── creator2.py               # 统一顶层 Creator2Model 封装与参数审计
│   ├── verifier/
│   │   └── physics_verifier.py       # 外部 0.05 mm 通用 3D OBB/SAT 安全网、连通稳固检测与 RLVR 奖励
│   ├── ir/
│   │   └── action_ir.py              # 硬件无关 Assembly Action IR 与异步生产者-消费者队列
│   ├── train/
│   │   ├── muon.py                   # Muon (Newton-Schulz 正交动量) + AdamW 混合优化器
│   │   ├── losses.py                 # Stage 0 / Stage 1-2 (含 MTP 与 2D-3D 对齐) / Stage 3 GRPO 损失
│   │   └── stages.py                 # 四阶段渐进训练器 (含 QAT 伪量化与 3GB 副卡异步质检接口)
│   ├── inference/
│   │   └── engine.py                 # System 1 (快拼) → System 2 (Critic 慢思考打磨) 装配推理引擎
│   ├── export/
│   │   └── onnx_export.py            # 4 包分拆 ONNX 导出 + INT8 动态量化 (ToyCreator 离线部署)
│   └── cli.py                        # 统一命令行入口 (audit / smoke-stage0 / demo-assemble / export-onnx)
├── docs/
│   ├── ARCHITECTURE.md
│   ├── STAGE1_EVALUATION.md
│   └── STAGE2_EVALUATION.md
└── tests/                            # 架构预算、多尺度视野、0.05mm Verifier、四阶段训练与 ONNX 推理测试
```

## 快速开始

```bash
pip install -e ".[dev]"

# 1. 审计四大模块精确参数量（严格落在 40M 预算内）
python -m creator_base.cli audit --config configs/creator2_40m.yaml

# 2. 运行 Stage 0 Mesh2Token 合成砖块烟雾训练
python -m creator_base.cli smoke-stage0 --steps 3

# 3. 运行端到端 0.05 mm 物理校验装配演示并导出 Assembly Action IR
python -m creator_base.cli demo-assemble --steps 6 --out-jsonl runs/demo_actions.jsonl

# 4. 导出 ToyCreator 端侧 4 包 ONNX（加 --int8 可生成 INT8 量化包）
python -m creator_base.cli export-onnx --out-dir runs/onnx --int8

# 5. 运行全量单元测试
pytest -v
```

---

## 模块与参数总览（合计 `39,007,765`）

| 模块 | 参数量 | 角色 | 推理运行频率 |
|---|---:|---|---|
| **1. `Mesh2Token`** | **4,483,924** | 任意 `.glb/.fbx/.stl/.dat` 与折叠子组件编码 → 动态词表 `E_vocab` + 16 局部接触锚点 | 导入零件库 / 折叠子组件时仅跑 1 次（拼装期 O(1) 查表） |
| **2. `VisionStem`** | **9,662,025** | `640×640` 预训练 `ConvNeXt-Pico` 金字塔 → 全局 `100` + Pose-Free 高清凝视 `36` Tokens | 参考图仅跑 1 次缓存；实时自检按需触发 |
| **3. `RecurrentUnifiedBackbone`** | **20,691,464** | 物理 8 层（`d=448`, SwiGLU `1216`）循环深度主干 + 全局宏观块聚合 + 共享 3D 相对偏置 | 每步决策循环 $R=1 \sim 4$ 轮（输入恒定 `≤ 464` Tokens） |
| **4. `ActionAndCriticHeads`** | **4,170,352** | Focus/Edit 指针 + 动态词表检索 + 任意角接触流形 + 轻量 MTP 前瞻 + 三维 Critic | 每步决策运行 |

---

## 演进路线

- [x] **Stage 0B v1** · 冻结 Mesh2Token 几何编码与给定端口的接触评分基线。
- [x] **Stage 1B v1** · 冻结无图拼装权重、严格闭环搜索配置与评测基线。
- [ ] **Stage 2A** · 引入多视角目标图，对比真实图、无图和干扰图，并复测无图能力。
- [ ] **Stage 2B** · 面向车辆拼装与局部改型进行监督微调。
- [ ] **Stage 3**：确定性物理 Verifier 上的 RLVR（GRPO）自我进化 + QAT 量化感知微调 + ONNX INT8 分拆导出
- [ ] **Future**：异步机械臂执行桥接（消费原生 `Assembly Action IR`）与跨品类（建筑 / 飞机 / 机甲 / 自定义积木体系）扩展
