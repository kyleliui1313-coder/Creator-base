# Creator-base

> **~40M 原生多模态、开放 3D 词表、任意连续角度的通用 3D 装配决策基座（Creator 2 Foundation）**

`Creator-base` 是 **Creator 2** 及其后续演进路线的通用 3D 模块化装配基础架构仓库。它在第一性原理指导下重构了离散积木 / CAD 装配范式：

- **自主决策 + 可验证物理（Decision + RLVR）**：坚持高速、逐步可验证的序列决策范式，支持可逆编辑动作（`ADD / MERGE / REPLACE / DELETE / FOLD`），结合确定性 0.05 mm 物理 Verifier 跑 RLVR（GRPO）自我进化。
- **开放 3D 词表（任意网格入库）**：通过 `Mesh2Token`（~4.2M）直接读取任意 `.glb / .fbx / .stl / .dat` 网格并编码进动态词表 `E_vocab`，实现静态几何记忆与动态推理分离。
- **原生 `640×640` 高清视觉**：无语言编码器、无像素重建头；采用预训练 `ConvNeXt-Pico / FastViT` 特征金字塔 + 全局流（`100` Tokens）+ **Pose-Free 可变形高清凝视流（`36` Tokens）**，同时支持野生参考图、多视角渲染自检与无图自由盲盒生成。
- **任意连续角度 + 无限零件扩展**：
  - 将任意 3D 角度拆解为**局部接触锚点配对 + 接触流形连续自由度 $(\cos\theta, \sin\theta, \Delta)$**，兼顾 360° 自由角与 `0.05 mm` 零穿模；
  - 采用**局部精细窗口（`≤256` 件）+ 全局宏观块（`64` Super-Tokens）** + **3D BPE 递归子组件折叠**，恒定 $O(1)$ 复杂度平滑扩展至 **4,000+ 件**超精细模型。
- **循环深度推理主干（Recurrent-Depth Transformer）**：物理仅 8 层（`Prelude 2L + Looped Core 4L×R + Coda 2L`），推理期按步自适应循环 $R=1 \sim 4$ 轮，以 **~39.8M** 物理体积跑出等效 **16～20 层**深层空间推理，支持消费级 **12GB + 3GB** 双卡训练与 **ToyCreator** 端侧 INT8 ONNX 离线部署。

---

## 文档导航

- 完整架构设计规格书：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- 默认 ~40M 架构配置：[configs/creator2_40m.yaml](configs/creator2_40m.yaml)

---

## 目录结构

```text
Creator-base/
├── configs/
│   └── creator2_40m.yaml             # Creator 2 (~38.4M–39.8M) 标准参数配置
├── creator_base/
│   ├── config.py                     # 全模块配置 Dataclasses 与物理常量 (50 mm / 0.05 mm)
│   ├── geometry/
│   │   ├── mesh_io.py                # 任意 .glb/.fbx/.stl/.dat 读取 + 70/30 棱边加权 512 点采样
│   │   └── kinematics.py             # 3D 刚体运动学 + 任意 360° 接触流形位姿解算
│   ├── vocab/
│   │   └── dynamic_vocab.py          # 动态词表 E_vocab[V_dyn, 448] + 3D BPE 递归子组件折叠
│   ├── context/
│   │   └── multiscale_window.py      # 恒定 O(1) 多尺度视野 (≤256 局部件 + 64 宏观块 + 24D 3D 相对特征)
│   ├── models/
│   │   ├── layers.py                 # RMSNorm / SwiGLU / QK-Norm Attention (纯标准 ONNX 算子)
│   │   ├── mesh2token.py             # 模块 1: Mesh2Token (~4.2M) + Stage 0 Occupancy/接触辅助头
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
│   └── ARCHITECTURE.md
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

## 模块与参数总览（合计 `~39.8M`）

| 模块 | 参数量 | 角色 | 推理运行频率 |
|---|---:|---|---|
| **1. `Mesh2Token`** | **~4.2M** | 任意 `.glb/.fbx/.stl/.dat` 与折叠子组件编码 → 动态词表 `E_vocab` + 16 局部接触锚点 | 导入零件库 / 折叠子组件时仅跑 1 次（拼装期 O(1) 查表） |
| **2. `VisionStem`** | **~10.0M** | `640×640` 预训练 `ConvNeXt-Pico` 金字塔 → 全局 `100` + Pose-Free 高清凝视 `36` Tokens | 参考图仅跑 1 次缓存；实时自检按需触发 |
| **3. `RecurrentUnifiedBackbone`** | **~21.8M** | 物理 8 层（`d=448`, SwiGLU `1216`）循环深度主干 + 全局宏观块聚合 + 共享 3D 相对偏置 | 每步决策循环 $R=1 \sim 4$ 轮（输入恒定 `≤ 464` Tokens） |
| **4. `ActionAndCriticHeads`** | **~3.8M** | Focus/Edit 指针 + 动态词表检索 + 任意角接触流形 + 轻量 MTP 前瞻 + 三维 Critic | 每步决策运行 |

---

## 演进路线

- [ ] **Stage 0**：`Mesh2Token` 通用 3D 零件编码器与动态词表预训练（LDraw 14,000+ 零件 + 通用 `.glb/.stl` + 双件接触热图 + Occupancy）
- [ ] **Stage 1**：通用微结构物理语法底座预训练（程序化任意角结构 + 官方 OMR 多尺度子图切片 + 结构简化/修型/几何原语）
- [ ] **Stage 2**：原生 `640×640` 视觉融合 + 700 辆多类型 0.05 mm 精修车 SFT 与局部改型
- [ ] [**Stage 3**](docs/STAGE3.md)：确定性物理 Verifier 上的 RLVR（GRPO）自我进化 + QAT 量化感知微调 + ONNX INT8 分拆导出
- [ ] **Future**：异步机械臂执行桥接（消费原生 `Assembly Action IR`）与跨品类（建筑 / 飞机 / 机甲 / 自定义积木体系）扩展
