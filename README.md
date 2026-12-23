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
- [ ] **Stage 3**：确定性物理 Verifier 上的 RLVR（GRPO）自我进化 + QAT 量化感知微调 + ONNX INT8 分拆导出
- [ ] **Future**：异步机械臂执行桥接（消费原生 `Assembly Action IR`）与跨品类（建筑 / 飞机 / 机甲 / 自定义积木体系）扩展
