# Creator-base 接口识别与装配训练交接

本地基线为 main 的 ff9465a。工作区接入 spatial、接口检测、装配校验和 OMR 局部步骤训练。开发权重与重新划分数据后的训练目录分开。本次权重作为实验预发布版提供。

## 过滤后训练结果

[下载实验权重](https://github.com/kyleliui1313-coder/Creator-base/releases/tag/contact-v1-pilot) 后在仓库根目录解压。已有同名权重时请先解压到独立目录。训练记录位于 runs/contact_v1。

| 阶段 | 本次结果 |
| --- | --- |
| Stage 0A 第 20 轮 | 训练 IoU 84.00%，验证 82.19%，内部测试 82.35%，测试 UDF MAE 0.2187 mm |
| Stage 0B 第 1 轮 | 训练 3,012 步，验证 Top-1 432/773，精确率 11.36%，召回率 89.95%，F1 20.17% |
| Stage 1 | 完成 24 个局部 ADD 训练步骤，尚未评估完整装配成功率 |

Stage 0B 验证锚点位置 MAE 2.19 mm，法向误差 12.30°，类型准确率 97.28%。误报 13,412 个矩阵单元，目前不宜自动接受所有预测连接。上述数字均为内部实验。历史权重、私有划分、原始网格与本机缓存未随预发布版分发。

## 旧版 Stage 0A 的适用范围

V1 最佳权重保存在 checkpoints/stage0a_v1/best.pt，SHA-256 为 C77E903E8BD7B10BF925435FE298F3DAA20644F636D16380B97C46095D6F31FA。第 19 轮在旧内部测试集上 IoU 82.34%，UDF MAE 0.2193 mm。训练切片上 3001 三个底管和 32017 五个孔都能分开，5405 小孔仍有缺失。旧测试集上 99773 的多个孔被占据预测填实，3708 截面变圆。对照图见 runs/spatial/full_spatial/review19/train.png 和 test.png。

旧划分直接包含 15 个 T4 排除件中的 14 个，其中训练 10 个、验证 3 个、测试 1 个。因此旧权重和下述短训只用于开发，不能报告为官方盲测成绩。

## 接口与整件碰撞

模型输入 1024 点，前 32 个空间种子参与两次跨注意力。内部使用 1 个全局槽和 32 个局部槽，外部保留 448 维零件向量和 16 个接触锚点。独立的 CPU 接口检测器复用现有权重，直接读取三角网格。检测器与射线校验在 ONNX 模型之外运行。

从仓库根目录运行，Python 环境需安装项目 ldraw 可选依赖。示例只演示注册与缓存。装配策略还需要训练后的模型权重。

```python
from pathlib import Path
from creator_base.connectors import Pilot
from creator_base.models.creator2 import Creator2Model
from creator_base.vocab.dynamic_vocab import DynamicPartVocab
from creator_base.inference.engine import Creator2AssemblyEngine

lib = Path("data/raw/ldraw")
model = Creator2Model()
vocab = DynamicPartVocab(model.mesh2token, connector=Pilot("checkpoints/connectors_v2"))
engine = Creator2AssemblyEngine(model, vocab)
entry = vocab.register_file(lib / "parts/3029.dat", part_id="3029", ldraw_search_dirs=[lib])
print(len(entry.ports))  # 96
```

- 缓存中的 point 使用减去网格质心后的毫米坐标。ports 数量独立于网络的 16 个锚点。检测器默认需显式传入。
- 凸点与接收位的候选位姿由特征、尺寸和位置投票生成。PhysicsVerifier 先做有向包围盒检测，兼容配对再按 0.10 mm 间距采样两件在重叠区域的表面，检查轴向间隙。证据不足或超出采样预算时保留原包围盒判定。此法可能漏掉比采样间距更细的干涉，尚未验证连续插入路径和摩擦保持力。
- 支持圆孔、十字孔、销和十字轴的候选分类。shaft_compatible 只按类型和尺寸筛选。自动位姿与插入校验目前仅覆盖凸点和接收位。99773 检出 10 个圆孔口、4 个十字孔口，并多报 4 个接收位。

## 回归与实验结果

所有相对实验路径均在 runs/contact_v1 下。接口定位采用独立的小样本模板参考，与学习式接触矩阵分开评估。

| 检查 | 结果 | 记录 |
| --- | --- | --- |
| 15 件接口定位 | 原姿态和 4 组刚体变换各 684/684 在 0.1 mm 内，原姿态 P95 0.03955 mm | regression.json |
| 9 件砖板按顺序两两拼接 | 72/72 获得候选并通过整件校验 | placement_v3.json |
| 合成封底与尺寸干扰 | 20 个封底件无通孔误报，4.8 mm 对照 20/20，四组其他直径 0/80 | regression.log |
| Stage 0B 两组各 64 步 | 1,546 对验证样本，其中 773 对为正。Top-1 从 21/773 提到 112/773 | contacts_val.json |
| Stage 1 开发短训 | 13 套装配的 24 个局部 ADD 步骤 | development_stage1.json |
| 本机测试 | 43 项通过，19 条警告 | suite_final.log |

Stage 0B 采用真实 OMR 位姿生成的 16×16 启发式弱标签，未将独立检测器的全量 ports 作为真值。加入 5 mm 距离尺度和正类权重 64 后，验证矩阵 TP 1,413，FP 59,142，FN 498。精确率 2.33%，召回率 73.94%，F1 4.52%。高误报仍限制自动装配。下一轮重点检查标签、预测锚点对应关系和负样本，再用验证集选择阈值。测试集留到选择完成后使用。

## 过滤后的训练

1. partition.py 使用 Creator-Benchmark 的 splits/splits_lock.json。解析嵌套锁，按同族、几何哈希和顶层 DAT 引用扩展至 22 个排除文件名。旧缓存额外移除 1 个训练变体。详见 audit.json。私有锁文件和原始数据需在本地准备。
2. train_filtered.py 从随机初始化训练 20 轮。训练、验证、测试各 5,062、595、548 件。用验证 IoU 选择 clean0a/best.pt，最后评估内部测试。日志 clean0a.log。中断后可用 --resume 从 clean0a/last.pt 恢复。训练运行中勿重复启动。
3. prep.py 使用 libigl 加速距离查询。OMR 本地车模库 157 套，排除 6 套留出和 1 套空或重复样本。150 套按套装分成 127/15/8，缓存 892 件，跳过 2 件。训练、验证、测试各 12,048、1,546、634 对。详见 pairs/metadata.json。
4. filtered_chain.py 等待 20 轮最终评估，检查划分与权重键后从 clean0a/best.pt 开始 Stage 0B 的首个完整训练轮，批量 4，共 3,012 步。结果保存在 clean0b，日志 filtered_chain.log。后续 steps.py --filtered 使用 clean0b/best_stage0b.pt 运行 24 个局部步骤。只取同一子模型较早 STEP 的最近 8 件作为上下文。尚未做全套自由生成评估。
5. 后台进程依赖本机保持运行。中断后先检查 clean0a.err 和 filtered_chain.err。链式脚本遇到已存在的 clean0b 目录会停止，保护既有训练产物。
