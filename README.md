# khsw | 蛋白质-配体分子对接分析工作流

系统性蛋白质-配体分子对接与分子动力学（MD）模拟分析管道，覆盖从结构准备到对接结果可视化的完整流程。

## 工作流阶段

| 阶段 | 目录 | 说明 |
|------|------|------|
| 00 | 结构准备 | 蛋白/配体 PDB 文件处理 |
| 01 | MD 模拟 | 分子动力学模拟设置与运行 |
| 02 | 分子对接 | AutoDock / Vina 对接 |
| 03 | 结果分析 | 结合能、接触分析 |
| 04 | 论文图表 | 出版质量图表生成 |

## 快速开始

```bash
pip install -r requirements.txt

# 配置参数
python config.py

# 运行完整流程
python run_pipeline.py --stage all

# 单阶段运行
python run_pipeline.py --stage docking
```

## 依赖

- AutoDock Vina / GNINA
- GROMACS / AMBER（MD 模拟）
- MDAnalysis、RDKit
- Matplotlib（可视化）
