#!/bin/bash
# 安装大豆蛋白酸热构象模拟 + 分子对接所需依赖
# 在 crf_torch conda 环境中执行

set -e

echo "=== 安装 OpenMM + PDBFixer + MDTraj (conda-forge, CUDA支持) ==="
conda install -c conda-forge openmm pdbfixer mdtraj -y

echo "=== 安装 RDKit ==="
conda install -c conda-forge rdkit -y

echo "=== 安装 Python 包 ==="
pip install propka meeko vina

echo "=== 验证安装 ==="
python -c "
import openmm
platform = openmm.Platform.getPlatformByName('CUDA')
print(f'OpenMM {openmm.__version__} — CUDA platform OK')

import pdbfixer
print('PDBFixer OK')

import mdtraj
print(f'MDTraj {mdtraj.__version__} OK')

from rdkit import Chem
print(f'RDKit OK')

import propka
print('PROPKA OK')

import meeko
print('Meeko OK')

from vina import Vina
print('AutoDock Vina OK')

print()
print('=== 所有依赖安装成功 ===')
"
