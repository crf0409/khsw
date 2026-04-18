"""
Step 2d: 单宁酸(Tannic Acid)配体准备
- RDKit生成3D构象
- MMFF力场优化
- 输出PDB和PDBQT格式（用于Vina对接）
- 制作冻结核心版本（用于聚焦对接）
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DIRS, DOCKING_PARAMS, TANNIC_ACID_SMILES, ensure_dirs


def generate_conformers(smiles, n_conformers=50, n_keep=10):
    """从SMILES生成3D构象并优化"""
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

    print("[1] 从SMILES生成分子...")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # 使用备选的标准单宁酸SMILES
        print("  主SMILES解析失败，使用PubChem CID 16129778 SMILES...")
        # 简化版单宁酸SMILES (decagalloylglucose)
        smiles_alt = (
            "O=C(OC1C(OC(=O)c2cc(O)c(O)c(O)c2)C(OC(=O)c2cc(O)c(O)c(O)c2)"
            "C(OC(=O)c2cc(O)c(O)c(O)c2)C1OC(=O)c1cc(O)c(O)c(O)c1)"
            "c1cc(O)c(O)c(O)c1"
        )
        mol = Chem.MolFromSmiles(smiles_alt)
        if mol is None:
            raise ValueError("无法解析单宁酸SMILES，请检查config.py中的SMILES")

    mol = Chem.AddHs(mol)

    # 分子属性
    mw = Descriptors.MolWt(mol)
    n_rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
    n_hba = rdMolDescriptors.CalcNumHBA(mol)
    n_hbd = rdMolDescriptors.CalcNumHBD(mol)
    print(f"  分子量: {mw:.1f}")
    print(f"  可旋转键: {n_rot}")
    print(f"  氢键受体: {n_hba}, 氢键供体: {n_hbd}")
    print(f"  原子数: {mol.GetNumAtoms()} (含H)")

    # 生成3D构象
    print(f"\n[2] 生成 {n_conformers} 个3D构象...")
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.numThreads = 4
    params.useSmallRingTorsions = True

    cids = AllChem.EmbedMultipleConfs(mol, numConfs=n_conformers, params=params)
    print(f"  成功生成: {len(cids)} 个构象")

    if len(cids) == 0:
        print("  ETKDGv3失败，尝试ETKDG...")
        params = AllChem.ETKDG()
        params.randomSeed = 42
        cids = AllChem.EmbedMultipleConfs(mol, numConfs=n_conformers, params=params)
        print(f"  成功生成: {len(cids)} 个构象")

    # MMFF力场优化
    print(f"\n[3] MMFF力场优化...")
    results = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=4, maxIters=500)

    # 按能量排序，保留最低的n_keep个
    energies = []
    for i, (converged, energy) in enumerate(results):
        if converged == 0:  # 0表示收敛
            energies.append((i, energy))
        else:
            energies.append((i, energy))  # 也保留，标记未收敛

    energies.sort(key=lambda x: x[1])
    keep_ids = [e[0] for e in energies[:n_keep]]

    print(f"  保留能量最低的 {len(keep_ids)} 个构象")
    print(f"  能量范围: {energies[0][1]:.1f} ~ {energies[min(n_keep-1, len(energies)-1)][1]:.1f} kcal/mol")

    return mol, keep_ids, energies, n_rot


def save_conformers(mol, keep_ids, output_dir, prefix='tannic_acid'):
    """保存构象为PDB和SDF格式"""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    pdb_files = []
    sdf_files = []

    # 保存为SDF（所有构象在一个文件中）
    sdf_all = os.path.join(output_dir, f'{prefix}_all.sdf')
    writer = Chem.SDWriter(sdf_all)
    for idx, conf_id in enumerate(keep_ids):
        writer.write(mol, confId=conf_id)
    writer.close()
    print(f"  SDF(合集): {sdf_all}")

    # 逐个保存PDB
    for idx, conf_id in enumerate(keep_ids):
        pdb_file = os.path.join(output_dir, f'{prefix}_conf{idx}.pdb')
        Chem.MolToPDBFile(mol, pdb_file, confId=conf_id)
        pdb_files.append(pdb_file)

    print(f"  PDB文件: {len(pdb_files)} 个")
    return pdb_files, sdf_all


def prepare_pdbqt(pdb_files, output_dir, prefix='tannic_acid'):
    """使用Meeko将PDB转换为PDBQT格式（Vina输入）"""
    pdbqt_files = []

    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy
        from rdkit import Chem

        print(f"\n[5] Meeko转换PDBQT...")
        for i, pdb_file in enumerate(pdb_files):
            mol = Chem.MolFromPDBFile(pdb_file, removeHs=False)
            if mol is None:
                print(f"  警告: 无法读取 {pdb_file}，跳过")
                continue

            preparator = MoleculePreparation()
            mol_setups = preparator.prepare(mol)

            for setup in mol_setups:
                pdbqt_string, is_ok, error_msg = PDBQTWriterLegacy.write_string(setup)
                if is_ok:
                    pdbqt_file = os.path.join(output_dir, f'{prefix}_conf{i}.pdbqt')
                    with open(pdbqt_file, 'w') as f:
                        f.write(pdbqt_string)
                    pdbqt_files.append(pdbqt_file)
                else:
                    print(f"  警告: conf{i} PDBQT转换失败: {error_msg}")
                break  # 只取第一个setup

        print(f"  PDBQT文件: {len(pdbqt_files)} 个")

    except ImportError:
        print("  Meeko未安装，跳过PDBQT转换")
        print("  后续可用: meeko或obabel转换")

    return pdbqt_files


def prepare_rigid_pdbqt(mol, keep_ids, output_dir, prefix='tannic_acid'):
    """准备刚性配体PDBQT（冻结所有旋转键，用于盲对接）"""
    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy

        print(f"\n[6] 准备刚性配体PDBQT (盲对接用)...")
        rigid_files = []
        for idx, conf_id in enumerate(keep_ids):
            preparator = MoleculePreparation(rigid_macrocycles=True)

            # 设置所有键为刚性
            mol_setups = preparator.prepare(mol)
            for setup in mol_setups:
                # 冻结所有旋转键
                setup.set_rigid()
                pdbqt_string, is_ok, error_msg = PDBQTWriterLegacy.write_string(setup)
                if is_ok:
                    rigid_file = os.path.join(
                        output_dir, f'{prefix}_rigid_conf{idx}.pdbqt'
                    )
                    with open(rigid_file, 'w') as f:
                        f.write(pdbqt_string)
                    rigid_files.append(rigid_file)
                break

        print(f"  刚性PDBQT: {len(rigid_files)} 个")
        return rigid_files

    except (ImportError, AttributeError) as e:
        print(f"  刚性PDBQT准备跳过: {e}")
        return []


def main():
    ensure_dirs()
    output_dir = DIRS['ligand_out']

    print(f"{'='*60}")
    print("单宁酸(Tannic Acid)配体准备")
    print(f"{'='*60}")

    # 生成构象
    mol, keep_ids, energies, n_rot = generate_conformers(
        TANNIC_ACID_SMILES,
        n_conformers=50,
        n_keep=DOCKING_PARAMS['n_ta_conformers']
    )

    # 保存构象
    print(f"\n[4] 保存构象文件...")
    pdb_files, sdf_all = save_conformers(mol, keep_ids, output_dir)

    # 转换为PDBQT
    pdbqt_files = prepare_pdbqt(pdb_files, output_dir)

    # 准备刚性版本
    rigid_files = prepare_rigid_pdbqt(mol, keep_ids, output_dir)

    # 保存元信息
    meta = {
        'smiles': TANNIC_ACID_SMILES,
        'n_conformers_generated': len(keep_ids),
        'n_rotatable_bonds': n_rot,
        'energies': [{'conf_id': keep_ids[i], 'energy_kcal': energies[i][1]}
                     for i in range(len(keep_ids))],
        'pdb_files': pdb_files,
        'pdbqt_files': pdbqt_files,
        'rigid_pdbqt_files': rigid_files,
    }
    meta_file = os.path.join(output_dir, 'tannic_acid_meta.json')
    with open(meta_file, 'w') as f:
        json.dump(meta, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print("单宁酸准备完成!")
    print(f"输出目录: {output_dir}")
    print(f"  PDB构象: {len(pdb_files)} 个")
    print(f"  PDBQT(柔性): {len(pdbqt_files)} 个")
    print(f"  PDBQT(刚性): {len(rigid_files)} 个")


if __name__ == '__main__':
    main()
