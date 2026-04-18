"""
Step 5a: 准备对接受体
- 将聚类中心构象转换为PDBQT格式
- 同时准备native结构作为对照
"""
import os
import sys
import json
import subprocess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROTEINS, CONDITIONS, DIRS, ensure_dirs


def pdb_to_pdbqt_meeko(pdb_file, pdbqt_file):
    """使用Meeko将受体PDB转换为PDBQT"""
    try:
        from meeko import PDBQTMolecule, RDKitMolCreate
        # Meeko主要用于配体, 受体PDBQT用简单方法
        raise ImportError("Use simple method for receptor")
    except ImportError:
        pass

    # 简单方法: 为受体PDB添加PDBQT格式所需的信息
    # Vina的Python接口可以直接接受PDB格式的受体
    # 但如果需要PDBQT，使用以下简易转换
    return convert_pdb_to_pdbqt_simple(pdb_file, pdbqt_file)


def convert_pdb_to_pdbqt_simple(pdb_file, pdbqt_file):
    """简易PDB→PDBQT转换（受体用）

    受体PDBQT本质上是PDB + 部分电荷列。
    对于Vina对接，受体的PDBQT可以较简单处理。
    """
    # 尝试用obabel
    try:
        result = subprocess.run(
            ['obabel', pdb_file, '-O', pdbqt_file, '-xr'],
            capture_output=True, text=True
        )
        if os.path.exists(pdbqt_file) and os.path.getsize(pdbqt_file) > 0:
            return True
    except FileNotFoundError:
        pass

    # 回退: 手动转换（简化版，适用于Vina）
    atom_types = {
        'C': 'C', 'CA': 'C', 'CB': 'C', 'CG': 'C', 'CD': 'C',
        'CE': 'C', 'CZ': 'C', 'CH': 'C',
        'N': 'NA', 'NE': 'NA', 'NH': 'N', 'NZ': 'N', 'ND': 'NA',
        'O': 'OA', 'OG': 'OA', 'OD': 'OA', 'OE': 'OA', 'OH': 'OA',
        'S': 'SA', 'SD': 'SA', 'SG': 'SA',
        'H': 'HD',
    }

    with open(pdb_file, 'r') as fin, open(pdbqt_file, 'w') as fout:
        for line in fin:
            if line.startswith(('ATOM', 'HETATM')):
                atom_name = line[12:16].strip()
                element = line[76:78].strip() if len(line) > 76 else atom_name[0]

                # 确定AutoDock原子类型
                ad_type = atom_types.get(atom_name, atom_types.get(element, 'C'))

                # PDBQT格式: 在原PDB行基础上加入部分电荷和原子类型
                # 列70-76: 部分电荷, 列77-79: 原子类型
                pdb_line = line[:54]
                # 补齐到54列
                pdb_line = pdb_line.ljust(54)
                # 添加占位的部分电荷(0.000)和原子类型
                pdbqt_line = f"{pdb_line}  0.00  0.000    {ad_type:>2s}\n"
                fout.write(pdbqt_line)
            elif line.startswith(('TER', 'END')):
                fout.write(line)

    return os.path.exists(pdbqt_file)


def prepare_all_receptors():
    """准备所有受体"""
    output_dir = DIRS['docking_out']
    receptor_dir = os.path.join(output_dir, 'receptors')
    os.makedirs(receptor_dir, exist_ok=True)

    receptor_files = {}

    for protein_id in PROTEINS:
        print(f"\n--- {protein_id} ---")

        # 1. Native受体
        native_pdb = os.path.join(DIRS['structures_prep'], f"{protein_id}_native.pdb")
        if os.path.exists(native_pdb):
            native_pdbqt = os.path.join(
                receptor_dir, f"{protein_id}_native.pdbqt"
            )
            pdb_to_pdbqt_meeko(native_pdb, native_pdbqt)
            receptor_files[f"{protein_id}_native"] = {
                'pdb': native_pdb,
                'pdbqt': native_pdbqt,
            }
            print(f"  Native: {native_pdbqt}")

        # 2. 各条件的聚类中心
        for cond_key in CONDITIONS:
            cond = CONDITIONS[cond_key]
            cluster_dir = os.path.join(
                DIRS['cluster_out'], f"{protein_id}_{cond_key}"
            )

            if not os.path.exists(cluster_dir):
                continue

            meta_file = os.path.join(cluster_dir, 'cluster_meta.json')
            if not os.path.exists(meta_file):
                continue

            with open(meta_file, 'r') as f:
                meta = json.load(f)

            for i, centroid in enumerate(meta['centroids']):
                cluster_pdb = centroid['pdb_file']
                if not os.path.exists(cluster_pdb):
                    continue

                key = f"{protein_id}_{cond_key}_c{i}"
                pdbqt_file = os.path.join(receptor_dir, f"{key}.pdbqt")
                pdb_to_pdbqt_meeko(cluster_pdb, pdbqt_file)

                receptor_files[key] = {
                    'pdb': cluster_pdb,
                    'pdbqt': pdbqt_file,
                    'condition': cond_key,
                    'cluster_id': i,
                }
                print(f"  {cond_key} cluster {i}: {pdbqt_file}")

    # 保存受体清单
    manifest_file = os.path.join(receptor_dir, 'receptor_manifest.json')
    with open(manifest_file, 'w') as f:
        json.dump(receptor_files, f, indent=2, default=str)

    print(f"\n受体准备完成: {len(receptor_files)} 个")
    print(f"清单: {manifest_file}")

    return receptor_files


def main():
    ensure_dirs()
    prepare_all_receptors()


if __name__ == '__main__':
    main()
