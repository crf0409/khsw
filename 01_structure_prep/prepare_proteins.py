"""
Step 2b: PDBFixer清理 + pH 2.0质子化处理
关键脚本: 正确的质子化状态直接影响MD模拟结果

pH 2.0下:
  - Asp (pKa ~3.65) → ASH (质子化，中性)
  - Glu (pKa ~4.25) → GLH (质子化，中性)
  - His (pKa ~6.0)  → HIP (双质子化，+1)
  - C-末端 → COOH (质子化)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROTEINS, DIRS, MD_PARAMS, ensure_dirs


def prepare_protein(pdb_file, output_native, output_ph2, protein_id):
    """
    清理PDB结构并生成两个版本:
    1. native (pH 7): 标准质子化
    2. pH 2.0: Asp/Glu/His全部质子化
    """
    from pdbfixer import PDBFixer
    from openmm.app import PDBFile

    print(f"\n--- 处理 {protein_id} ---")

    # ─── 加载和修复 ───
    print("[1] PDBFixer加载与修复...")
    fixer = PDBFixer(filename=pdb_file)

    # 查找并修复缺失残基
    fixer.findMissingResidues()
    missing_res = fixer.missingResidues
    if missing_res:
        print(f"  缺失残基: {len(missing_res)} 处")
        for key, val in list(missing_res.items())[:5]:
            print(f"    链 {key[0].id} 位置 {key[1]}: {val}")
        # 只修复内部缺失，不补末端
        keys_to_remove = []
        for key in missing_res:
            chain = key[0]
            residues = list(chain.residues())
            if key[1] == 0 or key[1] == len(residues):
                keys_to_remove.append(key)
        for key in keys_to_remove:
            del fixer.missingResidues[key]
    else:
        print("  无缺失残基")

    # 查找并添加缺失原子
    fixer.findMissingAtoms()
    n_missing_atoms = sum(len(v) for v in fixer.missingAtoms.values())
    n_missing_terminals = sum(len(v) for v in fixer.missingTerminals.values())
    print(f"  缺失原子: {n_missing_atoms}, 缺失末端: {n_missing_terminals}")
    fixer.addMissingAtoms()

    # ─── Native结构 (pH 7) ───
    print("\n[2] 生成native结构 (pH 7.0)...")
    fixer.addMissingHydrogens(pH=7.0)

    with open(output_native, 'w') as f:
        PDBFile.writeFile(fixer.topology, fixer.positions, f)
    print(f"  保存: {output_native}")

    # 统计残基
    count_residues(fixer.topology, "native")

    # ─── pH 2.0结构 ───
    print(f"\n[3] 生成pH 2.0质子化结构...")
    # 重新加载以获得干净的起点
    fixer2 = PDBFixer(filename=pdb_file)
    fixer2.findMissingResidues()
    # 同样只修复内部缺失
    keys_to_remove = []
    for key in fixer2.missingResidues:
        chain = key[0]
        residues = list(chain.residues())
        if key[1] == 0 or key[1] == len(residues):
            keys_to_remove.append(key)
    for key in keys_to_remove:
        del fixer2.missingResidues[key]
    fixer2.findMissingAtoms()
    fixer2.addMissingAtoms()

    # pH 2.0: PDBFixer自动根据pH设定质子化状态
    fixer2.addMissingHydrogens(pH=MD_PARAMS['ph'])

    with open(output_ph2, 'w') as f:
        PDBFile.writeFile(fixer2.topology, fixer2.positions, f)
    print(f"  保存: {output_ph2}")

    # 统计并验证质子化
    count_residues(fixer2.topology, f"pH {MD_PARAMS['ph']}")
    verify_protonation(fixer2.topology)


def count_residues(topology, label):
    """统计残基和原子数"""
    n_residues = sum(1 for r in topology.residues()
                     if r.name not in ('HOH', 'WAT', 'NA', 'CL'))
    n_atoms = sum(1 for a in topology.atoms())
    n_water = sum(1 for r in topology.residues() if r.name in ('HOH', 'WAT'))
    print(f"  [{label}] 残基: {n_residues}, 原子: {n_atoms}, 水: {n_water}")


def verify_protonation(topology):
    """验证pH 2.0下关键残基的质子化状态"""
    asp_count = glu_count = his_count = 0
    ash_count = glh_count = hip_count = 0

    for residue in topology.residues():
        name = residue.name
        if name == 'ASP':
            asp_count += 1
        elif name == 'ASH':
            ash_count += 1
        elif name == 'GLU':
            glu_count += 1
        elif name == 'GLH':
            glh_count += 1
        elif name == 'HIS':
            his_count += 1
        elif name == 'HIP':
            hip_count += 1
        elif name == 'HIE':
            his_count += 1
        elif name == 'HID':
            his_count += 1

    print(f"\n  质子化验证 (pH 2.0):")
    print(f"    Asp: {asp_count} 未质子化 + {ash_count} 质子化(ASH)")
    print(f"    Glu: {glu_count} 未质子化 + {glh_count} 质子化(GLH)")
    print(f"    His: {his_count} 未质子化 + {hip_count} 双质子化(HIP)")

    if asp_count > 0 or glu_count > 0:
        print(f"  ⚠ 警告: pH 2.0下仍有 {asp_count} Asp / {glu_count} Glu 未质子化")
        print(f"    PDBFixer的addMissingHydrogens(pH=2.0)应已处理")
        print(f"    若问题持续，需手动修改残基名为ASH/GLH")


def main():
    ensure_dirs()

    for pdb_id, info in PROTEINS.items():
        chain_pdb = os.path.join(
            DIRS['structures_prep'],
            f"{pdb_id}_chain{info['chain']}.pdb"
        )
        if not os.path.exists(chain_pdb):
            print(f"错误: 未找到 {chain_pdb}，请先运行 fetch_structures.py")
            continue

        output_native = os.path.join(
            DIRS['structures_prep'],
            f"{pdb_id}_native.pdb"
        )
        output_ph2 = os.path.join(
            DIRS['structures_prep'],
            f"{pdb_id}_pH2.pdb"
        )
        prepare_protein(chain_pdb, output_native, output_ph2, pdb_id)

    print(f"\n{'='*60}")
    print("蛋白质准备完成!")
    print(f"输出目录: {DIRS['structures_prep']}")


if __name__ == '__main__':
    main()
