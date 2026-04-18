"""
Step 2c: ESMFold结构预测 + pLDDT柔性分析

用途:
1. 从序列预测native结构，与PDB晶体结构比较
2. pLDDT分数识别本征柔性区域（预计最先在酸热处理下展开）
3. 可用于填补PDB缺失区域

注意: ESMFold只能预测native fold，不能预测变性构象
"""
import os
import sys
import json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROTEINS, DIRS, ensure_dirs


def load_sequence(pdb_id):
    """从FASTA文件加载序列"""
    fasta_file = os.path.join(DIRS['structures_prep'], f"{pdb_id}_sequence.fasta")
    if not os.path.exists(fasta_file):
        raise FileNotFoundError(f"序列文件不存在: {fasta_file}，请先运行 fetch_structures.py")

    sequence = ''
    with open(fasta_file, 'r') as f:
        for line in f:
            if not line.startswith('>'):
                sequence += line.strip()
    return sequence


def predict_esmfold(sequence, pdb_id, output_dir, device='cuda:0'):
    """使用ESMFold预测蛋白结构"""
    from transformers import AutoTokenizer, EsmForProteinFolding

    print(f"  加载ESMFold模型到 {device}...")
    tokenizer = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
    model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1")
    model = model.to(device)
    model.eval()

    print(f"  预测结构 (序列长度: {len(sequence)} aa)...")
    with torch.no_grad():
        inputs = tokenizer([sequence], return_tensors="pt",
                          add_special_tokens=False).to(device)
        outputs = model(**inputs)

    # 提取pLDDT分数 (per-residue confidence)
    plddt = outputs.plddt[0, 0, :len(sequence)].cpu().numpy()

    # 提取预测坐标并保存为PDB
    pdb_string = convert_outputs_to_pdb(outputs, sequence)

    output_pdb = os.path.join(output_dir, f"{pdb_id}_esmfold.pdb")
    with open(output_pdb, 'w') as f:
        f.write(pdb_string)
    print(f"  ESMFold结构保存: {output_pdb}")

    # 清理GPU内存
    del model, inputs, outputs
    torch.cuda.empty_cache()

    return plddt, output_pdb


def convert_outputs_to_pdb(outputs, sequence):
    """将ESMFold输出转换为PDB格式"""
    from transformers.models.esm.openfold_utils.protein import Protein, to_pdb

    # ESMFold输出包含atom37格式的坐标
    final_atom_positions = outputs.positions[-1][0].cpu().numpy()
    final_atom_mask = outputs.atom37_atom_exists[0].cpu().numpy()

    # 氨基酸序列转aatype
    restype_order = {
        'A': 0, 'R': 1, 'N': 2, 'D': 3, 'C': 4, 'Q': 5, 'E': 6,
        'G': 7, 'H': 8, 'I': 9, 'L': 10, 'K': 11, 'M': 12, 'F': 13,
        'P': 14, 'S': 15, 'T': 16, 'W': 17, 'Y': 18, 'V': 19
    }
    aatype = np.array([restype_order.get(aa, 20) for aa in sequence])

    protein = Protein(
        aatype=aatype,
        atom_positions=final_atom_positions[:len(sequence)],
        atom_mask=final_atom_mask[:len(sequence)],
        residue_index=np.arange(len(sequence)),
        b_factors=outputs.plddt[0, 0, :len(sequence)].cpu().numpy()[:, None].repeat(37, axis=1),
        chain_index=np.zeros(len(sequence), dtype=np.int32),
    )
    return to_pdb(protein)


def analyze_plddt(plddt, pdb_id, output_dir):
    """分析pLDDT分数，识别柔性区域"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # 统计
    mean_plddt = np.mean(plddt)
    low_confidence = np.where(plddt < 70)[0]
    very_low = np.where(plddt < 50)[0]

    print(f"\n  pLDDT分析:")
    print(f"    平均pLDDT: {mean_plddt:.1f}")
    print(f"    pLDDT < 70 (柔性区域): {len(low_confidence)} 个残基 "
          f"({100*len(low_confidence)/len(plddt):.1f}%)")
    print(f"    pLDDT < 50 (高度无序): {len(very_low)} 个残基")

    # 识别连续柔性区域
    if len(low_confidence) > 0:
        regions = find_continuous_regions(low_confidence)
        print(f"    柔性区域 (连续残基):")
        for start, end in regions[:10]:
            region_plddt = np.mean(plddt[start:end+1])
            print(f"      残基 {start+1}-{end+1} "
                  f"(长度 {end-start+1}, 平均pLDDT: {region_plddt:.1f})")

    # 绘制pLDDT图
    fig, ax = plt.subplots(figsize=(12, 4))
    residue_indices = np.arange(1, len(plddt) + 1)
    ax.plot(residue_indices, plddt, 'b-', linewidth=0.8)
    ax.fill_between(residue_indices, plddt, alpha=0.3)
    ax.axhline(y=70, color='orange', linestyle='--', alpha=0.7, label='pLDDT=70')
    ax.axhline(y=50, color='red', linestyle='--', alpha=0.7, label='pLDDT=50')
    ax.set_xlabel('Residue Index')
    ax.set_ylabel('pLDDT')
    ax.set_title(f'{pdb_id} ESMFold per-residue pLDDT')
    ax.set_ylim(0, 100)
    ax.legend()
    plt.tight_layout()

    fig_path = os.path.join(output_dir, f'{pdb_id}_plddt.png')
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"  pLDDT图: {fig_path}")

    # 保存pLDDT数据
    plddt_file = os.path.join(output_dir, f'{pdb_id}_plddt.json')
    with open(plddt_file, 'w') as f:
        json.dump({
            'pdb_id': pdb_id,
            'mean_plddt': float(mean_plddt),
            'per_residue': plddt.tolist(),
            'low_confidence_residues': low_confidence.tolist(),
        }, f, indent=2)

    return plddt


def find_continuous_regions(indices, gap=2):
    """找出连续残基区域"""
    if len(indices) == 0:
        return []
    regions = []
    start = indices[0]
    end = indices[0]
    for i in range(1, len(indices)):
        if indices[i] - indices[i-1] <= gap:
            end = indices[i]
        else:
            regions.append((start, end))
            start = indices[i]
            end = indices[i]
    regions.append((start, end))
    return regions


def compare_with_crystal(esmfold_pdb, crystal_pdb, pdb_id, output_dir):
    """比较ESMFold预测与PDB晶体结构"""
    from Bio.PDB import PDBParser, Superimposer

    parser = PDBParser(QUIET=True)
    esm_struct = parser.get_structure('esm', esmfold_pdb)
    crystal_struct = parser.get_structure('crystal', crystal_pdb)

    # 提取Cα原子
    esm_ca = []
    crystal_ca = []

    esm_residues = list(esm_struct.get_residues())
    crystal_residues = [r for r in crystal_struct.get_residues()
                        if r.get_id()[0] == ' ']

    # 取两个结构中较短的长度
    n_res = min(len(esm_residues), len(crystal_residues))

    for i in range(n_res):
        try:
            esm_ca.append(esm_residues[i]['CA'])
            crystal_ca.append(crystal_residues[i]['CA'])
        except KeyError:
            continue

    if len(esm_ca) >= 3:
        sup = Superimposer()
        sup.set_atoms(crystal_ca, esm_ca)
        rmsd = sup.rms
        print(f"\n  ESMFold vs 晶体结构 (Cα RMSD): {rmsd:.2f} Å")
        print(f"    比对残基数: {len(esm_ca)}")

        # 保存比较结果
        result = {
            'pdb_id': pdb_id,
            'ca_rmsd': float(rmsd),
            'n_aligned_residues': len(esm_ca),
            'n_esm_residues': len(esm_residues),
            'n_crystal_residues': len(crystal_residues),
        }
        result_file = os.path.join(output_dir, f'{pdb_id}_comparison.json')
        with open(result_file, 'w') as f:
            json.dump(result, f, indent=2)
    else:
        print("  警告: Cα原子不足，无法比对")


def main():
    ensure_dirs()

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    for pdb_id, info in PROTEINS.items():
        print(f"\n{'='*60}")
        print(f"ESMFold预测: {pdb_id} ({info['name']})")
        print(f"{'='*60}")

        # 加载序列
        try:
            sequence = load_sequence(pdb_id)
        except FileNotFoundError as e:
            print(f"  跳过: {e}")
            continue

        print(f"  序列长度: {len(sequence)} aa")

        # ESMFold预测
        plddt, esm_pdb = predict_esmfold(
            sequence, pdb_id, DIRS['esmfold_out'], device
        )

        # pLDDT分析
        analyze_plddt(plddt, pdb_id, DIRS['esmfold_out'])

        # 与晶体结构比较
        crystal_pdb = os.path.join(
            DIRS['structures_prep'],
            f"{pdb_id}_chain{info['chain']}.pdb"
        )
        if os.path.exists(crystal_pdb):
            compare_with_crystal(esm_pdb, crystal_pdb, pdb_id, DIRS['esmfold_out'])

    print(f"\n{'='*60}")
    print("ESMFold分析完成!")
    print(f"输出目录: {DIRS['esmfold_out']}")


if __name__ == '__main__':
    main()
