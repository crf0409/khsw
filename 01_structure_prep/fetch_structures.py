"""
Step 2a: 从PDB下载蛋白结构 + 提取目标链 + PROPKA pKa分析
"""
import os
import sys
import subprocess
from Bio.PDB import PDBList, PDBParser, PDBIO, Select

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROTEINS, DIRS, ensure_dirs


class ChainSelect(Select):
    """选择指定链"""
    def __init__(self, chain_id):
        self.chain_id = chain_id

    def accept_chain(self, chain):
        return chain.get_id() == self.chain_id

    def accept_residue(self, residue):
        # 排除水分子和杂原子（保留标准氨基酸）
        hetflag = residue.get_id()[0]
        return hetflag == ' '


def download_pdb(pdb_id, output_dir):
    """从RCSB PDB下载结构"""
    pdbl = PDBList()
    filename = pdbl.retrieve_pdb_file(
        pdb_id,
        pdir=output_dir,
        file_format='pdb',
        overwrite=True
    )
    # PDBList下载的文件名格式为 pdb{id}.ent，重命名
    target = os.path.join(output_dir, f'{pdb_id}.pdb')
    if os.path.exists(filename):
        os.rename(filename, target)
        print(f"  下载完成: {target}")
    return target


def extract_chain(pdb_file, chain_id, output_file):
    """提取指定链并去除水/杂原子"""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('protein', pdb_file)

    io = PDBIO()
    io.set_structure(structure)
    io.save(output_file, ChainSelect(chain_id))
    print(f"  提取链 {chain_id}: {output_file}")

    # 打印链信息
    model = structure[0]
    chain = model[chain_id]
    residues = [r for r in chain.get_residues() if r.get_id()[0] == ' ']
    print(f"  残基数: {len(residues)}")
    print(f"  序列范围: {residues[0].get_id()[1]} - {residues[-1].get_id()[1]}")
    return residues


def extract_sequence(residues):
    """从残基列表提取氨基酸序列"""
    three_to_one = {
        'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
        'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
        'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
        'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
    }
    seq = ''
    for r in residues:
        resname = r.get_resname().strip()
        seq += three_to_one.get(resname, 'X')
    return seq


def run_propka(pdb_file, output_dir):
    """运行PROPKA计算各残基pKa"""
    out_prefix = os.path.splitext(os.path.basename(pdb_file))[0]
    try:
        result = subprocess.run(
            ['propka3', pdb_file],
            capture_output=True, text=True, cwd=output_dir
        )
        pka_file = os.path.join(output_dir, f'{out_prefix}.pka')
        if os.path.exists(pka_file):
            print(f"  PROPKA输出: {pka_file}")
            parse_propka_results(pka_file)
        else:
            # propka可能把输出放在当前目录
            alt_pka = f'{out_prefix}.pka'
            if os.path.exists(alt_pka):
                os.rename(alt_pka, pka_file)
                print(f"  PROPKA输出: {pka_file}")
                parse_propka_results(pka_file)
            else:
                print(f"  PROPKA警告: 未找到输出文件")
                print(f"  stdout: {result.stdout[:500]}")
                print(f"  stderr: {result.stderr[:500]}")
    except FileNotFoundError:
        print("  PROPKA未安装，跳过pKa分析（pH 2.0下将对所有Asp/Glu/His质子化）")


def parse_propka_results(pka_file):
    """解析PROPKA结果，列出在pH 2.0下需要质子化的残基"""
    ph = 2.0
    protonatable = {'ASP', 'GLU', 'HIS'}
    results = []

    with open(pka_file, 'r') as f:
        in_summary = False
        for line in f:
            if 'SUMMARY OF THIS PREDICTION' in line:
                in_summary = True
                continue
            if in_summary and line.strip().startswith(('-', '=')):
                continue
            if in_summary and line.strip() == '':
                if results:
                    break
                continue
            if in_summary:
                parts = line.split()
                if len(parts) >= 4:
                    resname = parts[0]
                    try:
                        resnum = int(parts[1])
                        chain = parts[2]
                        pka = float(parts[3])
                        if resname in protonatable:
                            protonated = 'YES' if pka > ph else 'NO'
                            results.append((resname, resnum, chain, pka, protonated))
                    except (ValueError, IndexError):
                        continue

    if results:
        print(f"\n  pH {ph} 下质子化状态:")
        print(f"  {'残基':<6} {'编号':<6} {'链':<4} {'pKa':<8} {'质子化'}")
        print(f"  {'-'*36}")
        n_protonated = sum(1 for r in results if r[4] == 'YES')
        # 只显示前10个和统计
        for r in results[:10]:
            print(f"  {r[0]:<6} {r[1]:<6} {r[2]:<4} {r[3]:<8.2f} {r[4]}")
        if len(results) > 10:
            print(f"  ... 共 {len(results)} 个可质子化残基")
        print(f"  在 pH {ph} 下需质子化: {n_protonated}/{len(results)}")


def main():
    ensure_dirs()

    for pdb_id, info in PROTEINS.items():
        print(f"\n{'='*60}")
        print(f"处理 {pdb_id} ({info['name']}, {info['type']})")
        print(f"{'='*60}")

        # 1. 下载PDB
        print(f"\n[1] 下载PDB结构...")
        raw_pdb = download_pdb(pdb_id, DIRS['structures_raw'])

        # 2. 提取目标链
        print(f"\n[2] 提取链 {info['chain']}...")
        chain_pdb = os.path.join(
            DIRS['structures_prep'],
            f"{pdb_id}_chain{info['chain']}.pdb"
        )
        residues = extract_chain(raw_pdb, info['chain'], chain_pdb)

        # 3. 提取序列并保存
        print(f"\n[3] 提取氨基酸序列...")
        sequence = extract_sequence(residues)
        seq_file = os.path.join(DIRS['structures_prep'], f"{pdb_id}_sequence.fasta")
        with open(seq_file, 'w') as f:
            f.write(f">{pdb_id}_{info['chain']} {info['name']}\n")
            # 每行80个字符
            for i in range(0, len(sequence), 80):
                f.write(sequence[i:i+80] + '\n')
        print(f"  序列长度: {len(sequence)} aa")
        print(f"  保存至: {seq_file}")

        # 4. PROPKA分析
        print(f"\n[4] PROPKA pKa分析...")
        run_propka(chain_pdb, DIRS['structures_prep'])

    print(f"\n{'='*60}")
    print("所有结构获取完成!")
    print(f"原始PDB: {DIRS['structures_raw']}")
    print(f"处理后PDB: {DIRS['structures_prep']}")


if __name__ == '__main__':
    main()
