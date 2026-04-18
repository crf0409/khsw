"""
Step 3: ProDy ANM构象建模 — 替代MD模拟

使用各向异性网络模型(ANM)基于弹性网络理论生成蛋白构象集合。
通过温度缩放振幅和采样模式数来区分不同酸热处理条件。

原理:
  - ANM用弹簧网络近似蛋白Cα原子间相互作用
  - 低频简正模式对应大尺度集体运动（变性相关）
  - 振幅 ∝ sqrt(kT/eigenvalue)，温度越高振幅越大
  - 处理时间越长 → 采样更多模式 + 更大组合振幅

条件映射:
  80°C-4h: T_scale=1.18, n_modes=5,  amp_scale=1.0
  80°C-8h: T_scale=1.18, n_modes=10, amp_scale=1.5
  95°C-4h: T_scale=1.23, n_modes=5,  amp_scale=1.2
  95°C-8h: T_scale=1.23, n_modes=10, amp_scale=2.0

用法:
    python generate_conformations.py            # 生成所有条件的构象
    python generate_conformations.py --protein 3AUP  # 只处理指定蛋白
"""
import os
import sys
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROTEINS, CONDITIONS, DIRS, ensure_dirs

# ─── ANM参数 ───
ANM_PARAMS = {
    'cutoff': 15.0,        # Å，Cα网络截断距离
    'n_modes': 20,         # 计算的模式数
    'n_conformers': 50,    # 每个条件生成的构象数
    'n_keep': 10,          # 保留的代表性构象数
    'ref_temp': 300.0,     # 参考温度 (K)
    'seed': 42,
}

# 条件 → ANM参数映射（振幅放大以模拟显著变性）
CONDITION_ANM_MAP = {
    '80C_4h': {'temp_K': 353, 'n_modes_sample': 8,  'amp_scale': 8.0},
    '80C_8h': {'temp_K': 353, 'n_modes_sample': 15, 'amp_scale': 14.0},
    '95C_4h': {'temp_K': 368, 'n_modes_sample': 8,  'amp_scale': 10.0},
    '95C_8h': {'temp_K': 368, 'n_modes_sample': 15, 'amp_scale': 18.0},
}


def load_protein(protein_id):
    """加载pH 2.0质子化蛋白结构"""
    import prody

    # 优先使用pH 2.0处理后的结构
    pdb_file = os.path.join(DIRS['structures_prep'], f"{protein_id}_pH2.pdb")
    if not os.path.exists(pdb_file):
        # 回退到链提取的PDB
        pdb_file = os.path.join(
            DIRS['structures_prep'],
            f"{protein_id}_chain{PROTEINS[protein_id]['chain']}.pdb"
        )
    if not os.path.exists(pdb_file):
        raise FileNotFoundError(
            f"未找到 {protein_id} 的PDB文件，请先运行 fetch_structures.py 和 prepare_proteins.py"
        )

    print(f"  加载: {pdb_file}")
    structure = prody.parsePDB(pdb_file)
    calphas = structure.select('calpha')

    if calphas is None:
        raise ValueError(f"无法从 {pdb_file} 中选择Cα原子")

    print(f"  Cα原子数: {len(calphas)}")
    print(f"  残基范围: {calphas.getResnums()[0]} - {calphas.getResnums()[-1]}")

    return structure, calphas, pdb_file


def build_anm(calphas, cutoff=15.0, n_modes=20):
    """构建ANM模型并计算简正模式"""
    import prody

    print(f"\n  构建ANM (cutoff={cutoff}Å, n_modes={n_modes})...")
    anm = prody.ANM('protein')
    anm.buildHessian(calphas, cutoff=cutoff)
    anm.calcModes(n_modes=n_modes)

    # 模式信息
    eigenvalues = anm.getEigvals()
    print(f"  计算了 {len(eigenvalues)} 个模式")
    print(f"  特征值范围: {eigenvalues[0]:.4f} ~ {eigenvalues[-1]:.4f}")

    # 收集贡献度
    variances = 1.0 / eigenvalues
    total_var = variances.sum()
    cumulative = np.cumsum(variances / total_var) * 100

    print(f"  前5个模式累积贡献: {cumulative[4]:.1f}%")
    print(f"  前10个模式累积贡献: {cumulative[min(9, len(cumulative)-1)]:.1f}%")

    return anm


def generate_ensemble(calphas, anm, condition_key, n_conformers=50):
    """根据条件参数生成构象集合"""
    import prody

    params = CONDITION_ANM_MAP[condition_key]
    temp_K = params['temp_K']
    n_modes_sample = params['n_modes_sample']
    amp_scale = params['amp_scale']

    # 温度缩放因子
    temp_scale = np.sqrt(temp_K / ANM_PARAMS['ref_temp'])

    print(f"\n  条件: {condition_key}")
    print(f"    温度: {temp_K}K, T_scale={temp_scale:.3f}")
    print(f"    采样模式数: {n_modes_sample}")
    print(f"    振幅缩放: {amp_scale}")

    np.random.seed(ANM_PARAMS['seed'])

    coords_native = calphas.getCoords()
    n_atoms = len(coords_native)

    # 获取模式向量和特征值
    modes = []
    eigenvalues = anm.getEigvals()

    for i in range(min(n_modes_sample, len(eigenvalues))):
        mode_vector = anm.getEigvecs()[:, i].reshape(n_atoms, 3)
        eigval = eigenvalues[i]
        # 振幅: sqrt(kT / eigenvalue) * amp_scale * temp_scale
        amplitude = np.sqrt(1.0 / eigval) * temp_scale * amp_scale
        modes.append((mode_vector, amplitude))

    # 生成构象
    conformers = []
    for conf_idx in range(n_conformers):
        displacement = np.zeros_like(coords_native)
        for mode_vec, amp in modes:
            # 随机系数 (高斯分布)
            coeff = np.random.normal(0, amp)
            displacement += coeff * mode_vec

        new_coords = coords_native + displacement
        conformers.append(new_coords)

    conformers = np.array(conformers)

    # 计算RMSD分布
    rmsds = []
    for conf in conformers:
        diff = conf - coords_native
        rmsd = np.sqrt(np.mean(np.sum(diff**2, axis=1)))
        rmsds.append(rmsd)

    rmsds = np.array(rmsds)
    print(f"    生成 {n_conformers} 个构象")
    print(f"    RMSD范围: {rmsds.min():.2f} ~ {rmsds.max():.2f} Å")
    print(f"    平均RMSD: {rmsds.mean():.2f} Å")

    return conformers, rmsds


def select_representatives(conformers, rmsds, n_keep=10):
    """选择代表性构象（均匀覆盖RMSD范围）"""
    n_conformers = len(conformers)

    if n_conformers <= n_keep:
        return list(range(n_conformers))

    # 按RMSD排序，均匀选择
    sorted_indices = np.argsort(rmsds)
    step = len(sorted_indices) / n_keep
    selected = [sorted_indices[int(i * step)] for i in range(n_keep)]

    return selected


def save_conformers_pdb(structure, calphas, conformers, selected_indices,
                        protein_id, condition_key, output_dir):
    """将选定构象保存为全原子PDB"""
    import prody

    cond_dir = os.path.join(output_dir, f"{protein_id}_{condition_key}")
    os.makedirs(cond_dir, exist_ok=True)

    saved_files = []
    native_coords = calphas.getCoords()

    # 如果有全原子结构，用Cα位移来驱动全原子坐标
    all_atoms = structure.select('protein')
    if all_atoms is not None:
        all_coords_native = all_atoms.getCoords()
        ca_indices_in_protein = []
        for i, atom in enumerate(all_atoms):
            if atom.getName() == 'CA':
                ca_indices_in_protein.append(i)
        ca_indices_in_protein = np.array(ca_indices_in_protein)
    else:
        all_atoms = None

    for i, idx in enumerate(selected_indices):
        conf_coords = conformers[idx]
        rmsd = np.sqrt(np.mean(np.sum((conf_coords - native_coords)**2, axis=1)))

        pdb_file = os.path.join(cond_dir,
                                f"{protein_id}_{condition_key}_conf{i}.pdb")

        if all_atoms is not None and len(ca_indices_in_protein) == len(conf_coords):
            # 用Cα位移插值到全原子
            ca_displacement = conf_coords - native_coords
            all_new_coords = all_coords_native.copy()

            # 对每个残基，将Cα位移应用到该残基所有原子
            residue_map = {}
            for j, atom in enumerate(all_atoms):
                resnum = atom.getResnum()
                if resnum not in residue_map:
                    residue_map[resnum] = []
                residue_map[resnum].append(j)

            for ca_local_idx, ca_protein_idx in enumerate(ca_indices_in_protein):
                resnum = all_atoms[ca_protein_idx].getResnum()
                if resnum in residue_map:
                    for atom_idx in residue_map[resnum]:
                        all_new_coords[atom_idx] += ca_displacement[ca_local_idx]

            # 写入全原子PDB
            all_atoms_copy = all_atoms.copy()
            all_atoms_copy.setCoords(all_new_coords)
            prody.writePDB(pdb_file, all_atoms_copy)
        else:
            # 只保存Cα
            ca_copy = calphas.copy()
            ca_copy.setCoords(conf_coords)
            prody.writePDB(pdb_file, ca_copy)

        saved_files.append({
            'file': pdb_file,
            'rmsd_A': float(rmsd),
            'conf_index': int(idx),
        })

    print(f"    保存 {len(saved_files)} 个构象到 {cond_dir}")

    # OpenMM能量最小化消除空间碰撞
    saved_files = energy_minimize_conformers(saved_files, cond_dir)

    return saved_files, cond_dir


def energy_minimize_conformers(saved_files, cond_dir):
    """用OpenMM对ANM生成的构象进行能量最小化"""
    try:
        from pdbfixer import PDBFixer
        from openmm.app import PDBFile, ForceField, Modeller, NoCutoff, HBonds
        from openmm import LangevinMiddleIntegrator, unit

        print(f"    OpenMM能量最小化...")
        ff = ForceField('amber14/protein.ff14SB.xml', 'implicit/gbn2.xml')

        for info in saved_files:
            pdb_path = info['file']
            try:
                fixer = PDBFixer(filename=pdb_path)
                fixer.findMissingAtoms()
                fixer.addMissingAtoms()
                fixer.addMissingHydrogens(pH=2.0)

                system = ff.createSystem(fixer.topology,
                                         nonbondedMethod=NoCutoff,
                                         constraints=HBonds)
                integrator = LangevinMiddleIntegrator(
                    300*unit.kelvin, 1/unit.picosecond, 0.002*unit.picoseconds)

                from openmm.app import Simulation
                from openmm import Platform
                try:
                    platform = Platform.getPlatformByName('CUDA')
                    sim = Simulation(fixer.topology, system, integrator, platform)
                except:
                    sim = Simulation(fixer.topology, system, integrator)

                sim.context.setPositions(fixer.positions)
                sim.minimizeEnergy(maxIterations=500)

                state = sim.context.getState(getPositions=True, getEnergy=True)
                pe = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)

                with open(pdb_path, 'w') as f:
                    PDBFile.writeFile(fixer.topology, state.getPositions(), f)

                info['energy_kj'] = float(pe)
            except Exception as e:
                info['energy_kj'] = None
                # 保留原始构象

        n_ok = sum(1 for f in saved_files if f.get('energy_kj') is not None)
        print(f"    最小化成功: {n_ok}/{len(saved_files)}")

    except ImportError:
        print(f"    跳过能量最小化 (OpenMM不可用)")

    return saved_files


def analyze_conformations(calphas, conformers, selected_indices,
                           protein_id, condition_key, output_dir):
    """分析生成的构象"""

    native_coords = calphas.getCoords()
    n_residues = len(native_coords)

    selected_conformers = conformers[selected_indices]

    # Per-residue RMSF
    all_displacements = selected_conformers - native_coords[np.newaxis, :, :]
    rmsf = np.sqrt(np.mean(np.sum(all_displacements**2, axis=2), axis=0))

    # Rg for each conformer
    rg_values = []
    for conf in selected_conformers:
        center = conf.mean(axis=0)
        rg = np.sqrt(np.mean(np.sum((conf - center)**2, axis=1)))
        rg_values.append(rg)

    rg_native = np.sqrt(np.mean(np.sum(
        (native_coords - native_coords.mean(axis=0))**2, axis=1
    )))

    # RMSD分布
    rmsds = []
    for conf in selected_conformers:
        diff = conf - native_coords
        rmsd = np.sqrt(np.mean(np.sum(diff**2, axis=1)))
        rmsds.append(rmsd)

    analysis = {
        'protein': protein_id,
        'condition': condition_key,
        'n_conformers': len(selected_indices),
        'rmsf_per_residue': rmsf.tolist(),
        'rg_native_A': float(rg_native),
        'rg_mean_A': float(np.mean(rg_values)),
        'rg_std_A': float(np.std(rg_values)),
        'rmsd_mean_A': float(np.mean(rmsds)),
        'rmsd_std_A': float(np.std(rmsds)),
        'rmsd_max_A': float(np.max(rmsds)),
    }

    # 保存分析结果
    analysis_file = os.path.join(
        output_dir, f"{protein_id}_{condition_key}_analysis.json"
    )
    with open(analysis_file, 'w') as f:
        json.dump(analysis, f, indent=2)

    return analysis


def plot_mode_analysis(anm, calphas, protein_id, output_dir):
    """绘制模式分析图"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    eigenvalues = anm.getEigvals()
    n_modes = len(eigenvalues)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # (A) 特征值谱
    ax = axes[0]
    ax.bar(range(1, n_modes+1), eigenvalues, color='#1565C0')
    ax.set_xlabel('Mode Index')
    ax.set_ylabel('Eigenvalue')
    ax.set_title('ANM Eigenvalue Spectrum')

    # (B) 累积贡献
    ax = axes[1]
    variances = 1.0 / eigenvalues
    cumulative = np.cumsum(variances / variances.sum()) * 100
    ax.plot(range(1, n_modes+1), cumulative, 'o-', color='#E53935')
    ax.axhline(y=80, ls='--', color='gray', alpha=0.5)
    ax.set_xlabel('Number of Modes')
    ax.set_ylabel('Cumulative Variance (%)')
    ax.set_title('Mode Contribution')

    # (C) Per-residue 前3个模式的MSF
    ax = axes[2]
    residue_indices = calphas.getResnums()
    colors = ['#1565C0', '#E53935', '#43A047']
    for i in range(min(3, n_modes)):
        mode_vec = anm.getEigvecs()[:, i].reshape(-1, 3)
        msf = np.sum(mode_vec**2, axis=1) / eigenvalues[i]
        ax.plot(residue_indices, msf, color=colors[i],
                label=f'Mode {i+1}', linewidth=0.8)
    ax.set_xlabel('Residue Number')
    ax.set_ylabel('MSF (a.u.)')
    ax.set_title('Per-residue Mobility')
    ax.legend(fontsize=8)

    plt.suptitle(f'{protein_id} — ANM Mode Analysis', fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    fig_path = os.path.join(output_dir, f'{protein_id}_anm_modes.png')
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"  模式分析图: {fig_path}")


def plot_condition_comparison(all_analyses, protein_id, output_dir):
    """跨条件对比图"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    COLORS = {
        '80C_4h': '#2196F3', '80C_8h': '#0D47A1',
        '95C_4h': '#FF5722', '95C_8h': '#B71C1C',
    }
    LABELS = {k: v['label'] for k, v in CONDITIONS.items()}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 过滤当前蛋白的分析
    protein_analyses = {k: v for k, v in all_analyses.items()
                        if v['protein'] == protein_id}

    if not protein_analyses:
        plt.close()
        return

    cond_keys = sorted(protein_analyses.keys(), key=lambda x: x.split('_', 1)[1])

    # (A) RMSD柱状图
    ax = axes[0]
    means = [protein_analyses[k]['rmsd_mean_A'] for k in cond_keys]
    stds = [protein_analyses[k]['rmsd_std_A'] for k in cond_keys]
    colors = [COLORS.get(k.split('_', 1)[1], '#999') for k in cond_keys]
    labels = [LABELS.get(k.split('_', 1)[1], k) for k in cond_keys]
    x = range(len(cond_keys))
    ax.bar(x, means, yerr=stds, color=colors, capsize=5, edgecolor='black', linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel('RMSD from Native (Å)')
    ax.set_title('Structural Deviation')

    # (B) Rg柱状图
    ax = axes[1]
    rg_native = protein_analyses[cond_keys[0]]['rg_native_A']
    rg_means = [protein_analyses[k]['rg_mean_A'] for k in cond_keys]
    rg_stds = [protein_analyses[k]['rg_std_A'] for k in cond_keys]
    ax.axhline(y=rg_native, color='green', ls='--', label='Native', alpha=0.7)
    ax.bar(x, rg_means, yerr=rg_stds, color=colors, capsize=5,
           edgecolor='black', linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel('Radius of Gyration (Å)')
    ax.set_title('Compactness')
    ax.legend(fontsize=8)

    # (C) RMSF热图
    ax = axes[2]
    rmsf_data = []
    rmsf_labels = []
    for k in cond_keys:
        rmsf_data.append(protein_analyses[k]['rmsf_per_residue'])
        rmsf_labels.append(LABELS.get(k.split('_', 1)[1], k))

    min_len = min(len(r) for r in rmsf_data)
    rmsf_matrix = np.array([r[:min_len] for r in rmsf_data])

    im = ax.imshow(rmsf_matrix, aspect='auto', cmap='YlOrRd')
    ax.set_yticks(range(len(rmsf_labels)))
    ax.set_yticklabels(rmsf_labels)
    ax.set_xlabel('Residue Index')
    ax.set_title('Per-residue RMSF')
    plt.colorbar(im, ax=ax, label='RMSF (Å)')

    plt.suptitle(f'{protein_id} — Conformational Changes by Condition',
                 fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    fig_path = os.path.join(output_dir, f'{protein_id}_condition_comparison.png')
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"  条件对比图: {fig_path}")


def process_protein(protein_id, output_dir):
    """处理一个蛋白的完整ANM流程"""
    print(f"\n{'='*60}")
    print(f"ProDy ANM构象建模: {protein_id} ({PROTEINS[protein_id]['name']})")
    print(f"{'='*60}")

    # 1. 加载结构
    structure, calphas, pdb_file = load_protein(protein_id)

    # 2. 构建ANM
    anm = build_anm(calphas, cutoff=ANM_PARAMS['cutoff'],
                     n_modes=ANM_PARAMS['n_modes'])

    # 3. 模式分析图
    plot_mode_analysis(anm, calphas, protein_id, output_dir)

    # 4. 为每个条件生成构象
    all_analyses = {}

    for cond_key in CONDITIONS:
        conformers, rmsds = generate_ensemble(
            calphas, anm, cond_key,
            n_conformers=ANM_PARAMS['n_conformers']
        )

        # 选择代表性构象
        selected = select_representatives(
            conformers, rmsds,
            n_keep=ANM_PARAMS['n_keep']
        )

        # 保存PDB
        saved_files, cond_dir = save_conformers_pdb(
            structure, calphas, conformers, selected,
            protein_id, cond_key, output_dir
        )

        # 分析
        analysis = analyze_conformations(
            calphas, conformers, selected,
            protein_id, cond_key, output_dir
        )

        # 保存元信息（兼容下游聚类/对接脚本）
        meta = {
            'protein': protein_id,
            'condition': cond_key,
            'label': CONDITIONS[cond_key]['label'],
            'method': 'ProDy_ANM',
            'anm_params': CONDITION_ANM_MAP[cond_key],
            'centroids': [
                {
                    'cluster_id': i,
                    'cluster_size': 1,
                    'mean_intra_rmsd_nm': saved['rmsd_A'] / 10.0,
                    'pdb_file': saved['file'],
                }
                for i, saved in enumerate(saved_files[:3])  # 取前3个作为"聚类中心"
            ],
        }
        meta_file = os.path.join(cond_dir, 'cluster_meta.json')
        with open(meta_file, 'w') as f:
            json.dump(meta, f, indent=2, default=str)

        key = f"{protein_id}_{cond_key}"
        all_analyses[key] = analysis

        print(f"    RMSD: {analysis['rmsd_mean_A']:.2f} ± {analysis['rmsd_std_A']:.2f} Å")
        print(f"    Rg:   {analysis['rg_mean_A']:.2f} ± {analysis['rg_std_A']:.2f} Å "
              f"(native: {analysis['rg_native_A']:.2f} Å)")

    # 5. 跨条件对比
    plot_condition_comparison(all_analyses, protein_id, output_dir)

    return all_analyses


def main():
    ensure_dirs()

    parser = argparse.ArgumentParser()
    parser.add_argument('--protein', default=None, choices=list(PROTEINS.keys()))
    args = parser.parse_args()

    output_dir = DIRS.get('cluster_out',
                          os.path.join(os.path.dirname(os.path.dirname(
                              os.path.abspath(__file__))), '03_analysis', 'clusters'))
    os.makedirs(output_dir, exist_ok=True)

    all_results = {}

    for protein_id in PROTEINS:
        if args.protein and args.protein != protein_id:
            continue
        results = process_protein(protein_id, output_dir)
        all_results.update(results)

    # 保存全局汇总
    summary_file = os.path.join(output_dir, 'anm_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print("ANM构象建模完成!")
    print(f"  构象输出: {output_dir}")
    print(f"  汇总: {summary_file}")
    print(f"\n下一步: python 04_docking/prepare_receptor.py")


if __name__ == '__main__':
    main()
