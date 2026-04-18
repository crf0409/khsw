"""
Step 4a: MD轨迹分析
对每条轨迹计算: RMSD, Rg, SASA, 二级结构, native接触, RMSF, 氢键

用法:
    python analyze_trajectory.py                    # 分析所有轨迹
    python analyze_trajectory.py --sim 3AUP_353K    # 分析指定模拟
"""
import os
import sys
import argparse
import json
import numpy as np
import pickle

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROTEINS, SIMULATIONS, DIRS, MD_PARAMS, ensure_dirs


def find_trajectories():
    """查找所有可用的模拟轨迹"""
    traj_dir = DIRS['md_trajectories']
    trajectories = {}

    for sim_name, params in SIMULATIONS.items():
        protein = params['protein']
        temp = params['temp_K']
        dur = params['duration_ns']
        folder = f"{protein}_{temp}K_{dur}ns"
        dcd = os.path.join(traj_dir, folder, 'production.dcd')
        pdb = os.path.join(DIRS['md_systems'], protein, 'init.pdb')

        if os.path.exists(dcd) and os.path.exists(pdb):
            trajectories[folder] = {
                'dcd': dcd,
                'topology': pdb,
                'protein': protein,
                'temp_K': temp,
                'duration_ns': dur,
                'output_dir': os.path.join(traj_dir, folder),
            }
    return trajectories


def load_trajectory(traj_info):
    """加载轨迹"""
    import mdtraj as md

    print(f"  加载轨迹: {traj_info['dcd']}")
    traj = md.load(traj_info['dcd'], top=traj_info['topology'])
    print(f"  帧数: {traj.n_frames}, 原子数: {traj.n_atoms}")

    # 提取蛋白原子（去除水和离子）
    protein_idx = traj.topology.select('protein')
    traj_protein = traj.atom_slice(protein_idx)
    print(f"  蛋白原子: {len(protein_idx)}")

    # Cα原子索引（在蛋白子轨迹中的索引）
    ca_idx = traj_protein.topology.select('name CA')
    print(f"  Cα原子: {len(ca_idx)}")

    return traj, traj_protein, ca_idx


def compute_rmsd(traj_protein, ca_idx):
    """计算Cα RMSD (相对第一帧/native)"""
    import mdtraj as md

    rmsd = md.rmsd(traj_protein, traj_protein, 0, atom_indices=ca_idx)
    return rmsd  # nm


def compute_rg(traj_protein):
    """计算回转半径"""
    import mdtraj as md

    rg = md.compute_rg(traj_protein)
    return rg  # nm


def compute_sasa(traj_protein, stride=10):
    """计算溶剂可及面积 (每stride帧采样一次以节省时间)"""
    import mdtraj as md

    print(f"    计算SASA (每{stride}帧)...")
    traj_sampled = traj_protein[::stride]
    sasa = md.shrake_rupley(traj_sampled, mode='residue')
    total_sasa = sasa.sum(axis=1)

    # 疏水残基SASA
    hydrophobic_res = {'ALA', 'VAL', 'LEU', 'ILE', 'MET', 'PHE', 'TRP', 'PRO'}
    hydro_idx = []
    for i, res in enumerate(traj_sampled.topology.residues):
        if res.name in hydrophobic_res:
            hydro_idx.append(i)

    hydro_sasa = sasa[:, hydro_idx].sum(axis=1) if hydro_idx else np.zeros(len(sasa))

    return total_sasa, hydro_sasa  # nm²


def compute_secondary_structure(traj_protein, stride=10):
    """DSSP二级结构分析"""
    import mdtraj as md

    print(f"    计算DSSP二级结构 (每{stride}帧)...")
    traj_sampled = traj_protein[::stride]
    ss = md.compute_dssp(traj_sampled, simplified=True)

    # H=螺旋, E=折叠, C=卷曲
    helix_frac = (ss == 'H').mean(axis=1)
    sheet_frac = (ss == 'E').mean(axis=1)
    coil_frac = (ss == 'C').mean(axis=1)

    return helix_frac, sheet_frac, coil_frac, ss


def compute_native_contacts(traj_protein, ca_idx, cutoff=0.8):
    """计算native接触分数 (Q值)"""
    import mdtraj as md

    # Native接触: 第一帧中Cα距离<cutoff nm的残基对
    native = traj_protein[0]
    distances_native = md.compute_contacts(
        native, contacts='all', scheme='ca'
    )
    pairs = distances_native[1]
    native_dists = distances_native[0][0]

    # 筛选native接触（排除相邻残基）
    contact_mask = (native_dists < cutoff)
    native_pairs = pairs[contact_mask]

    if len(native_pairs) == 0:
        return np.ones(traj_protein.n_frames)

    # 计算每帧的Q值
    q_values = []
    for frame_idx in range(traj_protein.n_frames):
        dists = md.compute_contacts(
            traj_protein[frame_idx], contacts=native_pairs, scheme='ca'
        )[0][0]
        # 使用soft cutoff
        q = np.mean(1.0 / (1.0 + np.exp(5.0 * (dists - 1.2 * native_dists[contact_mask]))))
        q_values.append(q)

    return np.array(q_values)


def compute_rmsf(traj_protein, ca_idx):
    """计算per-residue RMSF"""
    import mdtraj as md

    rmsf = md.rmsf(traj_protein, traj_protein, 0, atom_indices=ca_idx)
    return rmsf  # nm


def compute_hbonds(traj_protein, stride=50):
    """计算蛋白内氢键数目"""
    import mdtraj as md

    print(f"    计算氢键 (每{stride}帧)...")
    n_hbonds = []
    for i in range(0, traj_protein.n_frames, stride):
        hbonds = md.baker_hubbard(traj_protein[i], freq=0.0)
        n_hbonds.append(len(hbonds))

    return np.array(n_hbonds)


def analyze_one_trajectory(sim_name, traj_info):
    """对一条轨迹执行完整分析"""
    print(f"\n{'='*60}")
    print(f"分析轨迹: {sim_name}")
    print(f"  蛋白: {traj_info['protein']}, "
          f"温度: {traj_info['temp_K']}K, "
          f"时长: {traj_info['duration_ns']}ns")
    print(f"{'='*60}")

    # 加载
    traj, traj_protein, ca_idx = load_trajectory(traj_info)

    results = {
        'sim_name': sim_name,
        'protein': traj_info['protein'],
        'temp_K': traj_info['temp_K'],
        'duration_ns': traj_info['duration_ns'],
        'n_frames': traj_protein.n_frames,
        'time_ps': (np.arange(traj_protein.n_frames)
                    * MD_PARAMS['report_interval_ps']).tolist(),
    }

    # RMSD
    print("\n  [1/7] RMSD...")
    rmsd = compute_rmsd(traj_protein, ca_idx)
    results['rmsd_nm'] = rmsd.tolist()
    print(f"    最终RMSD: {rmsd[-1]:.3f} nm ({rmsd[-1]*10:.2f} Å)")

    # Rg
    print("  [2/7] Radius of Gyration...")
    rg = compute_rg(traj_protein)
    results['rg_nm'] = rg.tolist()
    print(f"    初始Rg: {rg[0]:.3f} nm, 最终Rg: {rg[-1]:.3f} nm")

    # SASA
    print("  [3/7] SASA...")
    sasa_stride = max(1, traj_protein.n_frames // 200)
    total_sasa, hydro_sasa = compute_sasa(traj_protein, stride=sasa_stride)
    results['total_sasa_nm2'] = total_sasa.tolist()
    results['hydrophobic_sasa_nm2'] = hydro_sasa.tolist()
    results['sasa_stride'] = sasa_stride
    print(f"    初始SASA: {total_sasa[0]:.1f} nm², 最终: {total_sasa[-1]:.1f} nm²")

    # 二级结构
    print("  [4/7] Secondary Structure...")
    ss_stride = max(1, traj_protein.n_frames // 200)
    helix, sheet, coil, ss_matrix = compute_secondary_structure(
        traj_protein, stride=ss_stride
    )
    results['helix_fraction'] = helix.tolist()
    results['sheet_fraction'] = sheet.tolist()
    results['coil_fraction'] = coil.tolist()
    results['ss_stride'] = ss_stride
    print(f"    初始: H={helix[0]:.3f} E={sheet[0]:.3f} C={coil[0]:.3f}")
    print(f"    最终: H={helix[-1]:.3f} E={sheet[-1]:.3f} C={coil[-1]:.3f}")

    # Native接触
    print("  [5/7] Native Contacts (Q-value)...")
    q_values = compute_native_contacts(traj_protein, ca_idx)
    results['q_values'] = q_values.tolist()
    print(f"    初始Q: {q_values[0]:.3f}, 最终Q: {q_values[-1]:.3f}")

    # RMSF
    print("  [6/7] Per-residue RMSF...")
    rmsf = compute_rmsf(traj_protein, ca_idx)
    results['rmsf_nm'] = rmsf.tolist()
    print(f"    平均RMSF: {rmsf.mean():.3f} nm, 最大: {rmsf.max():.3f} nm")

    # 氢键
    print("  [7/7] Hydrogen Bonds...")
    hb_stride = max(1, traj_protein.n_frames // 100)
    n_hbonds = compute_hbonds(traj_protein, stride=hb_stride)
    results['n_hbonds'] = n_hbonds.tolist()
    results['hbond_stride'] = hb_stride
    print(f"    初始氢键: {n_hbonds[0]}, 最终: {n_hbonds[-1]}")

    # ─── 汇总统计 ───
    # 4h条件: 前100ns（前半段帧）; 8h条件: 全程200ns
    half_idx = traj_protein.n_frames // 2

    summary = {
        'native': {
            'rmsd_nm': float(rmsd[0]),
            'rg_nm': float(rg[0]),
            'helix_frac': float(helix[0]),
            'sheet_frac': float(sheet[0]),
        },
        '4h_endpoint': {
            'rmsd_nm': float(rmsd[half_idx]),
            'rg_nm': float(rg[half_idx]),
            'helix_frac': float(helix[len(helix)//2]) if len(helix) > 1 else float(helix[0]),
            'sheet_frac': float(sheet[len(sheet)//2]) if len(sheet) > 1 else float(sheet[0]),
            'q_value': float(q_values[half_idx]),
        },
        '8h_endpoint': {
            'rmsd_nm': float(rmsd[-1]),
            'rg_nm': float(rg[-1]),
            'helix_frac': float(helix[-1]),
            'sheet_frac': float(sheet[-1]),
            'q_value': float(q_values[-1]),
        },
    }
    results['summary'] = summary

    # 保存结果
    output_file = os.path.join(DIRS['analysis_out'], f'{sim_name}_analysis.json')
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  结果保存: {output_file}")

    return results


def main():
    ensure_dirs()

    parser = argparse.ArgumentParser()
    parser.add_argument('--sim', default=None,
                        help='指定模拟名称 (如 3AUP_353K_200ns)')
    args = parser.parse_args()

    trajectories = find_trajectories()

    if not trajectories:
        print("未找到可分析的轨迹文件。请先运行MD模拟。")
        print(f"轨迹目录: {DIRS['md_trajectories']}")
        return

    print(f"找到 {len(trajectories)} 条轨迹:")
    for name in sorted(trajectories.keys()):
        print(f"  - {name}")

    if args.sim:
        if args.sim in trajectories:
            analyze_one_trajectory(args.sim, trajectories[args.sim])
        else:
            print(f"未找到轨迹: {args.sim}")
    else:
        for sim_name in sorted(trajectories.keys()):
            analyze_one_trajectory(sim_name, trajectories[sim_name])

    print(f"\n{'='*60}")
    print("轨迹分析完成!")
    print(f"结果目录: {DIRS['analysis_out']}")


if __name__ == '__main__':
    main()
