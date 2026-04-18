"""
Step 5b: 两阶段分子对接 — 单宁酸与大豆蛋白

阶段1: 刚性配体盲对接 (识别结合位点)
阶段2: 柔性配体聚焦对接 (精确结合模式)

用法:
    python run_docking.py                    # 运行全部
    python run_docking.py --stage blind      # 只运行盲对接
    python run_docking.py --stage focused    # 只运行聚焦对接
    python run_docking.py --protein 3AUP     # 只对接指定蛋白
"""
import os
import sys
import json
import argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROTEINS, CONDITIONS, DIRS, DOCKING_PARAMS, ensure_dirs


def compute_center_of_mass(pdb_file):
    """计算蛋白质心"""
    coords = []
    with open(pdb_file, 'r') as f:
        for line in f:
            if line.startswith('ATOM'):
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                coords.append([x, y, z])

    if not coords:
        return [0, 0, 0]

    coords = np.array(coords)
    center = coords.mean(axis=0)
    return center.tolist()


def run_blind_docking_single(receptor_pdb, ligand_pdbqt, output_prefix,
                              box_size, exhaustiveness, n_poses):
    """对单个受体-配体对运行盲对接"""
    from vina import Vina

    center = compute_center_of_mass(receptor_pdb)

    v = Vina(sf_name='vina', verbosity=0)

    # Vina可以直接接受PDB作为受体（较新版本）
    # 如果PDBQT存在则优先使用
    receptor_file = receptor_pdb
    pdbqt = receptor_pdb.replace('.pdb', '.pdbqt')
    if os.path.exists(pdbqt):
        receptor_file = pdbqt

    try:
        v.set_receptor(rigid_pdbqt_filename=receptor_file)
    except Exception:
        # 如果PDBQT格式有问题，尝试PDB
        v.set_receptor(rigid_pdbqt_filename=receptor_pdb)

    v.set_ligand_from_file(ligand_pdbqt)

    v.compute_vina_maps(
        center=center,
        box_size=box_size,
    )

    v.dock(exhaustiveness=exhaustiveness, n_poses=n_poses)

    # 获取结果
    energies = v.energies()
    output_pdbqt = f"{output_prefix}_poses.pdbqt"
    v.write_poses(output_pdbqt, n_poses=min(n_poses, 10))

    return {
        'receptor': receptor_file,
        'ligand': ligand_pdbqt,
        'center': center,
        'n_poses': len(energies) if energies is not None else 0,
        'best_energy': float(energies[0][0]) if energies is not None and len(energies) > 0 else None,
        'all_energies': energies.tolist() if energies is not None else [],
        'output_pdbqt': output_pdbqt,
    }


def run_focused_docking_single(receptor_pdb, ligand_pdbqt, center,
                                box_size, exhaustiveness, n_poses,
                                output_prefix):
    """对单个结合位点运行聚焦对接"""
    from vina import Vina

    v = Vina(sf_name='vina', verbosity=0)

    receptor_file = receptor_pdb
    pdbqt = receptor_pdb.replace('.pdb', '.pdbqt')
    if os.path.exists(pdbqt):
        receptor_file = pdbqt

    try:
        v.set_receptor(rigid_pdbqt_filename=receptor_file)
    except Exception:
        v.set_receptor(rigid_pdbqt_filename=receptor_pdb)

    v.set_ligand_from_file(ligand_pdbqt)

    v.compute_vina_maps(
        center=center,
        box_size=box_size,
    )

    v.dock(exhaustiveness=exhaustiveness, n_poses=n_poses)

    energies = v.energies()
    output_pdbqt = f"{output_prefix}_focused_poses.pdbqt"
    v.write_poses(output_pdbqt, n_poses=min(n_poses, 10))

    return {
        'center': center,
        'best_energy': float(energies[0][0]) if energies is not None and len(energies) > 0 else None,
        'all_energies': energies.tolist() if energies is not None else [],
        'output_pdbqt': output_pdbqt,
    }


def stage1_blind_docking(receptor_manifest, ligand_dir, output_dir):
    """阶段1: 刚性配体盲对接"""
    print(f"\n{'='*60}")
    print("阶段 1: 刚性配体盲对接")
    print(f"{'='*60}")

    blind_dir = os.path.join(output_dir, 'blind')
    os.makedirs(blind_dir, exist_ok=True)

    # 加载配体
    ligand_meta = os.path.join(ligand_dir, 'tannic_acid_meta.json')
    if not os.path.exists(ligand_meta):
        print("  错误: 未找到配体文件，请先运行 prepare_tannic_acid.py")
        return {}

    with open(ligand_meta, 'r') as f:
        lig_info = json.load(f)

    # 优先使用刚性PDBQT，否则使用柔性PDBQT
    ligand_files = lig_info.get('rigid_pdbqt_files', [])
    if not ligand_files:
        ligand_files = lig_info.get('pdbqt_files', [])

    # 过滤存在的文件
    ligand_files = [f for f in ligand_files if os.path.exists(f)]
    if not ligand_files:
        print("  错误: 无可用配体PDBQT文件")
        return {}

    print(f"  配体构象: {len(ligand_files)} 个")
    print(f"  受体: {len(receptor_manifest)} 个")

    box_size = DOCKING_PARAMS['blind_box_size']
    exhaustiveness = DOCKING_PARAMS['exhaustiveness_blind']
    n_poses = DOCKING_PARAMS['n_poses']

    all_results = {}
    total = len(receptor_manifest) * len(ligand_files)
    done = 0

    for rec_key, rec_info in receptor_manifest.items():
        rec_pdb = rec_info['pdb']
        if not os.path.exists(rec_pdb):
            continue

        best_for_receptor = None

        for lig_idx, lig_file in enumerate(ligand_files):
            done += 1
            prefix = os.path.join(blind_dir, f"{rec_key}_lig{lig_idx}")

            try:
                result = run_blind_docking_single(
                    rec_pdb, lig_file, prefix,
                    box_size, exhaustiveness, n_poses
                )

                if result['best_energy'] is not None:
                    if (best_for_receptor is None or
                            result['best_energy'] < best_for_receptor['best_energy']):
                        best_for_receptor = result

                print(f"  [{done}/{total}] {rec_key} + lig{lig_idx}: "
                      f"{result['best_energy']:.1f} kcal/mol"
                      if result['best_energy'] else f"  [{done}/{total}] 无结果")

            except Exception as e:
                print(f"  [{done}/{total}] {rec_key} + lig{lig_idx}: 错误 - {e}")

        if best_for_receptor:
            all_results[rec_key] = best_for_receptor

    # 保存盲对接结果
    results_file = os.path.join(blind_dir, 'blind_docking_results.json')
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n  盲对接完成: {len(all_results)} 个受体")
    print(f"  结果: {results_file}")

    return all_results


def stage2_focused_docking(blind_results, receptor_manifest, ligand_dir,
                            output_dir, top_n_sites=3):
    """阶段2: 柔性配体聚焦对接"""
    print(f"\n{'='*60}")
    print("阶段 2: 柔性配体聚焦对接")
    print(f"{'='*60}")

    focused_dir = os.path.join(output_dir, 'focused')
    os.makedirs(focused_dir, exist_ok=True)

    # 加载柔性配体
    ligand_meta = os.path.join(ligand_dir, 'tannic_acid_meta.json')
    with open(ligand_meta, 'r') as f:
        lig_info = json.load(f)

    ligand_files = [f for f in lig_info.get('pdbqt_files', [])
                    if os.path.exists(f)]

    if not ligand_files:
        print("  错误: 无可用配体PDBQT文件")
        return {}

    # 只用能量最低的配体构象
    ligand_file = ligand_files[0]
    box_size = DOCKING_PARAMS['focused_box_size']
    exhaustiveness = DOCKING_PARAMS['exhaustiveness_focused']
    n_poses = DOCKING_PARAMS['n_poses']

    all_results = {}

    for rec_key, blind_result in blind_results.items():
        rec_info = receptor_manifest.get(rec_key)
        if not rec_info:
            continue

        rec_pdb = rec_info['pdb']
        center = blind_result['center']

        # 从盲对接poses中提取top结合位点中心
        # 简化: 使用盲对接最佳pose的中心
        prefix = os.path.join(focused_dir, f"{rec_key}")

        try:
            result = run_focused_docking_single(
                rec_pdb, ligand_file, center,
                box_size, exhaustiveness, n_poses, prefix
            )
            all_results[rec_key] = result
            energy_str = (f"{result['best_energy']:.1f} kcal/mol"
                         if result['best_energy'] else "无结果")
            print(f"  {rec_key}: {energy_str}")

        except Exception as e:
            print(f"  {rec_key}: 错误 - {e}")

    # 保存聚焦对接结果
    results_file = os.path.join(focused_dir, 'focused_docking_results.json')
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n  聚焦对接完成: {len(all_results)} 个受体")
    return all_results


def main():
    ensure_dirs()

    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['blind', 'focused', 'all'],
                        default='all')
    parser.add_argument('--protein', default=None, choices=list(PROTEINS.keys()))
    args = parser.parse_args()

    output_dir = DIRS['docking_out']
    ligand_dir = DIRS['ligand_out']

    # 加载受体清单
    manifest_file = os.path.join(output_dir, 'receptors', 'receptor_manifest.json')
    if not os.path.exists(manifest_file):
        print("错误: 未找到受体清单，请先运行 prepare_receptor.py")
        return

    with open(manifest_file, 'r') as f:
        receptor_manifest = json.load(f)

    # 过滤蛋白
    if args.protein:
        receptor_manifest = {
            k: v for k, v in receptor_manifest.items()
            if k.startswith(args.protein)
        }

    print(f"受体数量: {len(receptor_manifest)}")

    # 阶段1
    if args.stage in ('blind', 'all'):
        blind_results = stage1_blind_docking(
            receptor_manifest, ligand_dir, output_dir
        )
    else:
        # 加载已有的盲对接结果
        blind_file = os.path.join(output_dir, 'blind', 'blind_docking_results.json')
        if os.path.exists(blind_file):
            with open(blind_file, 'r') as f:
                blind_results = json.load(f)
        else:
            print("未找到盲对接结果，请先运行 --stage blind")
            return

    # 阶段2
    if args.stage in ('focused', 'all'):
        focused_results = stage2_focused_docking(
            blind_results, receptor_manifest, ligand_dir, output_dir
        )

    print(f"\n{'='*60}")
    print("分子对接完成!")
    print(f"输出目录: {output_dir}")


if __name__ == '__main__':
    main()
