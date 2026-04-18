"""
Step 4b: 构象聚类 — 从MD轨迹提取代表性变性构象

对每个条件:
  - 4h条件: 取50-100 ns帧
  - 8h条件: 取100-200 ns帧
  - Cα RMSD层次聚类
  - 提取前3个最大簇的中心构象

输出: 每个条件3个代表性PDB (共24个)
"""
import os
import sys
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (PROTEINS, SIMULATIONS, CONDITIONS, DIRS, MD_PARAMS,
                    DOCKING_PARAMS, ensure_dirs)


def load_and_slice_trajectory(sim_folder, condition_key):
    """加载轨迹并切取对应条件的时间窗口"""
    import mdtraj as md

    cond = CONDITIONS[condition_key]
    sim_params = None
    for params in SIMULATIONS.values():
        folder = f"{params['protein']}_{params['temp_K']}K_{params['duration_ns']}ns"
        if folder == sim_folder:
            sim_params = params
            break

    if sim_params is None:
        raise ValueError(f"未找到模拟: {sim_folder}")

    dcd = os.path.join(DIRS['md_trajectories'], sim_folder, 'production.dcd')
    top = os.path.join(DIRS['md_systems'], sim_params['protein'], 'init.pdb')

    traj = md.load(dcd, top=top)

    # 提取蛋白原子
    protein_idx = traj.topology.select('protein')
    traj = traj.atom_slice(protein_idx)

    # 计算帧范围
    frames_per_ns = 1000.0 / MD_PARAMS['report_interval_ps']  # 帧/ns
    total_frames = traj.n_frames
    total_ns = sim_params['duration_ns']

    if cond['duration_ns'] == 100:
        # 4h条件: 取50-100 ns (后半段)
        start_frame = int(50 * frames_per_ns)
        end_frame = int(100 * frames_per_ns)
    else:
        # 8h条件: 取100-200 ns (后半段)
        start_frame = int(100 * frames_per_ns)
        end_frame = total_frames

    start_frame = min(start_frame, total_frames - 1)
    end_frame = min(end_frame, total_frames)

    traj_slice = traj[start_frame:end_frame]
    print(f"  时间窗口: {start_frame}/{total_frames} → {end_frame}/{total_frames} "
          f"({traj_slice.n_frames} 帧)")

    return traj_slice


def cluster_trajectory(traj, n_clusters=None, cutoff_nm=None):
    """RMSD层次聚类"""
    import mdtraj as md
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    if cutoff_nm is None:
        cutoff_nm = DOCKING_PARAMS['cluster_cutoff_nm']

    ca_idx = traj.topology.select('name CA')

    # 采样以加速（如果帧数过多）
    max_frames = 500
    if traj.n_frames > max_frames:
        stride = traj.n_frames // max_frames
        traj_sampled = traj[::stride]
        print(f"  采样: {traj.n_frames} → {traj_sampled.n_frames} 帧 (stride={stride})")
    else:
        traj_sampled = traj
        stride = 1

    n_frames = traj_sampled.n_frames
    print(f"  计算 {n_frames}x{n_frames} RMSD矩阵...")

    # 计算全Cα RMSD距离矩阵
    rmsd_matrix = np.zeros((n_frames, n_frames))
    for i in range(n_frames):
        rmsd_matrix[i] = md.rmsd(traj_sampled, traj_sampled, i,
                                  atom_indices=ca_idx)

    # 对称化
    rmsd_matrix = (rmsd_matrix + rmsd_matrix.T) / 2
    np.fill_diagonal(rmsd_matrix, 0)

    # 层次聚类
    condensed = squareform(rmsd_matrix)
    Z = linkage(condensed, method='average')
    clusters = fcluster(Z, t=cutoff_nm, criterion='distance')

    n_unique = len(set(clusters))
    print(f"  聚类数: {n_unique} (截断: {cutoff_nm} nm = {cutoff_nm*10:.1f} Å)")

    # 统计各簇大小
    cluster_sizes = {}
    for c in clusters:
        cluster_sizes[c] = cluster_sizes.get(c, 0) + 1

    sorted_clusters = sorted(cluster_sizes.items(), key=lambda x: -x[1])

    return clusters, sorted_clusters, rmsd_matrix, traj_sampled, ca_idx


def extract_centroids(traj_sampled, clusters, sorted_clusters, rmsd_matrix,
                      ca_idx, n_centroids=3):
    """提取各簇中心构象"""
    centroids = []
    n_to_extract = min(n_centroids, len(sorted_clusters))

    for i in range(n_to_extract):
        cluster_id = sorted_clusters[i][0]
        cluster_size = sorted_clusters[i][1]

        members = np.where(clusters == cluster_id)[0]

        # 找簇内RMSD和最小的帧（中心）
        intra_rmsd = rmsd_matrix[np.ix_(members, members)]
        centroid_local = np.argmin(intra_rmsd.sum(axis=1))
        centroid_global = members[centroid_local]

        centroid_frame = traj_sampled[centroid_global]
        mean_rmsd = intra_rmsd[centroid_local].mean()

        centroids.append({
            'cluster_id': int(cluster_id),
            'cluster_size': int(cluster_size),
            'frame_index': int(centroid_global),
            'mean_intra_rmsd_nm': float(mean_rmsd),
            'frame': centroid_frame,
        })

        print(f"    簇 {cluster_id}: {cluster_size} 帧, "
              f"中心帧 {centroid_global}, "
              f"簇内平均RMSD: {mean_rmsd:.3f} nm")

    return centroids


def process_condition(protein_id, condition_key):
    """处理一个蛋白-条件组合"""
    cond = CONDITIONS[condition_key]

    # 找到对应的模拟文件夹
    for params in SIMULATIONS.values():
        if params['protein'] == protein_id and params['temp_K'] == cond['temp_K']:
            sim_folder = f"{params['protein']}_{params['temp_K']}K_{params['duration_ns']}ns"
            break
    else:
        print(f"  未找到匹配的模拟: {protein_id} {condition_key}")
        return None

    print(f"\n{'─'*50}")
    print(f"{protein_id} / {condition_key} ({cond['label']})")
    print(f"  模拟: {sim_folder}")

    # 检查轨迹是否存在
    dcd = os.path.join(DIRS['md_trajectories'], sim_folder, 'production.dcd')
    if not os.path.exists(dcd):
        print(f"  轨迹不存在: {dcd}")
        return None

    # 加载并切片
    traj_slice = load_and_slice_trajectory(sim_folder, condition_key)

    # 聚类
    clusters, sorted_clusters, rmsd_matrix, traj_sampled, ca_idx = \
        cluster_trajectory(traj_slice)

    # 提取中心构象
    n_centroids = DOCKING_PARAMS['n_cluster_centroids']
    centroids = extract_centroids(
        traj_sampled, clusters, sorted_clusters,
        rmsd_matrix, ca_idx, n_centroids
    )

    # 保存PDB
    output_subdir = os.path.join(DIRS['cluster_out'], f"{protein_id}_{condition_key}")
    os.makedirs(output_subdir, exist_ok=True)

    saved_files = []
    for i, centroid in enumerate(centroids):
        pdb_file = os.path.join(
            output_subdir,
            f"{protein_id}_{condition_key}_cluster{i}.pdb"
        )
        centroid['frame'].save_pdb(pdb_file)
        saved_files.append(pdb_file)
        print(f"    保存: {pdb_file}")

    # 保存聚类元信息
    meta = {
        'protein': protein_id,
        'condition': condition_key,
        'label': cond['label'],
        'sim_folder': sim_folder,
        'n_frames_analyzed': int(traj_sampled.n_frames),
        'n_clusters': len(sorted_clusters),
        'cluster_cutoff_nm': DOCKING_PARAMS['cluster_cutoff_nm'],
        'centroids': [
            {
                'cluster_id': c['cluster_id'],
                'cluster_size': c['cluster_size'],
                'mean_intra_rmsd_nm': c['mean_intra_rmsd_nm'],
                'pdb_file': saved_files[i],
            }
            for i, c in enumerate(centroids)
        ],
    }
    meta_file = os.path.join(output_subdir, 'cluster_meta.json')
    with open(meta_file, 'w') as f:
        json.dump(meta, f, indent=2, default=str)

    return meta


def main():
    ensure_dirs()

    parser = argparse.ArgumentParser()
    parser.add_argument('--protein', default=None, choices=list(PROTEINS.keys()))
    parser.add_argument('--condition', default=None, choices=list(CONDITIONS.keys()))
    args = parser.parse_args()

    all_meta = {}

    for protein_id in PROTEINS:
        if args.protein and args.protein != protein_id:
            continue

        for cond_key in CONDITIONS:
            if args.condition and args.condition != cond_key:
                continue

            # 检查温度匹配
            cond = CONDITIONS[cond_key]
            matching_sim = any(
                p['protein'] == protein_id and p['temp_K'] == cond['temp_K']
                for p in SIMULATIONS.values()
            )
            if not matching_sim:
                continue

            meta = process_condition(protein_id, cond_key)
            if meta:
                key = f"{protein_id}_{cond_key}"
                all_meta[key] = meta

    # 保存全局汇总
    if all_meta:
        summary_file = os.path.join(DIRS['cluster_out'], 'all_clusters_summary.json')
        with open(summary_file, 'w') as f:
            json.dump(all_meta, f, indent=2, default=str)

        print(f"\n{'='*60}")
        print(f"聚类完成! 共 {len(all_meta)} 个条件")
        total_pdb = sum(len(m['centroids']) for m in all_meta.values())
        print(f"  代表性构象: {total_pdb} 个PDB")
        print(f"  输出目录: {DIRS['cluster_out']}")
    else:
        print("\n未找到可聚类的轨迹。请先运行MD模拟。")


if __name__ == '__main__':
    main()
