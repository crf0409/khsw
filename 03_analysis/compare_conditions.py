"""
Step 4c: 跨条件对比分析与可视化

生成:
1. 多面板时间序列图 (RMSD, Rg, SS, SASA)
2. 终态指标对比柱状图
3. 残基RMSF热图
"""
import os
import sys
import json
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROTEINS, CONDITIONS, SIMULATIONS, DIRS, MD_PARAMS, ensure_dirs


# 配色方案
COLORS = {
    '80C_4h': '#2196F3',  # 蓝
    '80C_8h': '#1565C0',  # 深蓝
    '95C_4h': '#FF5722',  # 橙红
    '95C_8h': '#B71C1C',  # 深红
}
LABELS = {k: v['label'] for k, v in CONDITIONS.items()}


def load_all_analyses():
    """加载所有分析结果"""
    results = {}
    analysis_dir = DIRS['analysis_out']

    for sim_name, params in SIMULATIONS.items():
        protein = params['protein']
        temp = params['temp_K']
        dur = params['duration_ns']
        folder = f"{protein}_{temp}K_{dur}ns"

        result_file = os.path.join(analysis_dir, f'{folder}_analysis.json')
        if os.path.exists(result_file):
            with open(result_file, 'r') as f:
                data = json.load(f)
            results[folder] = data

    return results


def map_condition_to_sim(protein_id, condition_key):
    """条件映射到模拟"""
    cond = CONDITIONS[condition_key]
    for params in SIMULATIONS.values():
        if params['protein'] == protein_id and params['temp_K'] == cond['temp_K']:
            return f"{params['protein']}_{params['temp_K']}K_{params['duration_ns']}ns"
    return None


def get_time_series(data, key, condition_key):
    """获取对应条件的时间序列切片"""
    cond = CONDITIONS[condition_key]
    values = np.array(data[key])

    # 4h条件只取前半段
    if cond['duration_ns'] == 100:
        half = len(values) // 2
        values = values[:half]

    return values


def plot_timeseries_comparison(all_data, protein_id, output_dir):
    """多面板时间序列对比图"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    metrics = [
        ('rmsd_nm', 'RMSD (nm)', axes[0, 0]),
        ('rg_nm', 'Rg (nm)', axes[0, 1]),
        ('helix_fraction', 'α-Helix Fraction', axes[1, 0]),
        ('sheet_fraction', 'β-Sheet Fraction', axes[1, 1]),
    ]

    for cond_key in CONDITIONS:
        sim_folder = map_condition_to_sim(protein_id, cond_key)
        if sim_folder not in all_data:
            continue

        data = all_data[sim_folder]
        color = COLORS[cond_key]
        label = LABELS[cond_key]

        for key, ylabel, ax in metrics:
            if key in data:
                values = get_time_series(data, key, cond_key)
                # 时间轴 (ns)
                if 'stride' not in key:
                    stride = data.get(f'{key.split("_")[0]}_stride',
                                      data.get('ss_stride', 1))
                else:
                    stride = 1

                if key in ('helix_fraction', 'sheet_fraction', 'coil_fraction'):
                    stride = data.get('ss_stride', 1)
                else:
                    stride = 1

                dt_ns = MD_PARAMS['report_interval_ps'] / 1000.0 * stride
                time_ns = np.arange(len(values)) * dt_ns

                ax.plot(time_ns, values, color=color, label=label,
                        linewidth=0.8, alpha=0.8)

    for key, ylabel, ax in metrics:
        ax.set_xlabel('Time (ns)')
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle(f'{protein_id} — Structural Changes Under Acid-Heat Treatment',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    fig_path = os.path.join(output_dir, f'{protein_id}_timeseries_comparison.png')
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"  时间序列图: {fig_path}")


def plot_endpoint_comparison(all_data, protein_id, output_dir):
    """终态指标柱状图"""
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))

    metrics = [
        ('rmsd_nm', 'Final RMSD (nm)', axes[0]),
        ('rg_nm', 'Final Rg (nm)', axes[1]),
        ('helix_fraction', 'Final α-Helix Fraction', axes[2]),
        ('sheet_fraction', 'Final β-Sheet Fraction', axes[3]),
    ]

    cond_keys = list(CONDITIONS.keys())
    x = np.arange(len(cond_keys))
    width = 0.6

    for key, ylabel, ax in metrics:
        values = []
        colors = []
        labels = []

        for cond_key in cond_keys:
            sim_folder = map_condition_to_sim(protein_id, cond_key)
            if sim_folder in all_data:
                data = all_data[sim_folder]
                series = get_time_series(data, key, cond_key)
                values.append(float(series[-1]))
            else:
                values.append(0)
            colors.append(COLORS[cond_key])
            labels.append(LABELS[cond_key])

        ax.bar(x, values, width, color=colors)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle(f'{protein_id} — Endpoint Structural Metrics',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    fig_path = os.path.join(output_dir, f'{protein_id}_endpoint_comparison.png')
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"  终态对比图: {fig_path}")


def plot_rmsf_heatmap(all_data, protein_id, output_dir):
    """残基RMSF热图"""
    rmsf_data = {}

    for cond_key in CONDITIONS:
        sim_folder = map_condition_to_sim(protein_id, cond_key)
        if sim_folder in all_data and 'rmsf_nm' in all_data[sim_folder]:
            rmsf_data[cond_key] = np.array(all_data[sim_folder]['rmsf_nm'])

    if not rmsf_data:
        return

    # 确保所有RMSF长度一致
    min_len = min(len(v) for v in rmsf_data.values())
    matrix = np.array([v[:min_len] for v in rmsf_data.values()])

    fig, ax = plt.subplots(figsize=(14, 4))
    im = ax.imshow(matrix, aspect='auto', cmap='YlOrRd',
                   interpolation='nearest')

    ax.set_yticks(range(len(rmsf_data)))
    ax.set_yticklabels([LABELS[k] for k in rmsf_data.keys()])
    ax.set_xlabel('Residue Index')
    ax.set_title(f'{protein_id} — Per-residue RMSF Across Conditions')

    plt.colorbar(im, ax=ax, label='RMSF (nm)')
    plt.tight_layout()

    fig_path = os.path.join(output_dir, f'{protein_id}_rmsf_heatmap.png')
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"  RMSF热图: {fig_path}")


def plot_summary_table(all_data, output_dir):
    """生成跨蛋白/条件的汇总表"""
    summary_rows = []

    for protein_id in PROTEINS:
        for cond_key in CONDITIONS:
            sim_folder = map_condition_to_sim(protein_id, cond_key)
            if sim_folder not in all_data:
                continue

            data = all_data[sim_folder]
            if 'summary' not in data:
                continue

            # 获取终态数据
            cond = CONDITIONS[cond_key]
            endpoint = '4h_endpoint' if cond['duration_ns'] == 100 else '8h_endpoint'
            ep_data = data['summary'].get(endpoint, {})
            nat_data = data['summary'].get('native', {})

            row = {
                'Protein': f"{protein_id} ({PROTEINS[protein_id]['type']})",
                'Condition': LABELS[cond_key],
                'RMSD (nm)': f"{ep_data.get('rmsd_nm', 0):.3f}",
                'Rg (nm)': f"{ep_data.get('rg_nm', 0):.3f}",
                'α-Helix': f"{ep_data.get('helix_frac', 0):.3f}",
                'β-Sheet': f"{ep_data.get('sheet_frac', 0):.3f}",
                'Q-value': f"{ep_data.get('q_value', 0):.3f}",
            }
            summary_rows.append(row)

    if summary_rows:
        # 保存为CSV
        import csv
        csv_file = os.path.join(output_dir, 'summary_all_conditions.csv')
        with open(csv_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"  汇总CSV: {csv_file}")

        # 也保存JSON
        json_file = os.path.join(output_dir, 'summary_all_conditions.json')
        with open(json_file, 'w') as f:
            json.dump(summary_rows, f, indent=2)


def main():
    ensure_dirs()
    output_dir = DIRS['analysis_out']

    all_data = load_all_analyses()

    if not all_data:
        print("未找到分析结果。请先运行 analyze_trajectory.py")
        return

    print(f"加载了 {len(all_data)} 条分析结果")

    for protein_id in PROTEINS:
        print(f"\n{'='*60}")
        print(f"对比分析: {protein_id}")

        plot_timeseries_comparison(all_data, protein_id, output_dir)
        plot_endpoint_comparison(all_data, protein_id, output_dir)
        plot_rmsf_heatmap(all_data, protein_id, output_dir)

    plot_summary_table(all_data, output_dir)

    print(f"\n{'='*60}")
    print("跨条件对比分析完成!")
    print(f"输出目录: {output_dir}")


if __name__ == '__main__':
    main()
