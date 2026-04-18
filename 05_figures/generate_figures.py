"""
Step 6: 出版质量图表生成

综合所有分析和对接结果，生成适合论文发表的图表:
1. Figure 1: MD轨迹分析 (RMSD, Rg, SS)
2. Figure 2: 二级结构变化柱状图
3. Figure 3: 对接结合能对比
4. Figure 4: ESMFold pLDDT vs MD RMSF 相关性
"""
import os
import sys
import json
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROTEINS, CONDITIONS, SIMULATIONS, DIRS, MD_PARAMS, ensure_dirs

# ─── 出版质量参数 ───
rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
rcParams['font.size'] = 10
rcParams['axes.linewidth'] = 1.0
rcParams['xtick.major.width'] = 1.0
rcParams['ytick.major.width'] = 1.0

COLORS = {
    '80C_4h': '#2196F3',
    '80C_8h': '#0D47A1',
    '95C_4h': '#FF5722',
    '95C_8h': '#B71C1C',
}
LABELS = {k: v['label'] for k, v in CONDITIONS.items()}
PROTEIN_NAMES = {
    '3AUP': 'β-conglycinin (7S)',
    '1OD5': 'Glycinin A1aB1b (11S)',
}


def load_analysis_data():
    """加载所有分析数据"""
    data = {}
    for sim_name in os.listdir(DIRS['analysis_out']):
        if sim_name.endswith('_analysis.json'):
            with open(os.path.join(DIRS['analysis_out'], sim_name), 'r') as f:
                key = sim_name.replace('_analysis.json', '')
                data[key] = json.load(f)
    return data


def load_docking_data():
    """加载对接数据"""
    for stage in ('focused', 'blind'):
        path = os.path.join(DIRS['docking_out'], stage,
                           f'{stage}_docking_results.json')
        if os.path.exists(path):
            with open(path, 'r') as f:
                return json.load(f)
    return {}


def load_plddt_data():
    """加载ESMFold pLDDT数据"""
    data = {}
    for pdb_id in PROTEINS:
        path = os.path.join(DIRS['esmfold_out'], f'{pdb_id}_plddt.json')
        if os.path.exists(path):
            with open(path, 'r') as f:
                data[pdb_id] = json.load(f)
    return data


def map_sim(protein_id, cond_key):
    """条件映射到模拟名"""
    cond = CONDITIONS[cond_key]
    for params in SIMULATIONS.values():
        if params['protein'] == protein_id and params['temp_K'] == cond['temp_K']:
            return f"{params['protein']}_{params['temp_K']}K_{params['duration_ns']}ns"
    return None


def get_series(data, key, cond_key):
    """获取对应条件的时间序列"""
    cond = CONDITIONS[cond_key]
    values = np.array(data[key])
    if cond['duration_ns'] == 100:
        values = values[:len(values)//2]
    return values


def figure1_md_trajectory(analysis_data, output_dir):
    """Figure 1: MD轨迹分析多面板图 (2×2 per protein, 共2个figure)"""
    for protein_id in PROTEINS:
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))

        panels = [
            ('rmsd_nm', 'RMSD (nm)', axes[0, 0], 'A'),
            ('rg_nm', 'Rg (nm)', axes[0, 1], 'B'),
            ('helix_fraction', 'α-Helix Fraction', axes[1, 0], 'C'),
            ('sheet_fraction', 'β-Sheet Fraction', axes[1, 1], 'D'),
        ]

        for cond_key in CONDITIONS:
            sim_name = map_sim(protein_id, cond_key)
            if sim_name not in analysis_data:
                continue

            data = analysis_data[sim_name]
            color = COLORS[cond_key]
            label = LABELS[cond_key]

            for key, ylabel, ax, panel_label in panels:
                if key not in data:
                    continue

                values = get_series(data, key, cond_key)
                stride = data.get('ss_stride', 1) if 'fraction' in key else 1
                dt = MD_PARAMS['report_interval_ps'] / 1000.0 * stride
                time_ns = np.arange(len(values)) * dt

                ax.plot(time_ns, values, color=color, label=label,
                        linewidth=0.8, alpha=0.85)

        for key, ylabel, ax, panel_label in panels:
            ax.set_xlabel('Time (ns)', fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.legend(fontsize=8, loc='best')
            ax.text(-0.12, 1.05, panel_label, transform=ax.transAxes,
                    fontsize=14, fontweight='bold', va='top')
            ax.tick_params(labelsize=9)

        plt.suptitle(f'{PROTEIN_NAMES.get(protein_id, protein_id)} — '
                     f'Structural Dynamics Under Acid-Heat Treatment',
                     fontsize=13, fontweight='bold', y=1.01)
        plt.tight_layout()

        path = os.path.join(output_dir, f'fig1_{protein_id}_trajectory.png')
        plt.savefig(path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Figure 1 ({protein_id}): {path}")


def figure2_ss_comparison(analysis_data, output_dir):
    """Figure 2: 二级结构含量变化柱状图"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for idx, protein_id in enumerate(PROTEINS):
        ax = axes[idx]
        conditions = list(CONDITIONS.keys())
        x = np.arange(len(conditions))
        width = 0.25

        helix_vals = []
        sheet_vals = []
        coil_vals = []

        for cond_key in conditions:
            sim_name = map_sim(protein_id, cond_key)
            if sim_name in analysis_data:
                data = analysis_data[sim_name]
                h = get_series(data, 'helix_fraction', cond_key)
                s = get_series(data, 'sheet_fraction', cond_key)
                c = get_series(data, 'coil_fraction', cond_key)
                helix_vals.append(h[-1])
                sheet_vals.append(s[-1])
                coil_vals.append(c[-1])
            else:
                helix_vals.append(0)
                sheet_vals.append(0)
                coil_vals.append(0)

        ax.bar(x - width, helix_vals, width, label='α-Helix', color='#E53935')
        ax.bar(x, sheet_vals, width, label='β-Sheet', color='#1E88E5')
        ax.bar(x + width, coil_vals, width, label='Random Coil', color='#43A047')

        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[c] for c in conditions],
                           rotation=45, ha='right', fontsize=9)
        ax.set_ylabel('Fraction', fontsize=10)
        ax.set_title(PROTEIN_NAMES.get(protein_id, protein_id), fontsize=11)
        ax.legend(fontsize=8)
        ax.set_ylim(0, 1)
        ax.text(-0.12, 1.05, chr(65+idx), transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top')

    plt.suptitle('Secondary Structure Content After Acid-Heat Treatment',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    path = os.path.join(output_dir, 'fig2_secondary_structure.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Figure 2: {path}")


def figure3_docking(docking_data, output_dir):
    """Figure 3: 对接结合能对比"""
    if not docking_data:
        print("  Figure 3: 跳过（无对接数据）")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for idx, protein_id in enumerate(PROTEINS):
        ax = axes[idx]
        conditions = ['native'] + list(CONDITIONS.keys())
        energies_by_cond = {}

        for rec_key, result in docking_data.items():
            if not rec_key.startswith(protein_id):
                continue

            energy = result.get('best_energy')
            if energy is None:
                continue

            if 'native' in rec_key:
                cond = 'native'
            else:
                cond = None
                for c in CONDITIONS:
                    if c in rec_key:
                        cond = c
                        break
                if cond is None:
                    continue

            if cond not in energies_by_cond:
                energies_by_cond[cond] = []
            energies_by_cond[cond].append(energy)

        x_pos = []
        means = []
        stds = []
        bar_colors = []
        tick_labels = []

        all_colors = {'native': '#4CAF50', **COLORS}
        all_labels = {'native': 'Native', **LABELS}

        for i, cond in enumerate(conditions):
            if cond in energies_by_cond:
                vals = energies_by_cond[cond]
                x_pos.append(i)
                means.append(np.mean(vals))
                stds.append(np.std(vals) if len(vals) > 1 else 0)
                bar_colors.append(all_colors.get(cond, '#999'))
                tick_labels.append(all_labels.get(cond, cond))

        if x_pos:
            ax.bar(x_pos, means, yerr=stds, color=bar_colors,
                   capsize=5, edgecolor='black', linewidth=0.5, width=0.6)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=9)

        ax.set_ylabel('Binding Energy (kcal/mol)', fontsize=10)
        ax.set_title(PROTEIN_NAMES.get(protein_id, protein_id), fontsize=11)
        ax.invert_yaxis()
        ax.axhline(y=0, color='black', linewidth=0.5)
        ax.text(-0.12, 1.05, chr(65+idx), transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top')

    plt.suptitle('Tannic Acid Binding Energy: Native vs Acid-Heat Treated',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    path = os.path.join(output_dir, 'fig3_docking_energy.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Figure 3: {path}")


def figure4_plddt_vs_rmsf(plddt_data, analysis_data, output_dir):
    """Figure 4: ESMFold pLDDT vs MD RMSF"""
    if not plddt_data:
        print("  Figure 4: 跳过（无pLDDT数据）")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for idx, protein_id in enumerate(PROTEINS):
        ax = axes[idx]

        if protein_id not in plddt_data:
            continue

        plddt = np.array(plddt_data[protein_id]['per_residue'])

        # 找到一条对应的RMSF
        for cond_key in ['95C_8h']:  # 使用最强处理条件的RMSF
            sim_name = map_sim(protein_id, cond_key)
            if sim_name in analysis_data and 'rmsf_nm' in analysis_data[sim_name]:
                rmsf = np.array(analysis_data[sim_name]['rmsf_nm'])
                break
        else:
            continue

        # 取共同长度
        n = min(len(plddt), len(rmsf))
        plddt_trim = plddt[:n]
        rmsf_trim = rmsf[:n]

        ax.scatter(plddt_trim, rmsf_trim, s=10, alpha=0.5, c='#1565C0')

        # 趋势线
        if n > 3:
            z = np.polyfit(plddt_trim, rmsf_trim, 1)
            p = np.poly1d(z)
            x_line = np.linspace(plddt_trim.min(), plddt_trim.max(), 100)
            ax.plot(x_line, p(x_line), 'r--', linewidth=1.5, alpha=0.7)

            # 相关系数
            corr = np.corrcoef(plddt_trim, rmsf_trim)[0, 1]
            ax.text(0.05, 0.95, f'r = {corr:.3f}',
                    transform=ax.transAxes, fontsize=10,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        ax.set_xlabel('ESMFold pLDDT', fontsize=10)
        ax.set_ylabel('RMSF (nm) at 95°C-8h', fontsize=10)
        ax.set_title(PROTEIN_NAMES.get(protein_id, protein_id), fontsize=11)
        ax.text(-0.12, 1.05, chr(65+idx), transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top')

    plt.suptitle('ESMFold Confidence vs MD Flexibility',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    path = os.path.join(output_dir, 'fig4_plddt_vs_rmsf.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Figure 4: {path}")


def main():
    ensure_dirs()
    output_dir = DIRS['figures_out']
    os.makedirs(output_dir, exist_ok=True)

    print(f"{'='*60}")
    print("生成出版质量图表")
    print(f"{'='*60}")

    # 加载数据
    analysis_data = load_analysis_data()
    docking_data = load_docking_data()
    plddt_data = load_plddt_data()

    print(f"  分析数据: {len(analysis_data)} 条")
    print(f"  对接数据: {len(docking_data)} 条")
    print(f"  pLDDT数据: {len(plddt_data)} 条")

    # 生成图表
    if analysis_data:
        figure1_md_trajectory(analysis_data, output_dir)
        figure2_ss_comparison(analysis_data, output_dir)

    if docking_data:
        figure3_docking(docking_data, output_dir)

    if plddt_data and analysis_data:
        figure4_plddt_vs_rmsf(plddt_data, analysis_data, output_dir)

    print(f"\n{'='*60}")
    print(f"图表输出目录: {output_dir}")
    print("完成!")


if __name__ == '__main__':
    main()
