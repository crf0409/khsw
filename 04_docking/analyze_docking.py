"""
Step 5c: 对接结果分析与可视化
- 汇总结合能 (native vs 各酸热条件)
- 结合模式分析
- 生成对比图
"""
import os
import sys
import json
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROTEINS, CONDITIONS, DIRS, ensure_dirs

COLORS = {
    'native': '#4CAF50',
    '80C_4h': '#2196F3',
    '80C_8h': '#1565C0',
    '95C_4h': '#FF5722',
    '95C_8h': '#B71C1C',
}
LABELS = {'native': 'Native'}
LABELS.update({k: v['label'] for k, v in CONDITIONS.items()})


def load_docking_results():
    """加载所有对接结果"""
    results = {}

    # 优先加载聚焦对接结果，否则加载盲对接
    for stage in ('focused', 'blind'):
        result_file = os.path.join(
            DIRS['docking_out'], stage,
            f'{stage}_docking_results.json'
        )
        if os.path.exists(result_file):
            with open(result_file, 'r') as f:
                data = json.load(f)
            results[stage] = data

    return results


def aggregate_by_condition(results):
    """按蛋白和条件聚合结合能"""
    aggregated = {}

    # 使用最佳可用结果（优先聚焦对接）
    data = results.get('focused', results.get('blind', {}))

    for rec_key, result in data.items():
        energy = result.get('best_energy')
        if energy is None:
            continue

        # 解析受体key
        parts = rec_key.split('_')
        protein_id = parts[0]

        if 'native' in rec_key:
            condition = 'native'
        else:
            # 找到条件key
            for cond_key in CONDITIONS:
                if cond_key in rec_key:
                    condition = cond_key
                    break
            else:
                continue

        key = (protein_id, condition)
        if key not in aggregated:
            aggregated[key] = []
        aggregated[key].append(energy)

    return aggregated


def plot_binding_energy_comparison(aggregated, output_dir):
    """结合能对比柱状图"""
    for protein_id in PROTEINS:
        fig, ax = plt.subplots(figsize=(10, 6))

        conditions = ['native'] + list(CONDITIONS.keys())
        x = np.arange(len(conditions))
        width = 0.6

        means = []
        stds = []
        colors = []
        labels = []

        for cond in conditions:
            key = (protein_id, cond)
            if key in aggregated:
                energies = aggregated[key]
                means.append(np.mean(energies))
                stds.append(np.std(energies) if len(energies) > 1 else 0)
            else:
                means.append(0)
                stds.append(0)
            colors.append(COLORS.get(cond, '#999999'))
            labels.append(LABELS.get(cond, cond))

        bars = ax.bar(x, means, width, yerr=stds, color=colors,
                      capsize=5, edgecolor='black', linewidth=0.5)

        # 在柱子上标注数值
        for bar, mean in zip(bars, means):
            if mean != 0:
                ax.text(bar.get_x() + bar.get_width()/2., mean - 0.3,
                        f'{mean:.1f}', ha='center', va='top',
                        fontweight='bold', fontsize=10, color='white')

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=11)
        ax.set_ylabel('Binding Energy (kcal/mol)', fontsize=12)
        ax.set_title(f'{protein_id} ({PROTEINS[protein_id]["type"]}) — '
                     f'Tannic Acid Binding Energy',
                     fontsize=14, fontweight='bold')
        ax.axhline(y=0, color='black', linewidth=0.5)
        ax.grid(True, alpha=0.3, axis='y')

        # 更负的值=更强的结合
        ax.invert_yaxis()

        plt.tight_layout()
        fig_path = os.path.join(output_dir, f'{protein_id}_binding_energy.png')
        plt.savefig(fig_path, dpi=200)
        plt.close()
        print(f"  结合能图: {fig_path}")


def plot_combined_comparison(aggregated, output_dir):
    """两个蛋白的结合能对比"""
    fig, ax = plt.subplots(figsize=(12, 6))

    conditions = ['native'] + list(CONDITIONS.keys())
    n_conditions = len(conditions)
    n_proteins = len(PROTEINS)
    width = 0.35
    x = np.arange(n_conditions)

    for i, protein_id in enumerate(PROTEINS):
        means = []
        stds = []

        for cond in conditions:
            key = (protein_id, cond)
            if key in aggregated:
                energies = aggregated[key]
                means.append(np.mean(energies))
                stds.append(np.std(energies) if len(energies) > 1 else 0)
            else:
                means.append(0)
                stds.append(0)

        offset = (i - n_proteins/2 + 0.5) * width
        bars = ax.bar(x + offset, means, width, yerr=stds,
                      label=f"{protein_id} ({PROTEINS[protein_id]['type']})",
                      capsize=4, edgecolor='black', linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(c, c) for c in conditions],
                       rotation=45, ha='right', fontsize=11)
    ax.set_ylabel('Binding Energy (kcal/mol)', fontsize=12)
    ax.set_title('Tannic Acid Binding: 7S vs 11S Under Acid-Heat Treatment',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.grid(True, alpha=0.3, axis='y')
    ax.invert_yaxis()

    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'combined_binding_energy.png')
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"  综合对比图: {fig_path}")


def generate_summary_table(aggregated, output_dir):
    """生成对接结果汇总表"""
    import csv

    rows = []
    for protein_id in PROTEINS:
        for cond in ['native'] + list(CONDITIONS.keys()):
            key = (protein_id, cond)
            if key in aggregated:
                energies = aggregated[key]
                row = {
                    'Protein': f"{protein_id} ({PROTEINS[protein_id]['type']})",
                    'Condition': LABELS.get(cond, cond),
                    'Best Energy (kcal/mol)': f"{min(energies):.2f}",
                    'Mean Energy (kcal/mol)': f"{np.mean(energies):.2f}",
                    'Std': f"{np.std(energies):.2f}" if len(energies) > 1 else "N/A",
                    'N_poses': len(energies),
                }
                rows.append(row)

    if rows:
        csv_file = os.path.join(output_dir, 'docking_summary.csv')
        with open(csv_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"  对接汇总CSV: {csv_file}")

        # JSON
        json_file = os.path.join(output_dir, 'docking_summary.json')
        with open(json_file, 'w') as f:
            json.dump(rows, f, indent=2)


def main():
    ensure_dirs()
    output_dir = DIRS['docking_out']

    print(f"{'='*60}")
    print("对接结果分析")
    print(f"{'='*60}")

    results = load_docking_results()

    if not results:
        print("未找到对接结果。请先运行 run_docking.py")
        return

    for stage, data in results.items():
        print(f"  {stage}: {len(data)} 个对接结果")

    # 聚合
    aggregated = aggregate_by_condition(results)
    print(f"\n按条件聚合: {len(aggregated)} 组")

    for (prot, cond), energies in sorted(aggregated.items()):
        best = min(energies)
        mean = np.mean(energies)
        label = LABELS.get(cond, cond)
        print(f"  {prot} {label}: best={best:.1f}, mean={mean:.1f} kcal/mol "
              f"(n={len(energies)})")

    # 可视化
    print(f"\n生成图表...")
    plot_binding_energy_comparison(aggregated, output_dir)
    plot_combined_comparison(aggregated, output_dir)
    generate_summary_table(aggregated, output_dir)

    print(f"\n{'='*60}")
    print("对接分析完成!")
    print(f"输出目录: {output_dir}")


if __name__ == '__main__':
    main()
