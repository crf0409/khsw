"""
大豆蛋白酸热构象变化与单宁酸分子对接 — 全局配置
"""
import os

PROJECT_ROOT = '/home/siton02/md0/crf/khsw'

# ─── 蛋白配置 ───
PROTEINS = {
    '3AUP': {
        'pdb_id': '3AUP',
        'name': 'beta_conglycinin_alpha',  # 7S β-大豆球蛋白 α亚基
        'chain': 'A',                       # 取单体链A
        'type': '7S',
    },
    '1OD5': {
        'pdb_id': '1OD5',
        'name': 'glycinin_A1aB1b',          # 11S 大豆球蛋白 A1aB1b亚基
        'chain': 'A',
        'type': '11S',
    },
}

# ─── 实验条件 → 模拟参数映射 ───
CONDITIONS = {
    '80C_4h': {'temp_K': 353, 'duration_ns': 100, 'label': '80°C-4h'},
    '80C_8h': {'temp_K': 353, 'duration_ns': 200, 'label': '80°C-8h'},
    '95C_4h': {'temp_K': 368, 'duration_ns': 100, 'label': '95°C-4h'},
    '95C_8h': {'temp_K': 368, 'duration_ns': 200, 'label': '95°C-8h'},
}

# 优化：只需运行4次模拟（2蛋白×2温度，各200ns）
# 100ns快照=4h条件，200ns快照=8h条件
SIMULATIONS = {
    'sim1': {'protein': '3AUP', 'temp_K': 353, 'duration_ns': 200, 'gpu': 0},
    'sim2': {'protein': '3AUP', 'temp_K': 368, 'duration_ns': 200, 'gpu': 1},
    'sim3': {'protein': '1OD5', 'temp_K': 353, 'duration_ns': 200, 'gpu': 2},
    'sim4': {'protein': '1OD5', 'temp_K': 368, 'duration_ns': 200, 'gpu': 0},
}

# ─── MD参数 ───
MD_PARAMS = {
    # 力场
    'forcefield_protein': 'amber14/protein.ff14SB.xml',
    'forcefield_water': 'amber14/tip3pfb.xml',
    'water_model': 'tip3p',
    # 体系构建
    'box_padding_nm': 1.2,
    'ionic_strength_M': 0.15,      # 150 mM NaCl
    # 积分器
    'timestep_fs': 4.0,            # HMR允许4 fs
    'hydrogen_mass_amu': 1.5,      # 氢质量重分配
    'friction_coeff': 1.0,         # 1/ps Langevin碰撞频率
    # 非键相互作用
    'nonbonded_cutoff_nm': 1.0,
    'nonbonded_method': 'PME',
    'constraints': 'HBonds',
    # 温度/压力
    'equilibration_temp_K': 300,
    'pressure_atm': 1.0,
    'barostat_frequency': 25,
    # 协议时长
    'minimization_steps': 5000,
    'minimization_tolerance_kj': 10.0,
    'nvt_equilibration_ps': 100,
    'npt_equilibration_ps': 100,
    'free_equilibration_ns': 2.0,
    'heating_time_ns': 2.0,
    'cooling_time_ns': 2.0,
    'post_cooling_ns': 1.0,
    # 输出频率
    'report_interval_ps': 100,     # 每100 ps保存一帧
    'checkpoint_interval_ns': 10,  # 每10 ns保存检查点
    'log_interval_ps': 10,         # 日志频率
    # pH
    'ph': 2.0,
    # 位置约束
    'restraint_k_kj': 1000.0,     # kJ/mol/nm²
}

# ─── 对接参数 ───
DOCKING_PARAMS = {
    'blind_box_size': [60, 60, 60],       # Å
    'focused_box_size': [30, 30, 30],     # Å
    'exhaustiveness_blind': 32,
    'exhaustiveness_focused': 64,
    'n_poses': 20,
    'n_ta_conformers': 10,
    'n_cluster_centroids': 3,
    'cluster_cutoff_nm': 0.3,             # 3.0 Å RMSD聚类截断
}

# ─── 路径 ───
DIRS = {
    'structures_raw': os.path.join(PROJECT_ROOT, '01_structure_prep', 'structures_raw'),
    'structures_prep': os.path.join(PROJECT_ROOT, '01_structure_prep', 'structures_prep'),
    'esmfold_out': os.path.join(PROJECT_ROOT, '01_structure_prep', 'esmfold_output'),
    'ligand_out': os.path.join(PROJECT_ROOT, '01_structure_prep', 'ligand'),
    'md_systems': os.path.join(PROJECT_ROOT, '02_md_simulation', 'systems'),
    'md_trajectories': os.path.join(PROJECT_ROOT, '02_md_simulation', 'trajectories'),
    'analysis_out': os.path.join(PROJECT_ROOT, '03_analysis', 'results'),
    'cluster_out': os.path.join(PROJECT_ROOT, '03_analysis', 'clusters'),
    'docking_out': os.path.join(PROJECT_ROOT, '04_docking', 'results'),
    'figures_out': os.path.join(PROJECT_ROOT, '05_figures', 'output'),
}

# 单宁酸 SMILES (Tannic Acid, C76H52O46)
TANNIC_ACID_SMILES = (
    "OC(=O)c1cc(O)c(O)c(O)c1OC(=O)c1cc(O)c(O)c(O)c1OC(=O)c1cc(O)c(O)c(O)c1"
    "OC1OC(COC(=O)c2cc(OC(=O)c3cc(O)c(O)c(O)c3)c(O)c(OC(=O)c3cc(O)c(O)c(O)c3)c2)"
    "C(OC(=O)c2cc(OC(=O)c3cc(O)c(O)c(O)c3)c(O)c(OC(=O)c3cc(O)c(O)c(O)c3)c2)"
    "C(OC(=O)c2cc(OC(=O)c3cc(O)c(O)c(O)c3)c(O)c(OC(=O)c3cc(O)c(O)c(O)c3)c2)"
    "C1OC(=O)c1cc(OC(=O)c2cc(O)c(O)c(O)c2)c(O)c(OC(=O)c2cc(O)c(O)c(O)c2)c1"
)

# 确保所有输出目录存在
def ensure_dirs():
    for d in DIRS.values():
        os.makedirs(d, exist_ok=True)
