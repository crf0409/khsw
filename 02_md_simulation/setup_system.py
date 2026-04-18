"""
Step 3a: OpenMM体系构建
- 加载pH 2.0质子化蛋白
- 分配AMBER ff14SB力场
- 溶剂化 + 加离子
- 氢质量重分配(HMR)
- 输出序列化的System和初始坐标
"""
import os
import sys
import pickle

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROTEINS, SIMULATIONS, MD_PARAMS, DIRS, ensure_dirs


def build_system(protein_id):
    """为指定蛋白构建完整的MD系统"""
    from openmm.app import PDBFile, ForceField, Modeller, PME, HBonds
    from openmm import unit, XmlSerializer

    info = PROTEINS[protein_id]
    pdb_file = os.path.join(DIRS['structures_prep'], f"{protein_id}_pH2.pdb")

    if not os.path.exists(pdb_file):
        raise FileNotFoundError(
            f"未找到 {pdb_file}，请先运行 prepare_proteins.py"
        )

    print(f"\n{'='*60}")
    print(f"构建MD系统: {protein_id} ({info['name']})")
    print(f"{'='*60}")

    # ─── 加载蛋白结构 ───
    print("\n[1] 加载PDB结构...")
    pdb = PDBFile(pdb_file)
    print(f"  原子数: {pdb.topology.getNumAtoms()}")
    print(f"  残基数: {sum(1 for _ in pdb.topology.residues())}")

    # ─── 力场 ───
    print("\n[2] 加载力场...")
    forcefield = ForceField(
        MD_PARAMS['forcefield_protein'],
        MD_PARAMS['forcefield_water']
    )
    print(f"  蛋白力场: {MD_PARAMS['forcefield_protein']}")
    print(f"  水模型: {MD_PARAMS['forcefield_water']}")

    # ─── 溶剂化 ───
    print("\n[3] 溶剂化...")
    modeller = Modeller(pdb.topology, pdb.positions)
    modeller.addSolvent(
        forcefield,
        model=MD_PARAMS['water_model'],
        padding=MD_PARAMS['box_padding_nm'] * unit.nanometers,
        ionicStrength=MD_PARAMS['ionic_strength_M'] * unit.molar,
    )

    n_atoms = modeller.topology.getNumAtoms()
    n_residues = sum(1 for _ in modeller.topology.residues())
    n_water = sum(1 for r in modeller.topology.residues()
                  if r.name in ('HOH', 'WAT'))
    n_ions = sum(1 for r in modeller.topology.residues()
                 if r.name in ('NA', 'CL'))

    print(f"  总原子数: {n_atoms}")
    print(f"  水分子: {n_water}")
    print(f"  离子: {n_ions}")

    # 获取盒子大小
    box = modeller.topology.getPeriodicBoxVectors()
    box_nm = [v[i].value_in_unit(unit.nanometers) for i, v in enumerate(box)]
    print(f"  盒子大小: {box_nm[0]:.2f} x {box_nm[1]:.2f} x {box_nm[2]:.2f} nm")

    # ─── 创建System ───
    print("\n[4] 创建OpenMM System...")

    # 非键方法映射
    nb_method = PME

    system = forcefield.createSystem(
        modeller.topology,
        nonbondedMethod=nb_method,
        nonbondedCutoff=MD_PARAMS['nonbonded_cutoff_nm'] * unit.nanometers,
        constraints=HBonds,
        hydrogenMass=MD_PARAMS['hydrogen_mass_amu'] * unit.amu,
    )

    print(f"  力的数量: {system.getNumForces()}")
    for i in range(system.getNumForces()):
        force = system.getForce(i)
        print(f"    {i}: {force.__class__.__name__}")

    # ─── 保存 ───
    print("\n[5] 保存系统...")
    system_dir = os.path.join(DIRS['md_systems'], protein_id)
    os.makedirs(system_dir, exist_ok=True)

    # 保存System XML
    system_xml = os.path.join(system_dir, 'system.xml')
    with open(system_xml, 'w') as f:
        f.write(XmlSerializer.serialize(system))
    print(f"  System XML: {system_xml}")

    # 保存拓扑和坐标 (PDB)
    init_pdb = os.path.join(system_dir, 'init.pdb')
    from openmm.app import PDBFile as PDBWriter
    with open(init_pdb, 'w') as f:
        PDBWriter.writeFile(modeller.topology, modeller.positions, f)
    print(f"  初始PDB: {init_pdb}")

    # 保存拓扑（pickle，用于后续加载）
    topo_file = os.path.join(system_dir, 'topology.pkl')
    with open(topo_file, 'wb') as f:
        pickle.dump(modeller.topology, f)

    # 保存蛋白原子索引（用于位置约束和分析）
    protein_atoms = []
    protein_heavy_atoms = []
    protein_ca_atoms = []
    for atom in modeller.topology.atoms():
        if atom.residue.name not in ('HOH', 'WAT', 'NA', 'CL'):
            protein_atoms.append(atom.index)
            if atom.element.symbol != 'H':
                protein_heavy_atoms.append(atom.index)
            if atom.name == 'CA':
                protein_ca_atoms.append(atom.index)

    indices = {
        'protein_all': protein_atoms,
        'protein_heavy': protein_heavy_atoms,
        'protein_ca': protein_ca_atoms,
    }
    indices_file = os.path.join(system_dir, 'atom_indices.pkl')
    with open(indices_file, 'wb') as f:
        pickle.dump(indices, f)

    print(f"  蛋白原子: {len(protein_atoms)}")
    print(f"  蛋白重原子: {len(protein_heavy_atoms)}")
    print(f"  Cα原子: {len(protein_ca_atoms)}")

    # 保存系统信息
    sys_info = {
        'protein_id': protein_id,
        'n_atoms': n_atoms,
        'n_residues': n_residues,
        'n_water': n_water,
        'n_ions': n_ions,
        'box_nm': box_nm,
        'n_protein_atoms': len(protein_atoms),
        'n_protein_heavy': len(protein_heavy_atoms),
        'n_ca': len(protein_ca_atoms),
    }
    import json
    info_file = os.path.join(system_dir, 'system_info.json')
    with open(info_file, 'w') as f:
        json.dump(sys_info, f, indent=2)

    print(f"\n系统构建完成: {system_dir}")
    return system_dir


def main():
    ensure_dirs()

    # 获取需要构建的蛋白列表（去重）
    proteins_needed = set()
    for sim_params in SIMULATIONS.values():
        proteins_needed.add(sim_params['protein'])

    for protein_id in sorted(proteins_needed):
        build_system(protein_id)

    print(f"\n{'='*60}")
    print("所有MD系统构建完成!")
    print(f"输出目录: {DIRS['md_systems']}")


if __name__ == '__main__':
    main()
