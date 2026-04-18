"""
Step 3b: MD模拟引擎 — 7阶段协议

用法:
    python run_md.py --protein 3AUP --temp 353 --duration 200 --gpu 0

阶段:
    1. 能量最小化
    2. NVT平衡 (300K, 位置约束)
    3. NPT平衡 (300K, 位置约束)
    4. 释放约束 + 自由平衡 (300K)
    5. 升温 (300K → 目标温度)
    6. 生产MD (目标温度, 100/200 ns)
    7. 降温 (目标温度 → 300K)
"""
import os
import sys
import argparse
import pickle
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROTEINS, MD_PARAMS, DIRS, ensure_dirs


def parse_args():
    parser = argparse.ArgumentParser(description='大豆蛋白酸热MD模拟')
    parser.add_argument('--protein', required=True, choices=list(PROTEINS.keys()),
                        help='蛋白ID (3AUP 或 1OD5)')
    parser.add_argument('--temp', required=True, type=int,
                        help='目标温度 (K), 如 353 或 368')
    parser.add_argument('--duration', required=True, type=int,
                        help='生产MD时长 (ns), 如 100 或 200')
    parser.add_argument('--gpu', default=0, type=int,
                        help='GPU编号 (默认 0)')
    parser.add_argument('--resume', action='store_true',
                        help='从检查点恢复')
    return parser.parse_args()


def setup_simulation(system_dir, target_temp_K, gpu_id):
    """初始化OpenMM Simulation对象"""
    from openmm import XmlSerializer, LangevinMiddleIntegrator, Platform
    from openmm import unit
    from openmm.app import PDBFile, Simulation

    # 加载System
    with open(os.path.join(system_dir, 'system.xml'), 'r') as f:
        system = XmlSerializer.deserialize(f.read())

    # 加载坐标
    pdb = PDBFile(os.path.join(system_dir, 'init.pdb'))

    # 加载原子索引
    with open(os.path.join(system_dir, 'atom_indices.pkl'), 'rb') as f:
        atom_indices = pickle.load(f)

    # 积分器
    timestep = MD_PARAMS['timestep_fs'] * unit.femtoseconds
    friction = MD_PARAMS['friction_coeff'] / unit.picoseconds
    temp0 = MD_PARAMS['equilibration_temp_K'] * unit.kelvin

    integrator = LangevinMiddleIntegrator(temp0, friction, timestep)

    # 平台 (CUDA)
    platform = Platform.getPlatformByName('CUDA')
    properties = {
        'DeviceIndex': str(gpu_id),
        'Precision': 'mixed',
    }

    simulation = Simulation(
        pdb.topology, system, integrator, platform, properties
    )
    simulation.context.setPositions(pdb.positions)

    print(f"  平台: {platform.getName()}")
    print(f"  GPU: {gpu_id}")
    print(f"  精度: mixed")
    print(f"  步长: {MD_PARAMS['timestep_fs']} fs")
    print(f"  总原子数: {system.getNumParticles()}")

    return simulation, system, atom_indices


def add_position_restraints(system, atom_indices):
    """添加蛋白重原子位置约束"""
    from openmm import CustomExternalForce, unit
    from openmm.app import PDBFile

    restraint = CustomExternalForce(
        'k*periodicdistance(x, y, z, x0, y0, z0)^2'
    )
    restraint.addGlobalParameter('k', MD_PARAMS['restraint_k_kj']
                                 * unit.kilojoules_per_mole / unit.nanometers**2)
    restraint.addPerParticleParameter('x0')
    restraint.addPerParticleParameter('y0')
    restraint.addPerParticleParameter('z0')

    return restraint


def steps_from_ns(ns):
    """将ns转换为步数"""
    fs_per_step = MD_PARAMS['timestep_fs']
    return int(ns * 1e6 / fs_per_step)


def steps_from_ps(ps):
    """将ps转换为步数"""
    fs_per_step = MD_PARAMS['timestep_fs']
    return int(ps * 1e3 / fs_per_step)


def report_interval_steps():
    """轨迹保存间隔（步数）"""
    return steps_from_ps(MD_PARAMS['report_interval_ps'])


def checkpoint_interval_steps():
    """检查点保存间隔（步数）"""
    return steps_from_ns(MD_PARAMS['checkpoint_interval_ns'])


def log_interval_steps():
    """日志间隔（步数）"""
    return steps_from_ps(MD_PARAMS['log_interval_ps'])


def run_md(args):
    """执行完整的7阶段MD协议"""
    from openmm import MonteCarloBarostat, unit
    from openmm.app import (DCDReporter, StateDataReporter, PDBFile,
                            CheckpointReporter)

    protein_id = args.protein
    target_temp = args.temp
    duration_ns = args.duration
    gpu_id = args.gpu

    # 输出目录
    sim_name = f"{protein_id}_{target_temp}K_{duration_ns}ns"
    output_dir = os.path.join(DIRS['md_trajectories'], sim_name)
    os.makedirs(output_dir, exist_ok=True)

    system_dir = os.path.join(DIRS['md_systems'], protein_id)

    print(f"\n{'='*60}")
    print(f"MD模拟: {sim_name}")
    print(f"  蛋白: {protein_id}")
    print(f"  目标温度: {target_temp} K")
    print(f"  生产时长: {duration_ns} ns")
    print(f"  GPU: {gpu_id}")
    print(f"  输出: {output_dir}")
    print(f"{'='*60}")

    # ─── 初始化 ───
    print("\n[0] 初始化Simulation...")
    simulation, system, atom_indices = setup_simulation(
        system_dir, target_temp, gpu_id
    )

    # 检查是否恢复
    checkpoint_file = os.path.join(output_dir, 'checkpoint.chk')
    if args.resume and os.path.exists(checkpoint_file):
        print(f"  从检查点恢复: {checkpoint_file}")
        simulation.loadCheckpoint(checkpoint_file)
        print(f"  当前步数: {simulation.context.getState().getStepCount()}")
        # TODO: 跳到对应阶段（简单实现：只恢复生产阶段）
        return

    start_time = time.time()

    # ═══════════════════════════════════════════════════
    # 阶段 1: 能量最小化
    # ═══════════════════════════════════════════════════
    print(f"\n{'─'*40}")
    print("阶段 1: 能量最小化")
    t0 = time.time()

    simulation.minimizeEnergy(
        maxIterations=MD_PARAMS['minimization_steps'],
        tolerance=MD_PARAMS['minimization_tolerance_kj'] * unit.kilojoules_per_mole
    )

    state = simulation.context.getState(getEnergy=True)
    pe = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
    print(f"  最小化后势能: {pe:.1f} kJ/mol")
    print(f"  耗时: {time.time()-t0:.1f}s")

    # 保存最小化后的结构
    state = simulation.context.getState(getPositions=True)
    with open(os.path.join(output_dir, 'minimized.pdb'), 'w') as f:
        PDBFile.writeFile(simulation.topology, state.getPositions(), f)

    # ═══════════════════════════════════════════════════
    # 阶段 2: NVT平衡 (300K, 位置约束)
    # ═══════════════════════════════════════════════════
    print(f"\n{'─'*40}")
    print(f"阶段 2: NVT平衡 ({MD_PARAMS['equilibration_temp_K']}K, "
          f"{MD_PARAMS['nvt_equilibration_ps']}ps, 位置约束)")
    t0 = time.time()

    # 添加位置约束
    restraint = add_position_restraints(system, atom_indices)

    # 设置参考位置
    positions = simulation.context.getState(getPositions=True).getPositions()
    for idx in atom_indices['protein_heavy']:
        pos = positions[idx]
        restraint.addParticle(idx, [pos[0], pos[1], pos[2]])

    restraint_idx = system.addForce(restraint)
    simulation.context.reinitialize(preserveState=True)

    # 设置速度
    simulation.context.setVelocitiesToTemperature(
        MD_PARAMS['equilibration_temp_K'] * unit.kelvin
    )

    # 添加NVT日志
    nvt_log = os.path.join(output_dir, 'nvt_equil.log')
    simulation.reporters.append(StateDataReporter(
        nvt_log, log_interval_steps(),
        step=True, time=True, temperature=True,
        potentialEnergy=True, kineticEnergy=True,
    ))

    nvt_steps = steps_from_ps(MD_PARAMS['nvt_equilibration_ps'])
    simulation.step(nvt_steps)

    state = simulation.context.getState(getEnergy=True)
    print(f"  最终势能: {state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole):.1f} kJ/mol")
    print(f"  耗时: {time.time()-t0:.1f}s")

    # 清除reporters
    simulation.reporters.clear()

    # ═══════════════════════════════════════════════════
    # 阶段 3: NPT平衡 (300K, 位置约束)
    # ═══════════════════════════════════════════════════
    print(f"\n{'─'*40}")
    print(f"阶段 3: NPT平衡 ({MD_PARAMS['equilibration_temp_K']}K, "
          f"{MD_PARAMS['npt_equilibration_ps']}ps, 位置约束)")
    t0 = time.time()

    # 添加恒压器
    barostat = MonteCarloBarostat(
        MD_PARAMS['pressure_atm'] * unit.atmospheres,
        MD_PARAMS['equilibration_temp_K'] * unit.kelvin,
        MD_PARAMS['barostat_frequency']
    )
    barostat_idx = system.addForce(barostat)
    simulation.context.reinitialize(preserveState=True)

    npt_log = os.path.join(output_dir, 'npt_equil.log')
    simulation.reporters.append(StateDataReporter(
        npt_log, log_interval_steps(),
        step=True, time=True, temperature=True,
        potentialEnergy=True, density=True, volume=True,
    ))

    npt_steps = steps_from_ps(MD_PARAMS['npt_equilibration_ps'])
    simulation.step(npt_steps)

    state = simulation.context.getState(getEnergy=True)
    print(f"  最终势能: {state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole):.1f} kJ/mol")
    print(f"  耗时: {time.time()-t0:.1f}s")

    simulation.reporters.clear()

    # ═══════════════════════════════════════════════════
    # 阶段 4: 释放约束 + 自由平衡 (300K)
    # ═══════════════════════════════════════════════════
    print(f"\n{'─'*40}")
    print(f"阶段 4: 释放约束, 自由平衡 ({MD_PARAMS['free_equilibration_ns']}ns)")
    t0 = time.time()

    # 移除位置约束
    system.removeForce(restraint_idx)
    # 注意: 移除force后barostat的索引可能变化，重新初始化
    simulation.context.reinitialize(preserveState=True)

    # 更新恒压器温度
    for i in range(system.getNumForces()):
        force = system.getForce(i)
        if isinstance(force, MonteCarloBarostat):
            force.setDefaultTemperature(
                MD_PARAMS['equilibration_temp_K'] * unit.kelvin
            )
            break
    simulation.context.reinitialize(preserveState=True)

    free_log = os.path.join(output_dir, 'free_equil.log')
    simulation.reporters.append(StateDataReporter(
        free_log, log_interval_steps(),
        step=True, time=True, temperature=True,
        potentialEnergy=True, density=True,
    ))

    free_steps = steps_from_ns(MD_PARAMS['free_equilibration_ns'])
    simulation.step(free_steps)

    # 保存native基线
    state = simulation.context.getState(getPositions=True)
    with open(os.path.join(output_dir, 'native_baseline.pdb'), 'w') as f:
        PDBFile.writeFile(simulation.topology, state.getPositions(), f)
    print(f"  Native基线保存")
    print(f"  耗时: {time.time()-t0:.1f}s")

    simulation.reporters.clear()

    # ═══════════════════════════════════════════════════
    # 阶段 5: 升温 (300K → target_temp K)
    # ═══════════════════════════════════════════════════
    print(f"\n{'─'*40}")
    print(f"阶段 5: 升温 {MD_PARAMS['equilibration_temp_K']}K → {target_temp}K "
          f"({MD_PARAMS['heating_time_ns']}ns)")
    t0 = time.time()

    heating_log = os.path.join(output_dir, 'heating.log')
    simulation.reporters.append(StateDataReporter(
        heating_log, log_interval_steps(),
        step=True, time=True, temperature=True,
        potentialEnergy=True,
    ))

    start_temp = MD_PARAMS['equilibration_temp_K']
    temp_range = target_temp - start_temp
    heating_steps = steps_from_ns(MD_PARAMS['heating_time_ns'])
    n_temp_increments = temp_range  # 每度一步

    if n_temp_increments > 0:
        steps_per_increment = heating_steps // n_temp_increments

        for delta_T in range(1, n_temp_increments + 1):
            current_temp = start_temp + delta_T
            simulation.integrator.setTemperature(current_temp * unit.kelvin)

            # 更新恒压器温度
            for i in range(system.getNumForces()):
                force = system.getForce(i)
                if isinstance(force, MonteCarloBarostat):
                    force.setDefaultTemperature(current_temp * unit.kelvin)
                    break
            simulation.context.reinitialize(preserveState=True)

            simulation.step(steps_per_increment)

    print(f"  当前温度: {target_temp}K")
    print(f"  耗时: {time.time()-t0:.1f}s")

    simulation.reporters.clear()

    # ═══════════════════════════════════════════════════
    # 阶段 6: 生产MD (目标温度)
    # ═══════════════════════════════════════════════════
    print(f"\n{'─'*40}")
    print(f"阶段 6: 生产MD ({target_temp}K, {duration_ns}ns)")
    print(f"  预计帧数: {int(duration_ns * 1000 / MD_PARAMS['report_interval_ps'])}")
    t0 = time.time()

    # 轨迹输出
    dcd_file = os.path.join(output_dir, 'production.dcd')
    simulation.reporters.append(DCDReporter(
        dcd_file, report_interval_steps()
    ))

    # 日志
    prod_log = os.path.join(output_dir, 'production.log')
    simulation.reporters.append(StateDataReporter(
        prod_log, log_interval_steps(),
        step=True, time=True, temperature=True,
        potentialEnergy=True, kineticEnergy=True,
        totalEnergy=True, density=True, volume=True,
        speed=True,
    ))

    # 检查点
    simulation.reporters.append(CheckpointReporter(
        checkpoint_file, checkpoint_interval_steps()
    ))

    # 生产运行
    production_steps = steps_from_ns(duration_ns)
    block_size = steps_from_ns(10)  # 每10ns报告一次进度
    n_blocks = production_steps // block_size

    for block in range(n_blocks):
        simulation.step(block_size)
        elapsed_ns = (block + 1) * 10
        wall_time = time.time() - t0
        speed = elapsed_ns / (wall_time / 3600)  # ns/hour
        print(f"  进度: {elapsed_ns}/{duration_ns} ns "
              f"({100*elapsed_ns/duration_ns:.0f}%) | "
              f"速度: {speed:.1f} ns/h | "
              f"壁钟: {wall_time/3600:.1f}h")

    # 剩余步数
    remaining = production_steps - n_blocks * block_size
    if remaining > 0:
        simulation.step(remaining)

    print(f"  生产MD完成! 耗时: {(time.time()-t0)/3600:.2f}h")
    print(f"  轨迹: {dcd_file}")

    # 保存最终状态
    state = simulation.context.getState(getPositions=True, getVelocities=True)
    with open(os.path.join(output_dir, 'production_final.pdb'), 'w') as f:
        PDBFile.writeFile(simulation.topology, state.getPositions(), f)

    simulation.reporters.clear()

    # ═══════════════════════════════════════════════════
    # 阶段 7: 降温 (target_temp → 300K)
    # ═══════════════════════════════════════════════════
    print(f"\n{'─'*40}")
    print(f"阶段 7: 降温 {target_temp}K → 300K "
          f"({MD_PARAMS['cooling_time_ns']}ns) + "
          f"300K平衡 ({MD_PARAMS['post_cooling_ns']}ns)")
    t0 = time.time()

    cooling_log = os.path.join(output_dir, 'cooling.log')
    cooling_dcd = os.path.join(output_dir, 'cooling.dcd')

    simulation.reporters.append(StateDataReporter(
        cooling_log, log_interval_steps(),
        step=True, time=True, temperature=True,
        potentialEnergy=True,
    ))
    simulation.reporters.append(DCDReporter(
        cooling_dcd, report_interval_steps()
    ))

    # 降温
    cool_range = target_temp - 300
    cooling_steps = steps_from_ns(MD_PARAMS['cooling_time_ns'])

    if cool_range > 0:
        steps_per_dec = cooling_steps // cool_range
        for delta_T in range(1, cool_range + 1):
            current_temp = target_temp - delta_T
            simulation.integrator.setTemperature(current_temp * unit.kelvin)
            for i in range(system.getNumForces()):
                force = system.getForce(i)
                if isinstance(force, MonteCarloBarostat):
                    force.setDefaultTemperature(current_temp * unit.kelvin)
                    break
            simulation.context.reinitialize(preserveState=True)
            simulation.step(steps_per_dec)

    # 300K后平衡
    post_steps = steps_from_ns(MD_PARAMS['post_cooling_ns'])
    simulation.step(post_steps)

    # 保存降温后最终构象
    state = simulation.context.getState(getPositions=True)
    with open(os.path.join(output_dir, 'final_cooled.pdb'), 'w') as f:
        PDBFile.writeFile(simulation.topology, state.getPositions(), f)

    print(f"  降温完成! 耗时: {time.time()-t0:.1f}s")

    simulation.reporters.clear()

    # ═══════════════════════════════════════════════════
    # 总结
    # ═══════════════════════════════════════════════════
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"模拟完成: {sim_name}")
    print(f"  总壁钟时间: {total_time/3600:.2f} h")
    print(f"  输出目录: {output_dir}")
    print(f"  轨迹文件: production.dcd")
    print(f"  检查点: checkpoint.chk")
    print(f"{'='*60}")


def main():
    ensure_dirs()
    args = parse_args()
    run_md(args)


if __name__ == '__main__':
    main()
