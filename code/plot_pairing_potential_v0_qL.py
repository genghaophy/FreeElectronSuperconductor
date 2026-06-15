#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
绘制光诱导电子配对势能在不同v0和qL条件下的二维等高线图

该脚本根据Schrieffer-Wolff变换得到的有效配对势能公式：
V_pair(k,k') = (Q/(γ²ε₀))(e²/(qL² + κ²)) + |g|²/(ħv₀qL - ħωL)
绘制在给定ωL条件下，不同v0和qL条件下的势能分布图，
并且限制在ħv₀qL - ħωL < 0的区域（即光子介导项为负值的区域）。

使用与项目中Fig2.py相同的单位系统：
- 能量单位：eV
- 长度单位：nm
- 时间单位：fs
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import matplotlib.ticker as ticker
from mpl_toolkits.axes_grid1 import make_axes_locatable
import os
import argparse
from math import pi

# 创建保存图像的目录
if not os.path.exists('../figs'):
    os.makedirs('../figs')

# 物理常数 (使用eV nm fs e作为基本单位)
hbar = 0.6582        # 约化普朗克常量 (eV·fs)
epsilon0 = 0.0553    # 真空介电常数 (e^2 eV^{-1} nm^{-1})
me = 5.685           # 电子质量 (eV·fs^2·nm^{-2})
vc = 299.8           # 光速 (nm/fs)
e = 1.0              # 电子电荷 (e)

# 系统参数
# gamma = 1.4           # 洛伦兹因子 - 不再使用固定值
g_abs_default = 0.01    # 耦合常数绝对值默认值 (eV)
omega_L_default = 1.4 / hbar  # 默认的激光频率 (1/fs)，对应光子能量1.4 eV

def set_aps_style():
    """设置Matplotlib的绘图风格以符合APS期刊的要求"""
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    plt.rcParams['xtick.direction'] = 'in'      # 将x周的刻度线方向设置向内
    plt.rcParams['ytick.direction'] = 'in'      # 将y轴的刻度方向设置向内
    
    # 设置全局字体大小
    plt.rcParams['font.size'] = 12
    plt.rcParams['font.family'] = 'sans-serif'        # Set generic font family
    plt.rcParams['font.sans-serif'] = ['Arial']       # Specify Arial as priority

    # 设置轴标签的字体大小
    plt.rcParams['axes.labelsize'] = 14

    # 设置刻度标签的字体大小
    plt.rcParams['xtick.labelsize'] = 12
    plt.rcParams['ytick.labelsize'] = 12

    # 设置图例的字体大小
    plt.rcParams['legend.fontsize'] = 12

    # 设置线宽
    plt.rcParams['lines.linewidth'] = 1.5

    # 设置图像分辨率
    plt.rcParams['figure.dpi'] = 300

    # 设置图像大小（例如，单栏宽度约为3.39英寸，双栏宽度约为6.78英寸）
    plt.rcParams['figure.figsize'] = [6.78, 5.08]  # 双栏

    # 设置图例位置和样式
    plt.rcParams['legend.loc'] = 'best'
    plt.rcParams['legend.frameon'] = True
    plt.rcParams['svg.fonttype'] = 'none'

def calculate_gamma(v0):
    """
    计算洛伦兹因子
    
    参数:
    v0 (float or array): 电子速度 (nm/fs)
    
    返回:
    gamma (float or array): 洛伦兹因子
    """
    beta = v0 / vc
    return 1 / np.sqrt(1 - beta**2)

def calculate_pairing_potential(v0, qL, Q, kappa, omega_L, g_abs=g_abs_default):
    """
    计算配对势能
    
    参数:
    v0 (array): 电子初始速度 (nm/fs)
    qL (array): 纵向动量传递 (1/nm)
    Q (float): 倒易空间有效体积 (归一化)
    kappa (float): 横向动量扩散 (1/nm)
    omega_L (float): 光子频率 (1/fs)
    g_abs (float): 耦合常数绝对值 (eV)，默认为g_abs_default
    
    返回:
    V_pair (2D array): 配对势能 (eV)
    V_coulomb (2D array): 库仑势能 (eV)
    V_photon (2D array): 光子介导势能 (eV)
    mask (2D array): 标记满足条件 hbar*v0*qL - hbar*omega_L < 0 的区域
    """
    # 创建网格
    v0_grid, qL_grid = np.meshgrid(v0, qL, indexing='ij')
    
    # 计算洛伦兹因子
    gamma_grid = calculate_gamma(v0_grid)
    
    # 库仑排斥项 (eV)
    V_coulomb = (Q / (gamma_grid**2 * epsilon0)) * (e**2 / (qL_grid**2 + kappa**2))
    
    # 光子介导项 (eV)
    denominator = hbar * v0_grid * qL_grid - hbar * omega_L
    # 创建掩码，标记满足条件 hbar*v0*qL - hbar*omega_L < 0 的区域
    mask = denominator < 0
    
    # 添加小的正则化项以避免在共振线上的奇点
    denominator = denominator + 1e-6 * np.sign(denominator)
    V_photon = g_abs**2 / denominator
    
    # 总配对势能 (eV)
    V_pair = V_coulomb + V_photon
    
    return V_pair, V_coulomb, V_photon, mask

def calculate_pairing_potential_qL_omegaL(qL, omega_L, v0_fixed, Q, kappa, g_abs=g_abs_default):
    """
    计算固定v0下，不同qL和omega_L条件下的配对势能
    
    参数:
    qL (array): 纵向动量传递 (1/nm)
    omega_L (array): 光子频率 (1/fs)
    v0_fixed (float): 固定的电子速度 (nm/fs)
    Q (float): 倒易空间有效体积 (归一化)
    kappa (float): 横向动量扩散 (1/nm)
    g_abs (float): 耦合常数绝对值 (eV)，默认为g_abs_default
    
    返回:
    V_pair (2D array): 配对势能 (eV)
    V_coulomb (2D array): 库仑势能 (eV)
    V_photon (2D array): 光子介导势能 (eV)
    mask (2D array): 标记满足条件 hbar*v0_fixed*qL - hbar*omega_L < 0 的区域
    """
    # 创建网格
    qL_grid, omega_L_grid = np.meshgrid(qL, omega_L, indexing='ij')
    
    # 计算洛伦兹因子
    gamma = calculate_gamma(v0_fixed)
    
    # 库仑排斥项 (eV)
    V_coulomb = (Q / (gamma**2 * epsilon0)) * (e**2 / (qL_grid**2 + kappa**2))
    
    # 光子介导项 (eV)
    denominator = hbar * v0_fixed * qL_grid - hbar * omega_L_grid
    # 创建掩码，标记满足条件 hbar*v0_fixed*qL - hbar*omega_L < 0 的区域
    mask = denominator < 0
    
    # 添加小的正则化项以避免在共振线上的奇点
    denominator = denominator + 1e-6 * np.sign(denominator)
    V_photon = g_abs**2 / denominator
    
    # 总配对势能 (eV)
    V_pair = V_coulomb + V_photon
    
    return V_pair, V_coulomb, V_photon, mask

def calculate_pairing_potential_qL_g_abs(qL, g_abs_range, v0_fixed, omega_L_fixed, Q, kappa):
    """
    计算固定v0和omega_L下，不同qL和g_abs条件下的配对势能
    
    参数:
    qL (array): 纵向动量传递 (1/nm)
    g_abs_range (array): 耦合常数绝对值范围 (eV)
    v0_fixed (float): 固定的电子速度 (nm/fs)
    omega_L_fixed (float): 固定的光子频率 (1/fs)
    Q (float): 倒易空间有效体积 (归一化)
    kappa (float): 横向动量扩散 (1/nm)
    
    返回:
    V_pair (2D array): 配对势能 (eV)
    V_coulomb (2D array): 库仑势能 (eV)
    V_photon (2D array): 光子介导势能 (eV)
    mask (2D array): 标记满足条件 hbar*v0_fixed*qL - hbar*omega_L_fixed < 0 的区域
    """
    # 创建网格
    qL_grid, g_abs_grid = np.meshgrid(qL, g_abs_range, indexing='ij')
    
    # 计算洛伦兹因子
    gamma = calculate_gamma(v0_fixed)
    
    # 库仑排斥项 (eV)
    V_coulomb = (Q / (gamma**2 * epsilon0)) * (e**2 / (qL_grid**2 + kappa**2))
    
    # 光子介导项 (eV)
    denominator = hbar * v0_fixed * qL_grid - hbar * omega_L_fixed
    # 创建掩码，标记满足条件 hbar*v0_fixed*qL - hbar*omega_L_fixed < 0 的区域
    mask = denominator < 0
    
    # 添加小的正则化项以避免在共振线上的奇点
    denominator = denominator + 1e-6 * np.sign(denominator)
    V_photon = g_abs_grid**2 / denominator
    
    # 总配对势能 (eV)
    V_pair = np.zeros_like(V_coulomb)
    for i in range(len(g_abs_range)):
        V_pair[:, i] = V_coulomb[:, 0] + V_photon[:, i]
    
    return V_pair, V_coulomb, V_photon, mask

def calculate_pairing_potential_hvqL_g_abs(hvqL, g_abs_range, omega_L_fixed, Q, kappa, v0_fixed):
    """
    计算固定v0和omega_L下，不同hbar*v0*qL和g_abs条件下的配对势能
    
    参数:
    hvqL (array): hbar*v0*qL值范围 (eV)
    g_abs_range (array): 耦合常数绝对值范围 (eV)
    omega_L_fixed (float): 固定的光子频率 (1/fs)
    Q (float): 倒易空间有效体积 (归一化)
    kappa (float): 横向动量扩散 (1/nm)
    v0_fixed (float): 固定的电子速度 (nm/fs)
    
    返回:
    V_pair (2D array): 配对势能 (eV)
    V_coulomb (2D array): 库仑势能 (eV)
    V_photon (2D array): 光子介导势能 (eV)
    mask (2D array): 标记满足条件 hvqL - hbar*omega_L_fixed < 0 的区域
    """
    # 创建网格
    hvqL_grid, g_abs_grid = np.meshgrid(hvqL, g_abs_range, indexing='ij')
    
    # 计算对应的qL值
    qL_grid = hvqL_grid / (hbar * v0_fixed)
    
    # 计算洛伦兹因子
    gamma = calculate_gamma(v0_fixed)
    
    # 库仑排斥项 (eV)
    V_coulomb = (Q / (gamma**2 * epsilon0)) * (e**2 / (qL_grid**2 + kappa**2))
    
    # 光子介导项 (eV)
    denominator = hvqL_grid - hbar * omega_L_fixed
    # 创建掩码，标记满足条件 hvqL - hbar*omega_L_fixed < 0 的区域
    mask = denominator < 0
    
    # 添加小的正则化项以避免在共振线上的奇点
    denominator = denominator + 1e-6 * np.sign(denominator)
    V_photon = np.zeros_like(V_coulomb)
    for i in range(len(g_abs_range)):
        V_photon[:, i] = g_abs_grid[0, i]**2 / denominator[:, i]
    
    # 总配对势能 (eV)
    V_pair = V_coulomb + V_photon
    
    return V_pair, V_coulomb, V_photon, mask

def plot_pairing_potential_v0_qL(Q=0.0001, kappa=0.1, omega_L=omega_L_default, g_abs=g_abs_default, apply_mask=True, output_file='../figs/pairing_potential_v0_qL.png', max_display_val=2):
    """
    绘制配对势能的二维等高线图，以v0为横坐标，qL为纵坐标，V为颜色投影
    
    参数:
    Q (float): 倒易空间有效体积 (归一化)，默认为0.0001
    kappa (float): 横向动量扩散 (1/nm)，默认为0.1
    omega_L (float): 光子频率 (1/fs)，默认为omega_L_default
    g_abs (float): 耦合常数绝对值 (eV)，默认为g_abs_default
    apply_mask (bool): 是否只显示满足条件 hbar*v0*qL - hbar*omega_L < 0 的区域，默认为True
    output_file (str): 输出图像文件路径，默认为'../figs/pairing_potential_v0_qL.png'
    max_display_val (float): 颜色映射的最大显示值，默认为2
    """
    # 应用APS风格
    set_aps_style()
    
    # 设置v0和qL的范围
    v0_min = 0.1 * vc  # 最小速度为光速的10%
    v0_max = 0.9 * vc  # 最大速度为光速的90%
    qL_min = 0.005     # 最小动量传递 (1/nm)
    qL_max = 0.05      # 最大动量传递 (1/nm)
    
    # 创建线性空间
    n_points = 500
    v0 = np.linspace(v0_min, v0_max, n_points)
    qL = np.linspace(qL_min, qL_max, n_points)
    
    # 计算势能
    V_pair, V_coulomb, V_photon, mask = calculate_pairing_potential(v0, qL, Q, kappa, omega_L, g_abs)
    
    # 创建共振线的数据 (v0*qL = omega_L)
    v0_res = np.linspace(v0_min, v0_max, 100)
    qL_res = omega_L / v0_res
    
    # 设置图像
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 根据apply_mask参数决定是否应用掩码
    if apply_mask:
        V_pair_plot = np.copy(V_pair)
        V_pair_plot[~mask] = np.nan
    else:
        V_pair_plot = V_pair
    
    # 归一化颜色映射，使零值为白色
    # 限制颜色范围以更好地显示正负变化
    norm = TwoSlopeNorm(vmin=-max_display_val, vcenter=0, vmax=max_display_val)
    
    # 绘制总配对势能
    im = ax.pcolormesh(v0 / vc, qL, V_pair_plot.T, cmap='RdBu_r', norm=norm, shading='gouraud', rasterized=True)
    ax.plot(v0_res / vc, qL_res, 'k--', linewidth=2, label='Resonance: $v_0 q_L = \omega_L$')
    
    # 添加等值线
    contour = ax.contour(qL, v0, V_pair_plot, levels=[0.0], colors='k', linewidths=1.5)
    # 修改等值线标签位置和格式
    ax.clabel(contour, inline=True, fontsize=14, fmt='0 eV', inline_spacing=10)
    
    # 设置标题，包含参数信息
    title = f'Light-Induced Electron Pairing Potential at $\hbar\omega_L = {hbar*omega_L:.2f}$ eV\n'
    title += f'$|g| = {g_abs:.4f}$ eV, $Q = {Q:.6f}$, $\kappa = {kappa:.2f}$ 1/nm'
    ax.set_title(title, fontsize=16)
    
    ax.set_xlabel('Electron Velocity $v_0/c$', fontsize=14)
    ax.set_ylabel('Longitudinal Momentum Transfer $q_L$ (1/nm)', fontsize=14)
    ax.legend(loc='upper right')
    
    # 添加颜色条
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cbar = plt.colorbar(im, cax=cax)
    cbar.set_label('Pairing Potential (eV)', fontsize=14)
    
    # 添加网格
    ax.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    
    # 打印一些参考值
    v0_mid = (v0_max + v0_min) / 2
    qL_mid = (qL_max + qL_min) / 2
    gamma_mid = calculate_gamma(v0_mid)
    print(f"参考值:")
    print(f"固定光子能量: hbar*omega_L = {hbar*omega_L:.3f} eV")
    print(f"耦合常数: |g| = {g_abs:.4f} eV")
    print(f"v0/c = {v0_mid/vc:.3f}, qL = {qL_mid:.3f} 1/nm")
    print(f"洛伦兹因子: gamma = {gamma_mid:.3f}")
    print(f"hbar*v0*qL = {hbar*v0_mid*qL_mid:.3f} eV")
    print(f"库仑势能在qL={qL_mid:.3f}处: {(Q/(gamma_mid**2*epsilon0))*(e**2/(qL_mid**2+kappa**2)):.3f} eV")
    
    # 计算并打印V=0的等值线位置
    print(f"在共振线附近，V=0的等值线位置:")
    zero_crossings_found = False
    for i in range(len(v0)):
        for j in range(len(qL)-1):
            if not apply_mask or (mask[i,j] and mask[i,j+1]):  # 根据apply_mask决定是否检查掩码
                if V_pair[i,j] * V_pair[i,j+1] <= 0:  # 使用<=0以捕获精确的零值
                    gamma_i = calculate_gamma(v0[i])
                    print(f"  v0/c={v0[i]/vc:.4f}, qL={qL[j]:.4f} 1/nm, gamma={gamma_i:.4f}, hbar*v0*qL={hbar*v0[i]*qL[j]:.4f} eV")
                    zero_crossings_found = True
                    break
    
    if not zero_crossings_found:
        print("  未找到V=0的等值线，请进一步调整参数")
        # 打印最小值和最大值以帮助调整
        print(f"  V_pair的最小值: {np.nanmin(V_pair_plot):.2f} eV")
        print(f"  V_pair的最大值: {np.nanmax(V_pair_plot):.2f} eV")
    
    print(f"图像已保存到 '{output_file}'")

def plot_pairing_potential_qL_omegaL(Q=0.0001, kappa=0.1, v0_fixed=0.5*vc, g_abs=g_abs_default, apply_mask=True, output_file='../figs/pairing_potential_qL_omegaL.png', max_display_val=2):
    """
    绘制配对势能的二维等高线图，以qL为横坐标，omega_L为纵坐标，V为颜色投影
    
    参数:
    Q (float): 倒易空间有效体积 (归一化)，默认为0.0001
    kappa (float): 横向动量扩散 (1/nm)，默认为0.1
    v0_fixed (float): 固定的电子速度 (nm/fs)，默认为0.5*vc
    g_abs (float): 耦合常数绝对值 (eV)，默认为g_abs_default
    apply_mask (bool): 是否只显示满足条件 hbar*v0_fixed*qL - hbar*omega_L < 0 的区域，默认为True
    output_file (str): 输出图像文件路径，默认为'../figs/pairing_potential_qL_omegaL.png'
    max_display_val (float): 颜色映射的最大显示值，默认为2
    """
    # 应用APS风格
    set_aps_style()
    
    # 设置qL和omega_L的范围
    qL_min = 0.04      # 最小动量传递 (1/nm)
    qL_max = 0.07      # 最大动量传递 (1/nm)
    
    # 计算共振频率
    omega_L_res = v0_fixed * (qL_min + qL_max) / 2  # 共振频率 (1/fs)
    
    # 设置omega_L范围为共振频率的±10%
    delta_omega = 0.1 * omega_L_res
    omega_L_min = omega_L_res - delta_omega
    omega_L_max = omega_L_res + delta_omega
    
    # 创建线性空间
    n_points = 500
    qL = np.linspace(qL_min, qL_max, n_points)
    omega_L = np.linspace(omega_L_min, omega_L_max, n_points)
    
    # 计算势能
    V_pair, V_coulomb, V_photon, mask = calculate_pairing_potential_qL_omegaL(qL, omega_L, v0_fixed, Q, kappa, g_abs)
    
    # 创建共振线的数据 (v0_fixed*qL = omega_L)
    qL_res = np.linspace(qL_min, qL_max, 100)
    omega_L_res_line = v0_fixed * qL_res
    
    # 设置图像
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 根据apply_mask参数决定是否应用掩码
    if apply_mask:
        V_pair_plot = np.copy(V_pair)
        V_pair_plot[~mask] = np.nan
    else:
        V_pair_plot = V_pair
    
    # 归一化颜色映射，使零值为白色
    # 限制颜色范围以更好地显示正负变化
    norm = TwoSlopeNorm(vmin=-max_display_val, vcenter=0, vmax=max_display_val)
    
    # 绘制总配对势能
    im = ax.pcolormesh(qL, hbar * omega_L, V_pair_plot.T, cmap='RdBu_r', norm=norm, shading='gouraud', rasterized=True)
    ax.plot(qL_res, hbar * omega_L_res_line, 'k--', linewidth=2, label='Resonance: $\omega_L = v_0 q_L$')
    
    # 添加等值线
    contour = ax.contour(qL, hbar * omega_L, V_pair_plot, levels=[0.0], colors='k', linewidths=1.5)
    # 修改等值线标签位置和格式
    ax.clabel(contour, inline=True, fontsize=14, fmt='0 eV', inline_spacing=10)
    
    # 设置标题，包含参数信息
    title = f'Light-Induced Electron Pairing Potential $V_{{pair}}(q_L, \omega_L)$\n'
    title += f'$v_0/c = {v0_fixed/vc:.2f}$, $|g| = {g_abs:.4f}$ eV, $Q = {Q:.6f}$, $\kappa = {kappa:.2f}$ 1/nm'
    ax.set_title(title, fontsize=16)
    
    ax.set_xlabel('Longitudinal Momentum Transfer $q_L$ (1/nm)', fontsize=14)
    ax.set_ylabel('Photon Energy $\hbar\omega_L$ (eV)', fontsize=14)
    ax.legend(loc='upper right')
    
    # 添加颜色条
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cbar = plt.colorbar(im, cax=cax)
    cbar.set_label('Pairing Potential (eV)', fontsize=14)
    
    # 添加网格
    ax.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    
    # 打印一些参考值
    qL_mid = (qL_max + qL_min) / 2
    omega_L_mid = (omega_L_max + omega_L_min) / 2
    gamma = calculate_gamma(v0_fixed)
    print(f"参考值:")
    print(f"固定电子速度: v0/c = {v0_fixed/vc:.3f}")
    print(f"洛伦兹因子: gamma = {gamma:.3f}")
    print(f"耦合常数: |g| = {g_abs:.4f} eV")
    print(f"共振频率: hbar*omega_L = {hbar*v0_fixed*qL_mid:.3f} eV")
    print(f"qL = {qL_mid:.3f} 1/nm")
    print(f"库仑势能在qL={qL_mid:.3f}处: {(Q/(gamma**2*epsilon0))*(e**2/(qL_mid**2+kappa**2)):.3f} eV")
    
    # 计算并打印V=0的等值线位置
    print(f"在共振线附近，V=0的等值线位置:")
    zero_crossings_found = False
    for i in range(len(qL)):
        for j in range(len(omega_L)-1):
            if not apply_mask or (mask[i,j] and mask[i,j+1]):  # 根据apply_mask决定是否检查掩码
                if V_pair[i,j] * V_pair[i,j+1] <= 0:  # 使用<=0以捕获精确的零值
                    print(f"  qL={qL[i]:.4f} 1/nm, hbar*omega_L={hbar*omega_L[j]:.4f} eV")
                    zero_crossings_found = True
                    break
    
    if not zero_crossings_found:
        print("  未找到V=0的等值线，请进一步调整参数")
        # 打印最小值和最大值以帮助调整
        print(f"  V_pair的最小值: {np.nanmin(V_pair_plot):.2f} eV")
        print(f"  V_pair的最大值: {np.nanmax(V_pair_plot):.2f} eV")
    
    print(f"图像已保存到 '{output_file}'")

def plot_pairing_potential_qL_g_abs(Q=0.0001, kappa=0.1, v0_fixed=0.5*vc, omega_L_fixed=omega_L_default, apply_mask=True, output_file='../figs/pairing_potential_qL_g_abs.png', max_display_val=0.03):
    """
    绘制配对势能的二维等高线图，以qL为横坐标，g_abs为纵坐标，V为颜色投影
    
    参数:
    Q (float): 倒易空间有效体积 (归一化)，默认为0.0001
    kappa (float): 横向动量扩散 (1/nm)，默认为0.1
    v0_fixed (float): 固定的电子速度 (nm/fs)，默认为0.5*vc
    omega_L_fixed (float): 固定的光子频率 (1/fs)，默认为omega_L_default
    apply_mask (bool): 是否只显示满足条件 hbar*v0_fixed*qL - hbar*omega_L_fixed < 0 的区域，默认为True
    output_file (str): 输出图像文件路径，默认为'../figs/pairing_potential_qL_g_abs.png'
    max_display_val (float): 颜色映射的最大显示值，默认为2
    """
    # 应用APS风格
    set_aps_style()
    
    # 计算共振点
    qL_res = omega_L_fixed / v0_fixed
    
    # 设置qL和g_abs的范围
    qL_min =  qL_res * 0.5 # 最小动量传递，确保包含共振点附近
    qL_max = qL_res * 0.9   # 最大动量传递
    g_abs_min = 0.01  # 最小耦合常数 (eV)
    g_abs_max = 0.2    # 最大耦合常数 (eV)
    
    # 创建线性空间
    n_points = 500
    qL = np.linspace(qL_min, qL_max, n_points)
    g_abs_range = np.linspace(g_abs_min, g_abs_max, n_points)
    
    # 计算势能
    V_pair, V_coulomb, V_photon, mask = calculate_pairing_potential_qL_g_abs(qL, g_abs_range, v0_fixed, omega_L_fixed, Q, kappa)
    
    # 设置图像
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 根据apply_mask参数决定是否应用掩码
    if apply_mask:
        V_pair_plot = np.copy(V_pair)
        for i in range(len(g_abs_range)):
            V_pair_plot[~mask[:, i], i] = np.nan
    else:
        V_pair_plot = V_pair
    
    # 归一化颜色映射，使零值为白色
    # 限制颜色范围以更好地显示正负变化
    # norm = TwoSlopeNorm(vmin=-max_display_val, vmax=max_display_val)
    
    vmin = np.nanmin(V_pair_plot)
    vmax = np.nanmax(V_pair_plot)
    # 绘制总配对势能
    im = ax.pcolormesh(qL, g_abs_range, V_pair_plot.T, cmap='RdBu_r', vmin=vmin, vmax=vmax, shading='gouraud', rasterized=True)
    
    # # 添加共振线的垂直线
    # if qL_min <= qL_res <= qL_max:
    #     ax.axvline(x=qL_res, color='k', linestyle='--', linewidth=2, 
    #                label=f'Resonance: $q_L = \\omega_L/v_0 = {qL_res:.4f}$ 1/nm')
    
    show_levels = False
    # 添加等值线，使用更多的等值线以显示过渡区域
    if show_levels:
        contour_levels = [-1.5, -1.0, -0.5, -0.2, -0.1, 0, 0.1, 0.2, 0.5, 1.0, 1.5]  # 细致的等值线

        contour = ax.contour(qL, g_abs_range, V_pair_plot.T, levels=contour_levels, colors='k', linewidths=0.5)
        ax.clabel(contour, inline=True, fontsize=10, fmt='%1.1f eV')
    
    # 设置标题，包含参数信息
    title = f'Light-Induced Electron Pairing Potential $V_{{pair}}(q_L, |g|)$\n'
    title += f'$v_0/c = {v0_fixed/vc:.2f}$, $\hbar\\omega_L = {hbar*omega_L_fixed:.2f}$ eV, $Q = {Q:.6f}$, $\kappa = {kappa:.2f}$ 1/nm'
    ax.set_title(title, fontsize=16)
    
    ax.set_xlabel('Longitudinal Momentum Transfer $q_L$ (1/nm)', fontsize=14)
    ax.set_ylabel('Coupling Constant $|g|$ (eV)', fontsize=14)
    ax.legend(loc='upper right')
    
    # 添加颜色条
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cbar = plt.colorbar(im, cax=cax)
    cbar.set_label('Pairing Potential (eV)', fontsize=14)
    
    # 添加网格
    # ax.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    
    # 打印一些参考值
    qL_mid = (qL_max + qL_min) / 2
    g_abs_mid = (g_abs_max + g_abs_min) / 2
    gamma = calculate_gamma(v0_fixed)
    print(f"参考值:")
    print(f"固定电子速度: v0/c = {v0_fixed/vc:.3f}")
    print(f"洛伦兹因子: gamma = {gamma:.3f}")
    print(f"固定光子能量: hbar*omega_L = {hbar*omega_L_fixed:.3f} eV")
    print(f"共振动量: qL_res = {qL_res:.4f} 1/nm")
    print(f"库仑势能在qL={qL_mid:.3f}处: {(Q/(gamma**2*epsilon0))*(e**2/(qL_mid**2+kappa**2)):.3f} eV")
    
    # 计算并打印V=0的等值线位置
    print(f"在不同耦合常数下，V=0的等值线位置:")
    zero_crossings_found = False
    for i in range(len(qL)):
        for j in range(len(g_abs_range)-1):
            if not apply_mask or (mask[i,j] and mask[i,j+1]):  # 根据apply_mask决定是否检查掩码
                if V_pair[i,j] * V_pair[i,j+1] <= 0:  # 使用<=0以捕获精确的零值
                    print(f"  qL={qL[i]:.4f} 1/nm, |g|={g_abs_range[j]:.4f} eV")
                    zero_crossings_found = True
                    break
    
    if not zero_crossings_found:
        print("  未找到V=0的等值线，请进一步调整参数")
        # 打印最小值和最大值以帮助调整
        print(f"  V_pair的最小值: {np.nanmin(V_pair_plot):.2f} eV")
        print(f"  V_pair的最大值: {np.nanmax(V_pair_plot):.2f} eV")
    
    print(f"图像已保存到 '{output_file}'")

def plot_pairing_potential_hvqL_g_abs(Q=0.0001, kappa=0.1, v0_fixed=0.5*vc, omega_L_fixed=omega_L_default, apply_mask=True, output_file='../figs/pairing_potential_hvqL_g_abs.png', max_display_val=0.3):
    """
    绘制配对势能的二维等高线图，以hbar*v0*qL为横坐标，g_abs为纵坐标，V为颜色投影
    
    参数:
    Q (float): 倒易空间有效体积 (归一化)，默认为0.0001
    kappa (float): 横向动量扩散 (1/nm)，默认为0.1
    v0_fixed (float): 固定的电子速度 (nm/fs)，默认为0.5*vc
    omega_L_fixed (float): 固定的光子频率 (1/fs)，默认为omega_L_default
    apply_mask (bool): 是否只显示满足条件 hbar*v0*qL - hbar*omega_L < 0 的区域，默认为True
    output_file (str): 输出图像文件路径，默认为'../figs/pairing_potential_hvqL_g_abs.png'
    max_display_val (float): 颜色映射的最大显示值，默认为0.3
    """
    # 应用APS风格
    set_aps_style()
    
    # 计算共振能量
    hvqL_res = hbar * omega_L_fixed
    
    # 设置hvqL和g_abs的范围
    hvqL_min = hvqL_res * 0.7  # 最小能量，确保包含共振点附近
    hvqL_max =  hvqL_res * 0.95  # 最大能量
    g_abs_min = 0.1  # 最小耦合常数 (eV)
    g_abs_max = 0.3   # 最大耦合常数 (eV)
    
    # 创建线性空间
    n_points = 2000
    hvqL = np.linspace(hvqL_min, hvqL_max, n_points)
    g_abs_range = np.linspace(g_abs_min, g_abs_max, n_points)
    
    # 计算势能
    V_pair, V_coulomb, V_photon, mask = calculate_pairing_potential_hvqL_g_abs(hvqL, g_abs_range, omega_L_fixed, Q, kappa, v0_fixed)
    
    # 设置图像
    fig, ax = plt.subplots(figsize=(5, 4))
    
    # 根据apply_mask参数决定是否应用掩码
    if apply_mask:
        V_pair_plot = np.copy(V_pair)
        for i in range(len(g_abs_range)):
            V_pair_plot[~mask[:, i], i] = np.nan
    else:
        V_pair_plot = V_pair
    
    # 归一化颜色映射，使零值为白色
    # 限制颜色范围以更好地显示正负变化
    vmin = np.nanmin(V_pair_plot)
    vmax = np.nanmax(V_pair_plot)
    norm = TwoSlopeNorm(vmin=vmin, vmax=vmax, vcenter=0)
    # 绘制总配对势能
    im = ax.pcolormesh(hvqL, g_abs_range, V_pair_plot.T, cmap='RdBu_r', norm=norm, shading='gouraud', rasterized=True)
    
    # 添加共振线的垂直线
    if hvqL_min <= hvqL_res <= hvqL_max:
        ax.axvline(x=hvqL_res, color='k', linestyle='--', linewidth=2, 
                   label=f'Resonance: $\hbar v_0 q_L = \hbar\omega_L = {hbar*omega_L_fixed:.2f}$ eV')
    
    # 添加等值线，使用更多的等值线以显示过渡区域
    # contour_levels = [-0.3, -0.2, -0.1, -0.05, -0.02, 0, 0.02, 0.05, 0.1, 0.2, 0.3]  # 细致的等值线
    contour_levels=[0.0]
    contour = ax.contour(hvqL, g_abs_range, V_pair_plot, levels=contour_levels, colors='k', linewidths=0.5, linestyles='--')
    
    # 修改等值线标签位置和格式
    ax.clabel(contour, inline=True, fontsize=14, fmt='0 eV', manual=False, inline_spacing=10)
    
    # 设置标题，包含参数信息
    title = f'Light-Induced Electron Pairing Potential $V_{{pair}}(\hbar v_0 q_L, |g|)$\n'
    title += f'$v_0/c = {v0_fixed/vc:.2f}$, $\hbar\omega_L = {hbar*omega_L_fixed:.2f}$ eV, $Q = {Q:.6f}$, $\kappa = {kappa:.2f}$ 1/nm'
    # ax.set_title(title, fontsize=16)
    
    ax.set_xlabel('$\hbar v_0 q_L$ (eV)', fontsize=14)
    ax.set_ylabel('$|g|$ (eV)', fontsize=14)
    # ax.legend(loc='upper right')
    
    # 添加颜色条
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cbar = plt.colorbar(im, cax=cax)
    cbar.set_label('Pairing Potential (eV)', fontsize=14)
    cbar.set_ticks([-0.8, -0.6, -0.4, -0.2, 0, 0.2])
    
    # 添加网格
    # ax.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    
    # 打印一些参考值
    hvqL_mid = (hvqL_max + hvqL_min) / 2
    g_abs_mid = (g_abs_max + g_abs_min) / 2
    qL_mid = hvqL_mid / (hbar * v0_fixed)
    gamma = calculate_gamma(v0_fixed)
    print(f"参考值:")
    print(f"固定电子速度: v0/c = {v0_fixed/vc:.3f}")
    print(f"洛伦兹因子: gamma = {gamma:.3f}")
    print(f"固定光子能量: hbar*omega_L = {hbar*omega_L_fixed:.3f} eV")
    print(f"共振能量: hbar*v0*qL_res = {hvqL_res:.3f} eV")
    print(f"对应的动量传递: qL_res = {hvqL_res/(hbar*v0_fixed):.4f} 1/nm")
    print(f"库仑势能在hbar*v0*qL={hvqL_mid:.3f} eV处: {(Q/(gamma**2*epsilon0))*(e**2/((hvqL_mid/(hbar*v0_fixed))**2+kappa**2)):.3f} eV")
    
    # 计算并打印V=0的等值线位置
    print(f"在不同耦合常数下，V=0的等值线位置:")
    zero_crossings_found = False
    for i in range(len(hvqL)):
        for j in range(len(g_abs_range)-1):
            if not apply_mask or (mask[i,j] and mask[i,j+1]):  # 根据apply_mask决定是否检查掩码
                if V_pair[i,j] * V_pair[i,j+1] <= 0:  # 使用<=0以捕获精确的零值
                    print(f"  hbar*v0*qL={hvqL[i]:.4f} eV, |g|={g_abs_range[j]:.4f} eV")
                    zero_crossings_found = True
                    break
    
    if not zero_crossings_found:
        print("  未找到V=0的等值线，请进一步调整参数")
        # 打印最小值和最大值以帮助调整
        print(f"  V_pair的最小值: {np.nanmin(V_pair_plot):.2f} eV")
        print(f"  V_pair的最大值: {np.nanmax(V_pair_plot):.2f} eV")
    
    print(f"图像已保存到 '{output_file}'")

if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='绘制光诱导电子配对势能在不同条件下的二维等高线图')
    parser.add_argument('--Q', type=float, default=0.0003, help='倒易空间有效体积 (归一化)，默认为0.0001')
    parser.add_argument('--kappa', type=float, default=0.1, help='横向动量扩散 (1/nm)，默认为0.1')
    parser.add_argument('--v0', type=float, default=0.5, help='固定的电子速度 (相对于光速c的比例)，默认为0.5')
    parser.add_argument('--omega_L', type=float, default=None, help='固定的光子频率 (eV)，默认为1.4 eV')
    parser.add_argument('--g_abs', type=float, default=g_abs_default, help=f'耦合常数绝对值 (eV)，默认为{g_abs_default}')
    parser.add_argument('--no-mask', action='store_true', help='不应用掩码，显示所有区域')
    parser.add_argument('--max-val', type=float, default=2, help='颜色映射的最大显示值，默认为2')
    parser.add_argument('--mode', type=str, choices=['v0_qL', 'qL_omegaL', 'qL_g_abs', 'hvqL_g_abs'], default='hvqL_g_abs', 
                        help='绘图模式：v0_qL (固定omega_L)、qL_omegaL (固定v0)、qL_g_abs (固定v0和omega_L) 或 hvqL_g_abs (固定v0和omega_L，以hbar*v0*qL为横坐标)，默认为qL_omegaL')
    parser.add_argument('--output', type=str, default=None, help='输出图像文件路径，默认根据模式自动设置')
    
    args = parser.parse_args()
    
    # 处理omega_L参数
    omega_L = omega_L_default
    if args.omega_L is not None:
        omega_L = args.omega_L / hbar  # 将eV转换为1/fs
    
    # 设置默认输出文件路径
    if args.output is None:
        if args.mode == 'v0_qL':
            args.output = f'../figures/pairing_potential_v0_qL_omegaL_{args.omega_L if args.omega_L else hbar*omega_L_default:.1f}eV_g{args.g_abs}_Q{args.Q}_kappa{args.kappa}.png'
        elif args.mode == 'qL_omegaL':
            args.output = f'../figures/pairing_potential_qL_omegaL_v0_{args.v0}_g{args.g_abs}_Q{args.Q}_kappa{args.kappa}.png'
        elif args.mode == 'qL_g_abs':
            args.output = f'../figures/pairing_potential_qL_g_abs_v0_{args.v0}_omegaL_{args.omega_L if args.omega_L else hbar*omega_L_default:.1f}eV_Q{args.Q}_kappa{args.kappa}.png'
        else:  # hvqL_g_abs
            #python plot_pairing_potential_v0_qL.py --Q 0.0003 --mode hvqL_g_abs --no-mask --kappa 0.1
            args.output = f'../figures/pairing_potential_hvqL_g_abs_v0_{args.v0}_omegaL_{args.omega_L if args.omega_L else hbar*omega_L_default:.1f}eV_Q{args.Q}_kappa{args.kappa}.png'
    
    # 根据模式调用相应的绘图函数
    if args.mode == 'v0_qL':
        plot_pairing_potential_v0_qL(
            Q=args.Q,
            kappa=args.kappa,
            omega_L=omega_L,
            g_abs=args.g_abs,
            apply_mask=not args.no_mask,
            output_file=args.output,
            max_display_val=args.max_val
        )
    elif args.mode == 'qL_omegaL':
        plot_pairing_potential_qL_omegaL(
            Q=args.Q,
            kappa=args.kappa,
            v0_fixed=args.v0 * vc,
            g_abs=args.g_abs,
            apply_mask=not args.no_mask,
            output_file=args.output,
            max_display_val=args.max_val
        )
    elif args.mode == 'qL_g_abs':
        plot_pairing_potential_qL_g_abs(
            Q=args.Q,
            kappa=args.kappa,
            v0_fixed=args.v0 * vc,
            omega_L_fixed=omega_L,
            apply_mask=not args.no_mask,
            output_file=args.output,
            max_display_val=args.max_val
        )
    else:  # hvqL_g_abs
        plot_pairing_potential_hvqL_g_abs(
            Q=args.Q,
            kappa=args.kappa,
            v0_fixed=args.v0 * vc,
            omega_L_fixed=omega_L,
            apply_mask=not args.no_mask,
            output_file=args.output,
            max_display_val=args.max_val
        ) 