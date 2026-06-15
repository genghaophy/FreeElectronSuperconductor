#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
绘制光诱导电子配对势能在不同hbar*v0*qL和|g|条件下的二维等高线图

该脚本根据Schrieffer-Wolff变换得到的有效配对势能公式：
V_pair(k,k') = (Q/(γ²ε₀))(e²/(qL² + κ²)) + |g|²/(ħv₀qL - ħωL)
绘制在给定v0和ωL条件下，不同hbar*v0*qL和|g|条件下的势能分布图。

使用与项目中Fig2.py相同的单位系统：
- 能量单位：eV
- 长度单位：nm
- 时间单位：fs
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable
import os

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
v0_fixed = 0.7 * vc  # 固定的电子速度 (nm/fs)
omega_L = 1.4 / hbar # 激光频率 (1/fs)，对应光子能量1.4 eV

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
    plt.rcParams['figure.figsize'] = [5, 4]  # 单栏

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

def calculate_pairing_potential(hvqL, g_abs_range, omega_L, Q, kappa, v0_fixed):
    """
    计算配对势能
    
    参数:
    hvqL (array): hbar*v0*qL值范围 (eV)
    g_abs_range (array): 耦合常数绝对值范围 (eV)
    omega_L (float): 光子频率 (1/fs)
    Q (float): 倒易空间有效体积 (归一化)
    kappa (float): 横向动量扩散 (1/nm)
    v0_fixed (float): 固定的电子速度 (nm/fs)
    
    返回:
    V_pair (2D array): 配对势能 (eV)
    V_coulomb (2D array): 库仑势能 (eV)
    V_photon (2D array): 光子介导势能 (eV)
    mask (2D array): 标记满足条件 hvqL - hbar*omega_L < 0 的区域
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
    denominator = hvqL_grid - hbar * omega_L
    # 创建掩码，标记满足条件 hvqL - hbar*omega_L < 0 的区域
    mask = denominator < 0
    
    # 添加小的正则化项以避免在共振线上的奇点
    denominator = denominator + 1e-6 * np.sign(denominator)
    V_photon = np.zeros_like(V_coulomb)
    for i in range(len(g_abs_range)):
        V_photon[:, i] = g_abs_grid[0, i]**2 / denominator[:, i]
    
    # 总配对势能 (eV)
    V_pair = V_coulomb + V_photon
    
    return V_pair, V_coulomb, V_photon, mask

def plot_pairing_potential():
    """
    使用默认参数绘制配对势能的二维等高线图，以hbar*v0*qL为横坐标，|g|为纵坐标，V为颜色投影
    """
    # 默认参数
    Q = 0.00006         # 倒易空间有效体积 (归一化)
    kappa = 0.1        # 横向动量扩散 (1/nm)
    apply_mask = True  # 是否只显示满足条件 hvqL - hbar*omega_L < 0 的区域
    output_file = '../figures/pairing_potential_hvqL_g_abs.png'
    
    # 应用APS风格
    set_aps_style()
    
    # 计算共振能量
    hvqL_res = hbar * omega_L
    
    # 设置hvqL和g_abs的范围
    hvqL_min = hvqL_res * 0.7  # 最小能量，确保包含共振点附近
    hvqL_max = hvqL_res * 0.9  # 最大能量
    g_abs_min = 0.01  # 最小耦合常数 (eV)
    g_abs_max = 0.2   # 最大耦合常数 (eV)
    
    # 创建线性空间
    n_points = 2000
    hvqL = np.linspace(hvqL_min, hvqL_max, n_points)
    g_abs_range = np.linspace(g_abs_min, g_abs_max, n_points)
    
    # 计算势能
    V_pair, V_coulomb, V_photon, mask = calculate_pairing_potential(hvqL, g_abs_range, omega_L, Q, kappa, v0_fixed)
    
    # 设置图像
    fig, ax = plt.subplots()
    
    # 根据apply_mask参数决定是否应用掩码
    if apply_mask:
        V_pair_plot = np.copy(V_pair)
        for i in range(len(g_abs_range)):
            V_pair_plot[~mask[:, i], i] = np.nan
    else:
        V_pair_plot = V_pair
    
    # 归一化颜色映射，使零值为白色
    vmin = np.nanmin(V_pair_plot)
    vmax = np.nanmax(V_pair_plot)
    norm = TwoSlopeNorm(vmin=vmin, vmax=vmax, vcenter=0)
    
    # 绘制总配对势能
    im = ax.pcolormesh(hvqL, g_abs_range, V_pair_plot.T, cmap='RdBu', norm=norm, shading='gouraud', rasterized=True)
    
    # 添加共振线的垂直线
    if hvqL_min <= hvqL_res <= hvqL_max:
        ax.axvline(x=hvqL_res, color='k', linestyle='--', linewidth=2, 
                   label=f'Resonance: $\hbar v_0 q_L = \hbar\omega_L = {hbar*omega_L:.2f}$ eV')
    
    # 添加等值线
    contour_levels = [0.0]
    contour = ax.contour(hvqL, g_abs_range, V_pair_plot, levels=contour_levels, colors='k', linewidths=0.5, linestyles='--')
    ax.clabel(contour, inline=True, fontsize=14, fmt='0 eV', manual=False, inline_spacing=10)
    
    ax.set_xlabel('$\hbar v_0 q_L$ (eV)', fontsize=14)
    ax.set_ylabel('$|g|$ (eV)', fontsize=14)
    
    # 添加颜色条
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cbar = plt.colorbar(im, cax=cax)
    cbar.set_label('Pairing Potential (eV)', fontsize=14)
    cbar.set_ticks([-0.2, -0.1, 0.0])
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    
    # Save data
    np.savez('../data/pairing_potential_data.npz', hvqL=hvqL, g_abs_range=g_abs_range, V_pair=V_pair_plot)
    
    # 打印一些参考值
    hvqL_mid = (hvqL_max + hvqL_min) / 2
    qL_mid = hvqL_mid / (hbar * v0_fixed)
    gamma = calculate_gamma(v0_fixed)
    print(f"参考值:")
    print(f"固定电子速度: v0/c = {v0_fixed/vc:.3f}")
    print(f"洛伦兹因子: gamma = {gamma:.3f}")
    print(f"固定光子能量: hbar*omega_L = {hbar*omega_L:.3f} eV")
    print(f"共振能量: hbar*v0*qL_res = {hvqL_res:.3f} eV")
    print(f"对应的动量传递: qL_res = {hvqL_res/(hbar*v0_fixed):.4f} 1/nm")
    print(f"库仑势能在hbar*v0*qL={hvqL_mid:.3f} eV处: {(Q/(gamma**2*epsilon0))*(e**2/((hvqL_mid/(hbar*v0_fixed))**2+kappa**2)):.3f} eV")
    
    print(f"图像已保存到 '{output_file}'")

if __name__ == "__main__":
    plot_pairing_potential() 