#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
绘制光诱导电子配对势能在不同qL和omega_L条件下的二维等高线图

该脚本根据Schrieffer-Wolff变换得到的有效配对势能公式：
V_pair(k,k') = (Q/(γ²ε₀))(e²/(qL² + κ²)) + |g|²/(ħv₀qL - ħωL)
绘制在不同qL和omega_L条件下的势能分布图，展示库仑排斥与光子介导吸引的竞争关系。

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
from math import pi

# 创建保存图像的目录
if not os.path.exists('../figs'):
    os.makedirs('../figs')

# 物理常数 (使用Fig2.py中的单位)
hbar = 0.6582        # 约化普朗克常量 (eV·fs)
epsilon0 = 0.0553    # 真空介电常数 (e^2 eV^{-1} nm^{-1})
me = 5.685           # 电子质量 (eV·fs^2·nm^{-2})
vc = 299.8           # 光速 (nm/fs)
e = 1.0              # 电子电荷 (e)

# 系统参数
gamma = 1.4           # 洛伦兹因子
beta = 0.7            # 速度与光速比
v0 = beta * vc        # 电子初始速度 (nm/fs)
kappa = 0.03          # 横向动量扩散 (1/nm)
Q = 0.0005            # 倒易空间有效体积 (归一化) - 调整为更小的值以使图像更加美观
g_abs = 0.01           # 耦合常数绝对值 (eV) - 调整为更合理的值

# 设置APS风格的绘图参数
def set_aps_style():
    """设置Matplotlib的绘图风格以符合APS期刊的要求"""
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    plt.rcParams['xtick.direction'] = 'in'      # 将x周的刻度线方向设置向内
    plt.rcParams['ytick.direction'] = 'in'      # 将y轴的刻度方向设置向内
    
    # 设置全局字体大小
    plt.rcParams['font.size'] = 12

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

def calculate_pairing_potential(qL, omega_L):
    """
    计算配对势能
    
    参数:
    qL (array): 纵向动量传递 (1/nm)
    omega_L (array): 激光频率 (1/fs)
    
    返回:
    V_pair (2D array): 配对势能 (eV)
    """
    # 创建网格
    qL_grid, omega_L_grid = np.meshgrid(qL, omega_L, indexing='ij')
    
    # 库仑排斥项 (eV)
    V_coulomb = (Q / (gamma**2 * epsilon0)) * (e**2 / (qL_grid**2 + kappa**2))
    
    # 光子介导项 (eV)
    denominator = hbar * v0 * qL_grid - hbar * omega_L_grid
    # 添加小的正则化项以避免在共振线上的奇点
    denominator = denominator + 1e-6 * np.sign(denominator)
    V_photon = g_abs**2 / denominator
    
    # 总配对势能 (eV)
    V_pair = V_coulomb + V_photon
    
    return V_pair, V_coulomb, V_photon

def plot_pairing_potential():
    """绘制配对势能的二维等高线图，以qL为横坐标，ωL为纵坐标，V为颜色投影"""
    # 应用APS风格
    set_aps_style()
    
    # 根据要求调整qL范围，使hbar*v0*qL在0.8eV到2eV范围内
    # 计算qL的范围：qL = omega/v0，其中hbar*omega在0.8-2eV范围内
    qL_min = 0.8 / (hbar * v0)  # 对应hbar*omega=0.8eV
    qL_max = 2.0 / (hbar * v0)  # 对应hbar*omega=2.0eV
    
    # 创建线性空间
    n_points = 500
    qL = np.linspace(qL_min, qL_max, n_points)
    
    # 设置omega_L范围，使hbar*omega_L在0.8eV到2eV范围内
    omega_L_min = 0.8 / hbar
    omega_L_max = 2.0 / hbar
    omega_L = np.linspace(omega_L_min, omega_L_max, n_points)
    
    # 计算势能
    V_pair, V_coulomb, V_photon = calculate_pairing_potential(qL, omega_L)
    
    # 创建共振线的数据
    qL_res = np.linspace(qL_min, qL_max, 100)
    omega_L_res = v0 * qL_res / hbar
    
    # 设置图像
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 归一化颜色映射，使零值为白色
    max_abs_val = np.abs(V_pair).max()
    # 限制颜色范围以更好地显示正负变化
    max_display_val = min(max_abs_val, 5)  # 进一步减小显示范围，使正负变化更加明显
    norm = TwoSlopeNorm(vmin=-max_display_val, vcenter=0, vmax=max_display_val)
    
    # 绘制总配对势能
    im = ax.contourf(qL, omega_L * hbar, V_pair, 100, cmap='RdBu_r', norm=norm)
    ax.plot(qL_res, omega_L_res * hbar, 'k--', linewidth=2, label='Resonance: $\omega_L = v_0 q_L$')
    
    # 添加等值线，使用更多的等值线以显示过渡区域
    contour_levels = [-3, -2, -1, -0.5, -0.2, 0, 0.2, 0.5, 1, 2, 3]  # 更细致的等值线
    contour = ax.contour(qL, omega_L * hbar, V_pair, levels=contour_levels, colors='k', linewidths=0.5)
    ax.clabel(contour, inline=True, fontsize=10, fmt='%1.1f eV')
    
    ax.set_title('Light-Induced Electron Pairing Potential $V_{pair}(q_L, \omega_L)$', fontsize=16)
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
    plt.savefig('../figures/pairing_potential.png', dpi=300, bbox_inches='tight')
    
    np.savez('../data/pairing_potential_data.npz', qL=qL, omega_L=omega_L, V_pair=V_pair)
    
    # 打印一些参考值
    qL_mid = (qL_max + qL_min) / 2
    print(f"参考值:")
    print(f"qL={qL_mid:.3f} 1/nm, 共振频率 hbar*omega={v0*qL_mid:.3f} eV")
    print(f"库仑势能在qL={qL_mid:.3f}处: {(Q/(gamma**2*epsilon0))*(e**2/(qL_mid**2+kappa**2)):.3f} eV")
    
    # 计算并打印V=0的等值线位置
    print(f"在共振线附近，V=0的等值线位置:")
    zero_crossings_found = False
    for i in range(len(qL)):
        for j in range(len(omega_L)-1):
            if V_pair[i,j] * V_pair[i,j+1] <= 0:  # 使用<=0以捕获精确的零值
                print(f"  qL={qL[i]:.4f} 1/nm, hbar*omega={omega_L[j]*hbar:.4f} eV")
                zero_crossings_found = True
                break
    
    if not zero_crossings_found:
        print("  未找到V=0的等值线，请进一步调整参数")
        # 打印最小值和最大值以帮助调整
        print(f"  V_pair的最小值: {np.min(V_pair):.2f} eV")
        print(f"  V_pair的最大值: {np.max(V_pair):.2f} eV")
    
    print(f"图像已保存到 '../figures/pairing_potential.png'")

if __name__ == "__main__":
    plot_pairing_potential() 