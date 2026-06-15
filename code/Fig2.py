# %% [markdown]
# # 基本公式和单位
# 实空间两电子哈密顿量
# $$
# H = -i\hbar v_0 (\partial_{z_1}+\partial_{z_2}) -\frac{\hbar^2 (\partial_{z_1}^2+\partial_{z_2}^2)}{2\gamma^3 m}+V(z_1-z_2)
# $$
# with 
# $$
# V(z) = \frac{e^2}{4\pi \epsilon_0 \gamma^2}\frac{e^{-\kappa |z|}}{|z|}-\frac{V_0}{2}\cos q_L z
# $$
# with $V_0=2 |g|^2/(\hbar \omega_L-\hbar v_0 q_L )$
# 单位为
# $$
# \begin{aligned}
# & 1 e=1.602 \times 10^{-19} \mathrm{C} \\
# & 1 \mathrm{~s}=10^{15} \mathrm{fs} \\
# & \hbar=0.6582 \mathrm{eV} \cdot \mathrm{fs} \\
# & c=299.8 \mathrm{~nm} / \mathrm{fs} \\
# & q=1 e \\
# & m_e c^2=0.511 \mathrm{MeV} \\
# & \epsilon_0=55.26349406 e^2 \mathrm{eV}^{-1} \mu \mathrm{m}^{-1}=0.05526349406 \mathrm{e}^2 \mathrm{eV}^{-1} \mathrm{~nm}^{-1} \\
# \end{aligned}
# $$

# %% [markdown]
# # 典型PINEM 系统参数
# $\gamma = 1.4$, $beta = 0.7$, $\hbar \omega_L = 1.5 eV$, $\hbar v_0 q_L \sim \hbar \omega_L$

# %% [markdown]
# # 相对坐标下的运动
# $$
# H = -\frac{\hbar^2 \partial_{z}^2}{\gamma^3 m}+V(z)
# $$
# 
# $$
# V(z) = \frac{e^2}{4\pi \epsilon_0 \gamma^2}\frac{e^{-\kappa |z|}}{|z|}-\frac{V_0}{2}\cos q_L z
# $$

# %%
import numpy as np
import matplotlib.pylab as plt
from math import pi

hbar = 0.6582 #eV.fs
epsilon0 = 0.0553 # e^2 eV^{-1} nm^{-1}
me = 5.685 # eV.fs^2.nm^{-2}
vc = 299.8 # nm/fs
Red = r"#FF6347"
Purple = r"#9A0EEA"


# %%

# 可以添加绘图函数等
def set_aps_style():
    """
    设置Matplotlib的绘图风格以符合APS期刊的要求。
    """
    # 使用Seaborn的白色风格作为基础
    # sns.set(style="whitegrid")
    # sns.set(style="ticks")
    # 设置字体为Times New Roman，这是APS推荐的字体
    # plt.rcParams['font.family'] = 'Times New Roman'
    # plt.rcParams['font.sans-serif'] = ['Times New Roman']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False # 用来正常显示负号
    plt.rcParams['xtick.direction'] = 'in'#将x周的刻度线方向设置向内
    plt.rcParams['ytick.direction'] = 'in'#将y轴的刻度方向设置向内
    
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
    plt.rcParams['figure.figsize'] = [3.39, 2.54]  # 单栏
    # plt.rcParams['figure.figsize'] = [6.78, 5.08]  # 双栏

    # 设置图例位置和样式
    plt.rcParams['legend.loc'] = 'best'
    plt.rcParams['legend.frameon'] = True

set_aps_style()

# %%
gamma = 1.4
beta = 0.7
homL = 1.5
v0 = beta*vc
hv0qL = 1.4
dE = homL- hv0qL
qL = hv0qL/v0/hbar #1/nm
print(f"qL={qL:.2e} nm^-1, E2nd={hbar**2*qL**2/(2*gamma**3* me):.2e} eV,"+\
     f" Vee(z=1nm)={1/(4*pi*epsilon0*gamma**2):.2e}eV")

# %%
g=0.1
V0 = 2*g**2
Uq =  1#1/ epsilon0*gamma**2
# Generate some sample data
x = np.linspace(0, 1, 100)
y = V0 / x 
# Plot the data
plt.plot(x, y+Uq, color=Purple)
plt.plot(-x, -y+Uq, color=Purple)
plt.plot([-x[-1],x[-1]], [0, 0], "--", color="black")
plt.plot([-x[-1],x[-1]], [Uq, Uq], "-.", color=Red)
plt.plot([0, 0], [-y[1]+Uq, y[1]+Uq], "--", color="black")
# Add labels and title
plt.xlabel('$\Delta \omega_q$ ')
plt.ylabel('$V_q$ ')
plt.xticks([0])
plt.yticks([0, Uq], labels=["0", r"$U_{q_L}$"])
# plt.title('Plot of 1/x')
plt.axis("off")
plt.tight_layout()
# Show the plot
plt.savefig("../figures/Fig2_potential.png", dpi=300)
np.savetxt("../data/Fig2_potential_data_positive_x.csv", np.column_stack((x, y+Uq)), delimiter=',', header="delta_omega_q, V_q")
np.savetxt("../data/Fig2_potential_data_negative_x.csv", np.column_stack((-x, -y+Uq)), delimiter=',', header="delta_omega_q, V_q")

# %%



# %%

# 创建一个图形和轴
fig, ax = plt.subplots()
plt.axis("off")
# 设置 x 轴的范围
x = np.linspace(-4, 4, 1000)

# 定义光脉冲的振幅和频率
amplitude = 1
frequency = 1
pulse_width = 2.5

# 计算光脉冲的 y 值
y = amplitude * np.exp(-(x**2) / (2 * pulse_width**2)) * np.sin(2 * np.pi * frequency * x)

# 绘制光脉冲
ax.plot(x, y, color=Red,lw=5)

# 添加光传播方向箭头
arrow_x = 4  # 箭头的位置
arrow_y = 0  # 箭头的高度
arrow_size = 1  # 箭头的大小

ax.arrow(arrow_x, arrow_y, arrow_size, 0,
         width=0.08,head_width=0.4, head_length=1, fc=Red, ec=Red)

# 添加标题和标签
# ax.set_title('Light Pulse Demonstration with Oblique Incidence')
# ax.set_xlabel('Position (m)')
# ax.set_ylabel('Amplitude')

# # 显示图例
# ax.legend()

plt.tight_layout()
# 显示图形
plt.savefig("../figures/Fig2_light_pulse.png", dpi=300)
np.savetxt("../data/Fig2_light_pulse.csv", np.column_stack((x, y)), delimiter=',', header="Position, Amplitude")

# %%

# 创建一个图形和轴
fig, ax = plt.subplots()
plt.axis("off")
# 设置 x 轴的范围
x = np.linspace(-2, 2, 1000)

# 定义光波的振幅和频率
amplitude = 1
frequency = 1

# 计算光波的 y 值
y = amplitude * np.sin(2 * np.pi * frequency * x)

# 绘制光波
ax.plot(x, y, color=Red,lw=5, label='Plane Light Wave')

# 添加光传播方向箭头
arrow_x = 2  # 箭头的位置（光波尾部）
arrow_y = 0   # 箭头的高度
arrow_size = 1  # 箭头的大小，负值表示箭头向左

ax.arrow(arrow_x, arrow_y, arrow_size, 0,
         width=0.08,head_width=2, head_length=1, fc=Red, ec=Red)

# # 添加标题和标签
# ax.set_title('Plane Light Wave Demonstration with Propagation Arrow at Tail')
# ax.set_xlabel('Position (m)')
# ax.set_ylabel('Amplitude')

# # 显示图例
# ax.legend()

plt.tight_layout()
# 显示图形
plt.savefig("../figures/Fig2_plane_wave.png", dpi=300)
np.savetxt("../data/Fig2_plane_wave.csv", np.column_stack((x, y)), delimiter=',', header="Position, Amplitude")


