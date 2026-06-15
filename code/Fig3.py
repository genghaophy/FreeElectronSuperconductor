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
import scipy.sparse as sparse
import scipy.sparse.linalg as ssla
import matplotlib.pylab as plt
from math import pi

try:
    from tqdm import tqdm
    has_tqdm = True
except:
    has_tqdm = False

Red = r"#FF6347"
Purple = r"#9A0EEA"


hbar = 0.6582 #eV.fs
epsilon0 = 0.0553 # e^2 eV^{-1} nm^{-1}
me = 5.685 # eV.fs^2.nm^{-2}
vc = 299.8 # nm/fs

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


# %%
  
class CrankNicolsonSimulation:
    def __init__(self, ham, psi0, total_time, Nt, num_slices=0):
        """
        初始化 Crank-Nicolson 时间演化模拟。

        参数：
        - ham: Hamiltonian 对象，作为时间演化的生成元 (scipy.sparse矩阵格式)
        - psi0: 初始波函数 (numpy 数组)
        - total_time: 总演化时间 (浮点数)
        - Nt: 时间步数 (整数)
        - num_slices: 总共存储的波函数数量 (整数, 默认值为 0，不存储)
        """
        self.ham = ham.copy()
        self.psi0 = psi0.copy()
        self.total_time = total_time
        self.Nt = Nt
        self.dt = total_time / Nt
        self.num_slices = num_slices
        self.wavefunctions = []  # 存储波函数切片的列表
        self.times = []          # 存储对应的时间点

        # 计算存储步长
        if self.num_slices > 0:
            if self.num_slices > Nt:
                self.store_steps = 1  # 每步都存储
                self.num_slices = Nt
            else:
                # 计算需要存储的具体步数
                self.store_steps = self.Nt // self.num_slices
                if self.store_steps == 0:
                    self.store_steps = 1
        else:
            self.store_steps = None  # 不存储

    def run(self):
        """
        执行 Crank-Nicolson 方法的时间演化。
        """
        dt = self.dt
        psin = self.psi0.copy()

        # 定义 Crank-Nicolson 矩阵
        I = sparse.identity(self.ham.shape[0], format='csc')  # 单位矩阵
        U1 = I - 0.5j * dt * self.ham / hbar
        U2 = I + 0.5j * dt * self.ham / hbar
        

        # LU 分解，用于高效求解线性方程组
        LU = ssla.splu(U2)

        # 计算存储步数的列表
        if self.num_slices > 0:
            # 使用 linspace 确保存储步数均匀分布
            store_indices = set(np.linspace(1, self.Nt, self.num_slices, dtype=int))
        else:
            store_indices = set()

        # 初始状态存储（t=0）
        if self.num_slices > 0:
            self.wavefunctions.append(psin.copy())
            self.times.append(0.0)

        # 开始时间演化
        for step in tqdm(range(1, self.Nt + 1), desc="Crank-Nicolson Time Evolution"):
            rhs = U1.dot(psin)
            psin = LU.solve(rhs)

            # 判断是否存储当前步的波函数
            if step in store_indices:
                self.wavefunctions.append(psin.copy())
                current_time = step * dt
                self.times.append(current_time)

        self.final_wavefunction = psin.copy()

    def get_wavefunctions(self):
        """
        获取存储的波函数切片。

        返回：
        - wavefunctions: 波函数切片列表 (numpy 数组)
        - times: 对应的时间点列表
        """
        return self.wavefunctions, self.times

    def get_final_wavefunction(self):
        """
        获取最终演化后的波函数。

        返回：
        - final_wavefunction: 最终波函数 (numpy 数组)
        """
        return self.final_wavefunction


def crank_nicolson(psi0, ham, t, Nt):
    """
    Crank-Nicolson 方法
    """
    dt = t / Nt
    psin = psi0.copy()
    I = sparse.identity(ham.shape[0], format='csc')  # 单位矩阵
    U1 = I - 0.5j * dt * ham / hbar
    U2 = I + 0.5j * dt * ham / hbar 
    LU = ssla.splu(U2.tocsc())
    for _ in tqdm(range(Nt)):
        rhs = U1.dot(psin)
        psin = LU.solve(rhs)
    return psin



# %%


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
def V(z, kappa=0.0001, g=0.1, deltaz=10):
    V0 = 2*g**2/(dE)
    Vee0 = 1/(4*pi*epsilon0*gamma**2)
    _Vz = -0.5*V0*np.cos(qL*z)+Vee0*np.exp(-kappa*np.abs(z))/(np.sqrt(z**2+deltaz**2))
    return _Vz


def make_1p_ham_rspace(a,  NL, kappa=0.0001, g=0.1):
    t1 = -hbar**2/(2*gamma**3* me*a**2)
    zs = np.arange(1, NL+1)*a
    ones = np.ones_like(zs, dtype=complex)
    onsite = -2*t1*ones  + V(zs, kappa=kappa, g=g)
    hopping = t1*ones[1:]
    H = sparse.diags([hopping, onsite, hopping], [-1,0,1], shape=(NL, NL), dtype=complex)
    return H
    


# %%
g0 = 0.
g = 0.02
kappa = 0.2
g2 = 0.05
deltaz = 2

zs = np.linspace(1, 20,1000)
Vs0 = V(zs, g=g0, kappa=kappa, deltaz = deltaz)
Vs = V(zs, g=g, kappa=kappa, deltaz = deltaz)
Vs2 = V(zs, g=g2, kappa=kappa, deltaz = deltaz)



plt.figure(figsize=(3.5,2.8))
plt.plot(zs, Vs, color=Purple, label=f"g={g} eV")
plt.plot(zs, Vs2, color=Purple, ls="--", label=f"g={g2} eV")
plt.plot(zs, Vs0, ls ="-.", color=Red, label=r"g=0.0 eV")
plt.xlabel("$|z_1-z_2|$ [nm]")
plt.ylabel("V [eV]")
# plt.ylim((-0.4,1.))
# plt.legend(loc=[0.2,0.6])
plt.tight_layout()
plt.savefig("../figures/VzNetAttraction.png", dpi=600)
np.savetxt("../data/VzNetAttraction_data.csv", np.column_stack((zs, Vs0, Vs, Vs2)), delimiter=',', header=f"z[nm], V(g=0)[eV], V(g={g})[eV], V(g={g2})[eV]")


# %%
g0 = 0.
g = 0.02
kappa = 0.2
g2 = 0.05
deltaz = 2

zs = np.linspace(1, 600,1000)
Vs0 = V(zs, g=g0, kappa=kappa, deltaz = deltaz)
Vs = V(zs, g=g, kappa=kappa, deltaz = deltaz)
Vs2 = V(zs, g=g2, kappa=kappa, deltaz = deltaz)



plt.figure(figsize=(3.5,2.8))
plt.plot(zs, Vs, color=Purple, label=f"g={g} eV")
plt.plot(zs, Vs2, color=Purple, ls="--", label=f"g={g2} eV")
plt.plot(zs, Vs0, ls ="-.", color=Red, label=r"g=0.0 eV")
plt.xlabel("$|z_1-z_2|$ [nm]")
plt.ylabel("V [eV]")
# plt.ylim((-0.4,1.))
# plt.legend(loc=[0.2,0.6])
plt.legend()
plt.tight_layout()
plt.savefig("../figures/VzNetAttraction_large_scale.png", dpi=600)
np.savetxt("../data/VzNetAttraction_large_scale_data.csv", np.column_stack((zs, Vs0, Vs, Vs2)), delimiter=',', header=f"z[nm], V(g=0)[eV], V(g={g})[eV], V(g={g2})[eV]")

# %%
NL = 5000
a = 0.1
dz = 10
Nt = 100000
total_time = 4000
Z1 = 50
kappa = 0.1

g_list = [0.0, 0.05, 0.10, 0.15]

import os
os.makedirs("../data/wavepacket_data", exist_ok=True)

for g in g_list:
    H = make_1p_ham_rspace(a=a, NL=NL, g=g, kappa=kappa)
    zs = np.arange(1, NL+1)*a
    psi0 = np.exp((-(zs-Z1)**2 + 2.0j*qL*zs)/dz**2, dtype=complex)

    rkevol = CrankNicolsonSimulation(ham=H, psi0=psi0, total_time=total_time, Nt=Nt, num_slices=20)
    rkevol.run()
    psit = rkevol.get_final_wavefunction()
    psis, ts = rkevol.get_wavefunctions()

    plt.figure(figsize=(3,2.5))
    for idx, time in enumerate(ts):
        plt.plot(zs, abs(psis[idx])**2+idx*2.0,  ls="-", color=Red, label=f"t={time:.1e}fs")
    plt.xlabel("z [nm]")
    plt.ylabel("Time Step/2")
    plt.title(f"g={g:.2f} eV, total time={total_time} fs")
    plt.tight_layout()
    plt.savefig(f"../figures/Wavepacket_g={g:.2f}.png", dpi=600)
    
    for idx, time in enumerate(ts):
        np.savetxt(f"../data/wavepacket_data/Wavepacket_g={g:.2f}_time={time:.1e}.csv", np.column_stack((zs, abs(psis[idx])**2)), delimiter=',', header="z[nm], density")



#%%
def calculate_wavefunction(Z, t, k=0):
    """
    计算给定时间和位置的波函数
    
    参数:
    Z - 空间坐标数组 (nm)
    t - 时间 (fs)
    delta - 波包宽度 (nm)
    k - 波数 (1/nm)
    gamma - 洛伦兹因子
    m - 粒子质量 (默认为电子质量 me)
    
    返回:
    phi - 波函数值数组
    """
    delta = dz/2
    # 计算时间相关的复数因子
    complex_factor = 1.0 + 1j * hbar * t / (2 * gamma**3 * me * delta**2)
    
    # 计算归一化因子
    # 注意：这里简化处理，实际应用中可能需要更精确的归一化
    norm_factor = 1.0 / np.sqrt(np.pi * delta**2 * np.abs(complex_factor))
    
    # 计算指数项
    exponent = -Z**2 / (delta**2 * complex_factor) + 1j * k * Z
    
    # 计算波函数
    phi = norm_factor * np.exp(exponent)
    
    return phi



def transform_to_z1z2_coordinates(Z, z):
    """
    从质心坐标Z和相对坐标z转换到原始坐标z1, z2
    
    参数:
    Z - 质心坐标 (Z = (z1 + z2)/2)
    z - 相对坐标 (z = z1 - z2)
    
    返回:
    z1, z2 - 原始坐标
    """
    # 根据坐标变换关系:
    # z1 = Z + z/2
    # z2 = Z - z/2
    z1 = Z + z/2
    z2 = Z - z/2
    return z1, z2

Zs = np.linspace(1, NL, 1000)*a
phis = []
for t in ts:
    phi = calculate_wavefunction(Zs, t, k=0)
    phis.append(phi)



