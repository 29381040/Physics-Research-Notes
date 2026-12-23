

#%% 导入与全局设置
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}",
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
})
custom_colors = [
    '#66b2c8',
    '#0095b7',
    '#ff7f7f',
    '#e63946',
]
from matplotlib.colors import LinearSegmentedColormap
custom_cmap = LinearSegmentedColormap.from_list('custom_cmap', custom_colors, N=256)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

script_dir = "/Users/huangyiding/Desktop/Python Figure"
print(f"图片将保存到: {script_dir}")

from matplotlib.colors import to_rgb
from matplotlib.patches import Arc, Patch, Polygon, Rectangle, Wedge
from matplotlib.ticker import FuncFormatter, MaxNLocator

#%% 模型与绘图参数
H_BAR = 0.20  # h/(JS)，同时平移两支能带的能量，不改变曲线中的能隙和陈数。
R_LIMIT = 0.20  # 图 (a) 的纵轴为 [-R_LIMIT, R_LIMIT]。
SLICE_R = 0.10  # 图 (a) 的水平截线及图 (b)、(c) 使用的非零 D/J。
FHS_GRID_SIZES = (60, 120)  # 核对陈数的倒格网格边长，增大后面元变小。
GAP_STEPS_PER_SIDE = 180  # 图 (c) 在闭隙点每侧的采样间隔数。
FIG_SIZE = (12.8, 6.4)  # 三联图画布的宽、高（英寸）。
FILL_ALPHA = 0.33  # 图 (a) 相区填色的不透明度。
PHASE_COLORS = {-1: custom_colors[0], +1: custom_colors[2]}  # 按下带陈数选择相区底色。
CLOSING_COLOR = "#646b74"  # 闭隙虚线和空心端点的颜色。
CLOSING_STYLE = (0, (4, 3))  # 闭隙线的虚线节奏。
SLICE_COLOR = "#33455b"  # 图 (a) 点划截线和图 (c) 能隙曲线的颜色。
SLICE_STYLE = (0, (6, 2, 1, 2))  # 图 (a) 截线的点划节奏。
OUTPUT_STEM = "chern_phase_diagram"  # 陈数相图的 PDF 文件名，不含扩展名。
script_dir = SCRIPT_DIR  # 图像写到 basic.py 所在的 Magnon 目录。

# 能谱和 Berry 曲率图参数
BAND_THETA = 0.0  # 三张补充图共用的磁矩倾角（度），Berry 曲率图选取开隙角。
BAND_R = 0.10  # 补充图的有隙 D/J，能谱图另外与 D/J=0 比较。
PATH_STEPS = 160  # Γ→K、K→M、M→Γ 各段的采样间隔数，增大后曲线更平滑。
BERRY_N = 120  # FHS 面元沿倒格基矢的分割数，增大后每个面元更小。
BERRY_STEPS = 480  # 每条 Berry 截线沿 k_x 的采样间隔数。
SURFACE_POINTS = 201  # 三维曲面在每个动量方向的网格点数。
VIEW_ELEV = 12.0  # 三维能带图的仰角（度）。
VIEW_AZIM = -54.0  # 三维能带图的方位角（度）。
SPECTRUM_SIZE = (13.7, 4.65)  # 两幅路径能谱和右侧路径示意图的总宽、高（英寸）。
BERRY_SIZE = (10.7, 4.65)  # 两幅 Berry 曲率截线图的总宽、高（英寸）。
SURFACE_SIZE = (8.6, 7.6)  # 三维能带图的宽、高（英寸）。
BAND_COLORS = (custom_colors[1], custom_colors[3])  # 下带为青色，上带为红色。
PATH_COLOR = "#007f99"  # 六角形区内的高对称路径及箭头颜色。

# 规范取用范围示意图
GAUGE_FIG_SIZE = (8.3, 6.8)  # 示意图的宽、高（英寸）。
GAUGE_RADIUS = 0.50  # W2 扇区的动量半径。增大时，K_- 等价点附近的青蓝区域扩大。
GAUGE_W1_TINT = 0.27  # W1 底色中珊瑚色所占比例，其余为白色。
GAUGE_W2_TINT = 0.61  # W2 扇区中浅青蓝色所占比例，其余为白色。

# 晶格常数取 a = 1，所有动量空间计算均以 k = (k_x, k_y) 表示动量。
SQRT3 = np.sqrt(3.0)
B1 = (2.0 * np.pi / 3.0) * np.array([1.0, SQRT3])
B2 = (2.0 * np.pi / 3.0) * np.array([-1.0, SQRT3])
GAMMA = np.zeros(2)
K = (B1 + B2) / 3.0
M = B1 / 2.0
THETA_CLOSE = 90.0
PATH_NODES = (GAMMA, K, M, GAMMA)
PATH_SYMBOLS = (r"\Gamma", "K", "M", r"\Gamma")

# 每项给出 Berry 曲率截线的固定 k_y 和面板标题。第二条经过 K' 的等价点。
BERRY_CUTS = (
    (0.0, r"k_y=0"),
    (K[1] / 2.0, r"k_y=2\pi/(3\sqrt{3})"),
)

# Wigner–Seitz 六角形从上方的 K 开始，顺时针交替经过 K 和 K' 的等价点。
BZ_CORNERS = np.array([K, B1 - K, K - B2, -K, K - B1, B2 - K])
BAND_SYMBOLS = (r"\varepsilon_-", r"\varepsilon_+")
CHERN_SYMBOLS = ("C_-", "C_+")


#%% 哈密顿量、解析结果和 FHS 陈数
def effective_dmi(r, theta_deg):
    """计算 lambda = (D/J) cos(theta)，角度输入为度。"""
    cosine = np.cos(np.deg2rad(theta_deg))
    # 在物理闭隙角精确取零，消去 cos(90°) 的浮点残差。
    return r * np.where(np.asarray(theta_deg) == THETA_CLOSE, 0.0, cosine)


def h2(k, lam):
    """返回原胞周期 Bloch 基底下的 H_2/(JS)，k 的最后一轴为 (k_x, k_y)。"""
    k_x, k_y = k[..., 0], k[..., 1]
    f_per = 1.0 + 2.0 * np.exp(-1.5j * k_x) * np.cos(SQRT3 * k_y / 2.0)
    g = 2.0 * np.cos(1.5 * k_x) * np.sin(SQRT3 * k_y / 2.0) - np.sin(SQRT3 * k_y)
    mass = 2.0 * lam * g

    matrix = np.empty(k.shape[:-1] + (2, 2), dtype=complex)
    matrix[..., 0, 0] = 3.0 + H_BAR + mass
    matrix[..., 1, 1] = 3.0 + H_BAR - mass
    matrix[..., 0, 1] = -f_per
    matrix[..., 1, 0] = -f_per.conj()
    return matrix


def analytic_chern(lam):
    """按谷质量符号返回 (C_-, C_+)，两带接触时陈数未定义。"""
    if lam == 0.0:
        return np.full(2, np.nan)
    sign = np.sign(lam)
    return np.array([-sign, sign])


def valley_gap(lam):
    """返回 K 和 K' 处相同的直接能隙，单位为 JS。"""
    return 6.0 * SQRT3 * np.abs(lam)


def reciprocal_mesh(fraction):
    """将倒格分数坐标转换为 k = u b1 + v b2，数组前两轴依次为 u、v。"""
    return fraction[:, None, None] * B1 + fraction[None, :, None] * B2


def fhs_link(start, end):
    """后一点与前一点的归一化重叠，对应 A = i w†∇w。"""
    overlap = np.sum(end.conj() * start, axis=-2)
    return overlap / np.abs(overlap)


def fhs_plaquette_phase(link1, link2_after_1, link1_after_2, link2):
    """沿正定向面元四边求环绕相位，保留两条能带。"""
    return np.angle(link1 * link2_after_1 * link1_after_2.conj() * link2.conj())


def fhs_mesh(lam, n):
    """独立对角化粒子块，返回两带的 FHS 陈数、面元通量和网格能量。"""
    if lam == 0.0:
        return np.full(2, np.nan), None, None

    # (b1, b2) 正定向，两个网格方向通过 np.roll 周期连接。
    fraction = np.arange(n, dtype=float) / n
    energies, w = np.linalg.eigh(h2(reciprocal_mesh(fraction), lam))

    link1 = fhs_link(w, np.roll(w, -1, axis=0))
    link2 = fhs_link(w, np.roll(w, -1, axis=1))
    flux = fhs_plaquette_phase(
        link1, np.roll(link2, -1, axis=0), np.roll(link1, -1, axis=1), link2,
    )
    chern = np.sum(flux, axis=(0, 1)) / (2.0 * np.pi)
    return chern, flux, energies


def fhs_two_bands(lam, n):
    """返回两带的 FHS 陈数和网格能量。"""
    chern, _, energies = fhs_mesh(lam, n)
    return chern, energies


def report_numerical_results():
    """输出方案指定代表点的陈数、与解析结果的绝对误差和能量。"""
    samples = (
        (+0.10, 30.0),
        (+0.10, 150.0),
        (-0.10, 30.0),
        (-0.10, 150.0),
        (+0.10, 90.0),
        (0.0, 30.0),
    )
    for r, theta_deg in samples:
        lam = effective_dmi(r, theta_deg)
        expected = analytic_chern(lam)
        valley_energies = np.linalg.eigvalsh(h2(K, lam))
        numerical_gap = valley_energies[1] - valley_energies[0]
        print(f"\nD/J={r:+.2f}, θ={theta_deg:.0f}°，Δ_K/(JS)={numerical_gap:.6f}")
        for n in FHS_GRID_SIZES:
            chern, energies = fhs_two_bands(lam, n)
            if energies is None:
                print(f"  N={n:3d}  (C_-, C_+) = (NaN, NaN)，两带接触")
                continue

            max_error = np.max(np.abs(chern - expected))
            min_lower, min_upper = np.min(energies, axis=(0, 1))
            print(
                f"  N={n:3d}  (C_-, C_+) = ({chern[0]:+.9f}, {chern[1]:+.9f})"
                f"，最大绝对误差={max_error:.2e}，两带陈数和={chern.sum():+.2e}"
                f"，两带能量最小值/(JS)=({min_lower:.6f}, {min_upper:.6f})"
            )

    for r in (0.10, 0.0):
        lower, upper = np.linalg.eigvalsh(h2(K, effective_dmi(r, 0.0)))
        print(f"D/J={r:.2f}, θ=0°，K 点能量/(JS)=({lower:.6f}, {upper:.6f})")


#%% 三联图
def math_label(expression):
    # 用 Symbol 的 Γ 和负号，避免 PDF 数学字体子集遗漏这两个字形。
    expression = expression.replace(r"\Gamma", r"{\text{\usefont{U}{psy}{m}{n}G}}")
    expression = expression.replace("-", r"{\text{\usefont{U}{psy}{m}{n}\char45}}")
    return "$" + expression + "$"


def save_figure(fig, stem):
    # 以项目指定的 600 dpi 参数保存 PDF，并裁去画布周围的空白。
    pdf_path = os.path.join(script_dir, f"{stem}.pdf")
    fig.savefig(pdf_path, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f"图像已保存到 {pdf_path}")


def plot_phase_diagram():
    fig = plt.figure(figsize=FIG_SIZE)
    # 左栏略宽，右列两图共用角度轴，底部留出坐标轴标签的空间。
    grid = fig.add_gridspec(
        2, 2,
        width_ratios=(1.10, 1.0),
        left=0.09, right=0.975, bottom=0.145, top=0.925,
        wspace=0.32, hspace=0.33,
    )
    ax_phase = fig.add_subplot(grid[:, 0])
    ax_chern = fig.add_subplot(grid[0, 1])
    ax_gap = fig.add_subplot(grid[1, 1], sharex=ax_chern)

    theta_edges = (0.0, THETA_CLOSE, 180.0)
    theta_ticks = np.arange(0.0, 181.0, 30.0)
    theta_label = r"$\theta\ ({}^\circ)$"
    closing_line = dict(color=CLOSING_COLOR, linestyle=CLOSING_STYLE, linewidth=1.1)

    # (a) 用相区中点的 lambda 符号给整块矩形着色。
    for theta_low, theta_high in zip(theta_edges[:-1], theta_edges[1:]):
        theta_mid = (theta_low + theta_high) / 2.0
        # 上相区的数字稍高于中点，为横向截线留白。
        for r_low, r_high, label_fraction in ((-R_LIMIT, 0.0, 0.43), (0.0, R_LIMIT, 0.73)):
            r_mid = (r_low + r_high) / 2.0
            lower, upper = analytic_chern(effective_dmi(r_mid, theta_mid)).astype(int)
            ax_phase.add_patch(Rectangle(
                (theta_low, r_low), theta_high - theta_low, r_high - r_low,
                facecolor=PHASE_COLORS[lower], edgecolor="none", alpha=FILL_ALPHA,
            ))
            ax_phase.text(
                theta_mid, r_low + label_fraction * (r_high - r_low),
                math_label(rf"({lower:+d},\,{upper:+d})"), ha="center", va="center", fontsize=26,
            )

    ax_phase.axhline(0.0, **closing_line)
    ax_phase.axvline(THETA_CLOSE, **closing_line)
    ax_phase.axhline(SLICE_R, color=SLICE_COLOR, linestyle=SLICE_STYLE, linewidth=1.25)
    ax_phase.text(
        174.0, SLICE_R + 0.007, math_label(f"D/J={SLICE_R:.2f}"),
        ha="right", va="bottom", fontsize=16, color=SLICE_COLOR,
    )
    ax_phase.annotate(
        "Band touching", xy=(THETA_CLOSE, 0.0), xytext=(103.0, -0.035),
        ha="left", va="center", fontsize=15, color=CLOSING_COLOR,
        arrowprops=dict(arrowstyle="-", color=CLOSING_COLOR, linewidth=0.8),
    )
    ax_phase.set_title(r"\textbf{(a)}\enspace Chern phase diagram", loc="left", fontsize=22, pad=11)
    ax_phase.set(xlim=(theta_edges[0], theta_edges[-1]), ylim=(-R_LIMIT, R_LIMIT))
    ax_phase.set_xticks(theta_ticks)
    r_ticks = np.linspace(-R_LIMIT, R_LIMIT, 5)
    ax_phase.set_yticks(r_ticks, [math_label(f"{value:.2f}") for value in r_ticks])
    ax_phase.set_xlabel(theta_label, fontsize=22, labelpad=6)
    ax_phase.set_ylabel(r"$D/J$", fontsize=22, labelpad=6)

    # (b) 分段画两条陈数曲线，使用空心端点指示 90° 处未定义。
    left_chern = analytic_chern(effective_dmi(SLICE_R, 45.0))
    right_chern = analytic_chern(effective_dmi(SLICE_R, 135.0))
    band_styles = (
        (math_label("C_-"), custom_colors[1], "-"),
        (r"$C_+$", custom_colors[3], (0, (6, 3))),
    )
    ax_chern.axvline(THETA_CLOSE, **closing_line)
    for band, (label, color, linestyle) in enumerate(band_styles):
        style = dict(color=color, linestyle=linestyle, linewidth=2.25, zorder=3)
        ax_chern.plot(theta_edges[:2], [left_chern[band]] * 2, label=label, **style)
        ax_chern.plot(theta_edges[1:], [right_chern[band]] * 2, **style)

    ax_chern.plot(
        [THETA_CLOSE, THETA_CLOSE], left_chern, linestyle="none",
        marker="o", markersize=8, markerfacecolor="white",
        markeredgecolor=CLOSING_COLOR, markeredgewidth=1.35, zorder=4,
    )
    ax_chern.set_title(r"\textbf{(b)}\enspace Band Chern numbers", loc="left", fontsize=22, pad=11)
    ax_chern.set_ylim(-1.45, 1.45)
    ax_chern.set_yticks([-1, 0, 1], [math_label("-1"), r"$0$", r"$+1$"])
    ax_chern.set_ylabel(r"$C_\pm$", fontsize=22, labelpad=6)
    ax_chern.tick_params(axis="x", labelbottom=False)
    ax_chern.legend(
        loc="center right", bbox_to_anchor=(0.98, 0.5), ncol=2, frameon=False,
        fontsize=16, handlelength=1.9, handletextpad=0.7, columnspacing=0.95,
    )

    # (c) 拼接闭隙点两侧的采样，使能隙曲线精确经过 (90°, 0)。
    theta_deg = np.concatenate((
        np.linspace(0.0, THETA_CLOSE, GAP_STEPS_PER_SIDE, endpoint=False),
        np.linspace(THETA_CLOSE, 180.0, GAP_STEPS_PER_SIDE + 1),
    ))
    gap = valley_gap(effective_dmi(SLICE_R, theta_deg))
    gap_max = gap.max()
    ax_gap.axvline(THETA_CLOSE, **closing_line)
    ax_gap.plot(theta_deg, gap, color=SLICE_COLOR, linewidth=2.35, zorder=3)
    ax_gap.plot(
        THETA_CLOSE, 0.0, marker="o", markersize=7,
        markerfacecolor=SLICE_COLOR, markeredgecolor="white", zorder=4,
    )
    ax_gap.set_title(r"\textbf{(c)}\enspace Valley gap", loc="left", fontsize=22, pad=11)
    ax_gap.set(xlim=(theta_edges[0], theta_edges[-1]), ylim=(-0.09 * gap_max, 1.16 * gap_max))
    ax_gap.set_xticks(theta_ticks)
    ax_gap.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
    ax_gap.set_xlabel(theta_label, fontsize=22, labelpad=6)
    ax_gap.set_ylabel(r"$\Delta_K/(JS)$", fontsize=22, labelpad=6)
    fig.align_ylabels((ax_chern, ax_gap))

    for ax in (ax_phase, ax_chern, ax_gap):
        ax.tick_params(direction="out", length=4.5, width=0.85, pad=5)

    save_figure(fig, OUTPUT_STEM)


#%% Γ→K→M→Γ 双带能谱与路径示意
def symmetry_path(steps):
    """返回高对称路径上的 k 点、累计距离及高对称点位置。"""
    segments = [
        np.linspace(start, end, steps, endpoint=False)
        for start, end in zip(PATH_NODES[:-1], PATH_NODES[1:])
    ]
    k = np.vstack((*segments, PATH_NODES[-1]))
    ds = np.linalg.norm(np.diff(k, axis=0), axis=1)
    distance = np.r_[0.0, np.cumsum(ds)]
    return k, distance, distance[::steps]


def chern_label(symbol, chern):
    """把已量子化的陈数写成带正负号的 LaTeX 标签。"""
    return math_label(f"{symbol}={int(np.rint(chern)):+d}")


def plot_path_schematic(ax):
    """画出六角形第一布里渊区及能谱采用的有向路径。"""
    ax.fill(*BZ_CORNERS.T, facecolor="#f3f7fa", edgecolor="#526172", linewidth=1.3)
    ax.plot(*np.asarray(PATH_NODES).T, color=PATH_COLOR, linewidth=2.3)
    for start, end in zip(PATH_NODES[:-1], PATH_NODES[1:]):
        step = end - start
        ax.annotate(
            "", xy=start + 0.65 * step, xytext=start + 0.44 * step,
            arrowprops=dict(arrowstyle="-|>", color=PATH_COLOR, lw=2.3, mutation_scale=15),
        )
    ax.plot(
        *np.asarray(PATH_NODES[:-1]).T, linestyle="none", marker="o", markersize=5.5,
        markerfacecolor="white", markeredgecolor=PATH_COLOR, markeredgewidth=1.4,
    )

    # 以点为单位偏移标注，避开路径线和六角形边界。
    label_offsets = ((-9, -9), (0, 6), (9, 2))
    label_alignments = (("right", "top"), ("center", "bottom"), ("left", "center"))
    for node, symbol, offset, (ha, va) in zip(
        PATH_NODES[:-1], PATH_SYMBOLS[:-1], label_offsets, label_alignments,
    ):
        ax.annotate(
            math_label(symbol), node, xytext=offset, textcoords="offset points",
            ha=ha, va=va, fontsize=18,
        )

    ax.set(
        xlim=(-1.20 * B1[0], 1.20 * B1[0]),
        ylim=(-1.10 * K[1], 1.28 * K[1]),
        aspect="equal",
    )
    ticks = [-2, 0, 2]
    labels = [math_label(str(tick)) for tick in ticks]
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    ax.tick_params(direction="out", length=4.5, width=0.85, pad=5)
    ax.set_xlabel(r"$k_x$", fontsize=20)
    ax.set_ylabel(r"$k_y$", fontsize=20)
    ax.set_title(r"\textbf{(c)}\enspace Brillouin-zone path", loc="left", fontsize=20, pad=8)


def plot_band_spectrum():
    k, distance, node_distance = symmetry_path(PATH_STEPS)
    fig = plt.figure(figsize=SPECTRUM_SIZE, layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=(1.0, 1.0, 0.90), wspace=0.07)
    ax_left = fig.add_subplot(grid[0, 0])
    ax_right = fig.add_subplot(grid[0, 1], sharex=ax_left, sharey=ax_left)
    ax_path = fig.add_subplot(grid[0, 2])

    for ax, panel, r in zip((ax_left, ax_right), ("a", "b"), (0.0, BAND_R)):
        lam = effective_dmi(r, BAND_THETA)
        energies = np.linalg.eigvalsh(h2(k, lam))
        for node in node_distance[1:-1]:
            ax.axvline(node, color="#aeb8c3", linestyle=(0, (3, 4)), linewidth=0.95)
        for band, (symbol, color) in enumerate(zip(BAND_SYMBOLS, BAND_COLORS)):
            ax.plot(
                distance, energies[:, band], color=color, linewidth=2.3,
                label=math_label(symbol),
            )

        ax.set_title(
            rf"\textbf{{({panel})}}\enspace " + math_label(f"D/J={r:.2f}"),
            loc="left", fontsize=21, pad=8,
        )
        ax.set_xticks(node_distance, [math_label(symbol) for symbol in PATH_SYMBOLS])
        ax.set_xlabel("Cumulative path length", fontsize=18)
        ax.tick_params(direction="out", length=4.5, width=0.85, pad=5)

    for symbol, chern, color, height in zip(
        CHERN_SYMBOLS, analytic_chern(effective_dmi(BAND_R, BAND_THETA)),
        BAND_COLORS, (0.22, 0.78),
    ):
        ax_right.text(
            0.52, height, chern_label(symbol, chern),
            transform=ax_right.transAxes, color=color, fontsize=17, ha="center",
        )

    ax_left.set_xlim(node_distance[0], node_distance[-1])
    ax_left.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax_left.set_ylabel(r"$\varepsilon/(JS)$", fontsize=22)
    ax_left.legend(
        loc="upper center", ncol=2, fontsize=16,
        framealpha=1.0, facecolor="white", edgecolor="none",
    )
    ax_right.tick_params(axis="y", labelleft=False)
    plot_path_schematic(ax_path)
    save_figure(fig, "magnon_band_spectrum")


#%% 固定 k_y 的双带 Berry 曲率截线
def fhs_curvature(k, lam, n):
    """取以 k 为中心的 FHS 面元，将其通量除以面元面积。"""
    step1, step2 = B1 / n, B2 / n
    offsets = 0.5 * np.array([
        -step1 - step2, step1 - step2, step1 + step2, -step1 + step2,
    ])
    _, states = np.linalg.eigh(h2(k[..., None, :] + offsets, lam))
    w00, w10, w11, w01 = np.moveaxis(states, -3, 0)
    flux = fhs_plaquette_phase(
        fhs_link(w00, w10), fhs_link(w10, w11), fhs_link(w01, w11), fhs_link(w00, w01),
    )
    area = abs(np.linalg.det(np.array([step1, step2])))
    return flux / area


def plot_berry_curvature():
    lam = effective_dmi(BAND_R, BAND_THETA)
    chern, _, _ = fhs_mesh(lam, BERRY_N)
    k_x = np.linspace(0.0, np.pi, BERRY_STEPS + 1)
    cuts = [
        fhs_curvature(np.column_stack((k_x, np.full_like(k_x, k_y))), lam, BERRY_N)
        for k_y, _ in BERRY_CUTS
    ]
    limit = 1.16 * np.max(np.abs(cuts))

    fig, axes = plt.subplots(
        1, 2, figsize=BERRY_SIZE, sharex=True, sharey=True, layout="constrained",
    )
    styles = ("-", (0, (5, 3)))
    for ax, panel, (_, title), curves in zip(axes, ("a", "b"), BERRY_CUTS, cuts):
        ax.axhline(0.0, color="#abb3bc", linewidth=0.75, zorder=1)
        for band, (symbol, color, linestyle) in enumerate(zip(("-", "+"), BAND_COLORS, styles)):
            label = math_label(rf"\Omega_{symbol}(\mathbf{{k}})")
            label += ", " + chern_label(CHERN_SYMBOLS[band], chern[band])
            ax.plot(
                k_x, curves[:, band], color=color, linestyle=linestyle,
                linewidth=2.15, label=label,
            )

        ax.set_title(
            rf"\textbf{{({panel})}}\enspace " + math_label(title),
            loc="left", fontsize=21, pad=8,
        )
        ax.set_xlabel(r"$k_x$", fontsize=22)
        ax.tick_params(
            direction="in", top=True, right=True, labelleft=True,
            length=4.5, width=1.15, pad=6,
        )
        for spine in ax.spines.values():
            spine.set_linewidth(1.25)
        ax.legend(
            loc="upper left", fancybox=False, framealpha=1.0,
            facecolor="white", edgecolor="#282b30", fontsize=15,
        )

    axes[0].set(xlim=(0.0, np.pi), ylim=(-limit, limit))
    axes[0].set_xticks([0.0, np.pi / 2.0, np.pi], [r"$0$", r"$\pi/2$", r"$\pi$"])
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True, integer=True))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: math_label(f"{value:g}")))
    axes[0].set_ylabel(r"$\Omega_n(\mathbf{k})$", fontsize=22)
    save_figure(fig, "magnon_berry_curvature")


#%% k_x、k_y ∈ [-π, π] 内的三维能带
def square_band_spectrum():
    """在正方形动量网格上求两支能带，包含 ±π 两端。"""
    axis = np.linspace(-np.pi, np.pi, SURFACE_POINTS)
    k_x, k_y = np.meshgrid(axis, axis)
    k = np.stack((k_x, k_y), axis=-1)
    return k_x, k_y, np.linalg.eigvalsh(h2(k, effective_dmi(BAND_R, BAND_THETA)))


def plot_band_surfaces():
    k_x, k_y, energies = square_band_spectrum()
    fig = plt.figure(figsize=SURFACE_SIZE)
    # 浅色坐标网格提供深度参考。
    with plt.rc_context({"grid.color": "#c0cbd4", "grid.linewidth": 0.7}):
        ax = fig.add_axes([0.07, 0.03, 0.86, 0.88], projection="3d", proj_type="ortho")
    fig.text(
        0.11, 0.925, math_label(rf"D/J={BAND_R:.2f},\quad \theta={BAND_THETA:g}^\circ"),
        fontsize=17,
    )

    surfaces = []
    for band, (symbol, color) in enumerate(zip(BAND_SYMBOLS, BAND_COLORS)):
        ax.plot_surface(
            k_x, k_y, energies[..., band], color=color, alpha=0.90,
            rstride=2, cstride=2, linewidth=0, rasterized=True,
        )
        surfaces.append(Patch(facecolor=color, edgecolor="none", label=math_label(symbol)))

    # 底面轮廓对应正方形采样窗口。
    square_outline = np.pi * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])
    z_floor = min(0.0, energies.min())
    ax.plot(*square_outline.T, zs=z_floor, color="#506172", linewidth=1.45)
    ax.set(
        xlim=(-np.pi, np.pi), ylim=(-np.pi, np.pi),
        zlim=(z_floor, energies.max() + 0.35),
    )
    ticks = [-np.pi, 0.0, np.pi]
    labels = [math_label(symbol) for symbol in (r"-\pi", "0", r"\pi")]
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    ax.zaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_xlabel(r"$k_x$", fontsize=20, labelpad=10)
    ax.set_ylabel(r"$k_y$", fontsize=20, labelpad=16)
    ax.set_zlabel(r"$\varepsilon/(JS)$", fontsize=20, labelpad=10)
    ax.tick_params(labelsize=16, pad=3)
    # 两个动量轴在前角相交，用不同的刻度偏移避免 ±π 重叠。
    ax.tick_params(axis="y", pad=12)
    ax.set_box_aspect((5.4, 5.4, 5.5), zoom=0.93)
    ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("#f3f6f8")
        axis.pane.set_edgecolor("#dce2e7")
    fig.legend(
        handles=surfaces, loc="upper right", bbox_to_anchor=(0.94, 0.966),
        ncol=2, frameon=False, fontsize=18, handlelength=1.25,
    )
    save_figure(fig, "magnon_bands_3d_square")


#%% 第一布里渊区内 W1、W2 规范的取用范围
def plot_gauge_regions():
    fig, ax = plt.subplots(figsize=GAUGE_FIG_SIZE)
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.025, top=0.975)
    outline_color = "#283d51"
    axis_color = "#000000"
    w1_color, w2_color = custom_colors[3], custom_colors[1]
    w1_fill, w2_fill = (
        1.0 - tint * (1.0 - np.array(to_rgb(color)))
        for color, tint in ((custom_colors[2], GAUGE_W1_TINT), (custom_colors[0], GAUGE_W2_TINT))
    )

    zone = Polygon(BZ_CORNERS, facecolor=w1_fill, edgecolor="none", zorder=1)
    ax.add_patch(zone)
    # 从上方 K_+ 顺时针编号，奇数顶点为 K_- 的三个等价点。
    for index in (1, 3, 5):
        center = BZ_CORNERS[index]
        previous_edge = BZ_CORNERS[index - 1] - center
        next_edge = BZ_CORNERS[(index + 1) % len(BZ_CORNERS)] - center
        start = np.degrees(np.arctan2(previous_edge[1], previous_edge[0]))
        end = np.degrees(np.arctan2(next_edge[1], next_edge[0]))
        end = start + (end - start) % 360.0
        ax.add_patch(Wedge(
            center, GAUGE_RADIUS, start, end, facecolor=w2_fill,
            edgecolor="none", clip_path=zone, zorder=2,
        ))
        ax.add_patch(Arc(
            center, 2.0 * GAUGE_RADIUS, 2.0 * GAUGE_RADIUS, theta1=start, theta2=end,
            color=w2_color, linestyle=(0, (4, 2.5)), linewidth=2.05, clip_path=zone, zorder=4,
        ))

    # 用带箭头的坐标轴表示取 a=1 后的 k_x、k_y。
    for start, end in (((-2.70, 0), (2.81, 0)), ((0, -2.92), (0, 2.96))):
        ax.annotate(
            "", xy=end, xytext=start, zorder=3,
            arrowprops=dict(
                arrowstyle="->", color=axis_color, lw=1.45, shrinkA=0, shrinkB=0,
                mutation_scale=15,
            ),
        )
    ax.text(2.94, 0, r"$k_x$", color=axis_color, fontsize=22, va="center", zorder=5)
    ax.text(0, 3.07, r"$k_y$", color=axis_color, fontsize=22, ha="center", va="bottom", zorder=5)

    # 从 K_- 平移一个倒格矢，箭头末端对准对应的等价谷点。
    minus_valley = -K
    vector_color = "#425b70"  # 倒格矢箭头及 G_1、G_2 标注的颜色。
    for label, vector, offset, ha in (
        (r"$G_1$", B1, (9, -1), "left"),
        (r"$G_2$", B2, (-9, -1), "right"),
    ):
        ax.annotate(
            "", xy=minus_valley + vector, xytext=minus_valley, zorder=4,
            arrowprops=dict(
                arrowstyle="-|>", color=vector_color, lw=1.55, mutation_scale=14,
                shrinkA=6.5, shrinkB=7.5,
            ),
        )
        # 0.47 控制标签沿箭头的位置，offset 控制其与箭头的排版距离。
        ax.annotate(
            label, xy=minus_valley + 0.47 * vector, xytext=offset,
            textcoords="offset points", ha=ha, va="center",
            fontsize=22, color=vector_color, zorder=7,
        )

    outline = np.vstack((BZ_CORNERS, BZ_CORNERS[0]))
    ax.plot(*outline.T, color=outline_color, linewidth=2.1, zorder=5)
    ax.scatter(
        *BZ_CORNERS[::2].T, s=112, facecolors="white",
        edgecolors=w1_color, linewidths=1.85, zorder=6,
    )
    ax.scatter(
        *BZ_CORNERS[1::2].T, s=116, facecolors=w2_color,
        edgecolors="white", linewidths=1.20, zorder=6,
    )

    # 图中的 G_1、G_2 分别是 B1、B2。偏移量以排版点为单位。
    valley_labels = (
        (0, "K_+", (-16, 14), "right", "bottom"),
        (1, "K_-+G_1", (15, 1), "left", "center"),
        (3, "K_-", (15, -13), "left", "top"),
        (5, "K_-+G_2", (-15, 1), "right", "center"),
    )
    for index, symbol, offset, ha, va in valley_labels:
        ax.annotate(
            math_label(symbol), BZ_CORNERS[index], xytext=offset, textcoords="offset points",
            ha=ha, va=va, fontsize=24, color=outline_color, zorder=7,
        )

    ax.text(0.85, 0.60, r"$W_1$", color=w1_color, fontsize=31, ha="center", va="center", zorder=7)
    right_corner = BZ_CORNERS[1]
    ax.annotate(
        r"$W_2$", xy=right_corner + GAUGE_RADIUS * np.array([-0.16, -0.46]),
        xytext=right_corner + np.array([0.42, -0.52]),
        ha="left", va="center", fontsize=24, color=w2_color, zorder=7,
        arrowprops=dict(arrowstyle="->", color=w2_color, linewidth=1.25, shrinkA=5, shrinkB=2),
    )

    # 在六角形外侧预留坐标轴和谷点标注的空间。
    ax.set(xlim=(-3.77, 3.77), ylim=(-3.03, 3.35), aspect="equal")
    ax.set_axis_off()
    save_figure(fig, "magnon_gauge_regions")


def plot_additional_figures():
    plot_band_spectrum()
    plot_berry_curvature()
    plot_band_surfaces()
    plot_gauge_regions()


if __name__ == "__main__":
    report_numerical_results()
    plot_phase_diagram()
    plot_additional_figures()

# %%
