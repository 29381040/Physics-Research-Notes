# macOS 安装 Python 依赖：python3 -m pip install matplotlib numpy pandas scipy
# LaTeX 排版使用 newtxtext、newtxmath 和 psnfss 的 Symbol 字形。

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

from matplotlib.colors import SymLogNorm, to_rgb
from matplotlib.patches import Patch, Polygon
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.patheffects import AbstractPathEffect
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import IdentityTransform
from scipy.optimize import minimize
from scipy.special import j0, jn_zeros


#%% 模型与绘图参数
script_dir = SCRIPT_DIR  # PDF 保存到 kagome.py 所在的 Magnon 目录。
H_BAR = 0.20  # h/(JS)，对三条能带作同量的能量平移，Berry 曲率不变。
DMI_RATIO = 0.15  # 开隙能带、Berry 曲率和规范分区图使用的 D/J。
SURFACE_POINTS = 181  # 正方形网格每轴的采样点数，增大后曲面更细。
SURFACE_STRIDE = 2  # 曲面的绘制步长，减小后显示更多网格点。
SURFACE_SIZE = (8.6, 7.6)  # 每张三维图的宽、高（英寸）。
VIEW_ELEV = 5.0  # 三维能带图的仰角（度）。
VIEW_AZIM = -54.0  # 三维能带图的方位角（度）。
SURFACE_ALPHA = (0.91, 0.84, 0.78)  # 下、中、上三带的曲面不透明度。
BAND_COLORS = (custom_colors[1], custom_colors[0], custom_colors[3])  # 按能量从低到高选色。

BERRY_N = 240  # 倒格原胞每边的 FHS 分割数，增大后曲率计算的面元减小。
BERRY_POINTS = 601  # 0 ≤ k_x ≤ π 上的采样点数，增大后曲线更平滑。
BERRY_SIZE = (10.7, 4.65)  # 两幅 Berry 曲率截线图的总宽、高（英寸）。
# 每项给定固定 k_y 及其 LaTeX 标注。第一条截线穿过 K，第二条略偏离 K。
BERRY_CUTS = (
    (0.0, r"k_y=0"),
    (np.pi / 20.0, r"k_y=\pi/20"),
)
BERRY_STYLES = ("-", (0, (5, 3)), (0, (5, 2, 1.3, 2)))  # 三条曲线依次使用实线、虚线、点划线。

GAUGE_POINTS = 421  # 规范分区每轴的采样点数，增大后颜色分界更细。
GAUGE_SIZE = (10.6, 5.10)  # 规范分区双面板的总宽、高（英寸）。
GAUGE_TINTS = (0.28, 0.62, 0.72)  # W1、W2、W3 的底色浓度，其余颜色为白色。

PATH_STEPS = 180  # Γ→K、K→M、M→Γ 每段的采样间隔数。
STATIC_FIG_SIZE = (13.3, 8.5)  # 静态能带与三带 Berry 热图组图的宽、高（英寸）。
BERRY_MAP_POINTS = 321  # Berry 热图每轴的像素数，增大后空间细节更细。
BERRY_MAP_LINTHRESH = 0.50  # 对称对数色标在 |Ω| 小于此值时线性，减小后弱曲率更醒目。
FLOQUET_FIG_SIZE = (12.5, 8.0)  # 圆偏振准能谱和闭隙组图的宽、高（英寸）。
DRIVE_CASES = (1.7, 2.5)  # 两个准能谱面板的圆偏振振幅。
DRIVE_ALPHA_MAX = 3.2  # 圆偏振振幅的扫描上限。
DRIVE_ALPHA_POINTS = 801  # 两条圆偏振带隙曲线的振幅采样点数。
TZ_BAR = 4.0  # h=0 时的 t_z/(JS)，也是准能谱的减除基准。

PHASE_FIG_SIZE = (13.2, 8.8)  # 两张相图与两条核对截线组图的宽、高（英寸）。
PHASE_AXIS_MAX = 5.0  # 椭圆偏振相图中 α_x、α_y 两轴的上限。
PHASE_LEVEL_ALPHA = 2.0  # 左相图横向截线的 α。
PHASE_LEVEL_X = 1.7  # 右相图竖向截线的 α_x。
PHASE_CUT_POINTS = 221  # 每条最小直接带隙截线的参数采样点数。
PHASE_GAP_GRID = 60  # 最小直接带隙搜索的倒格网格边长，取 6 的倍数以包含 K、M。
PHASE_FILL_TINT = 0.36  # 陈数相底色的浓度，其余为白色。
# 三张组图共用的虚线节距、线宽和端点。
COMPOSITE_DASHED = dict(linestyle=(0, (4, 3)), linewidth=1.35, dash_capstyle="butt")

# 取最近邻距离 a=1。Bravais 原始平移为 2a1、2a2。
SQRT3 = np.sqrt(3.0)
A1 = np.array([1.0, 0.0])
A2 = np.array([0.5, SQRT3 / 2.0])
A3 = A2 - A1
BOND_VECTORS = np.stack((A1, A2, A3))
BRAVAIS = 2.0 * BOND_VECTORS[:2]
RECIPROCAL = 2.0 * np.pi * np.linalg.inv(BRAVAIS).T
G1, G2 = RECIPROCAL
BZ_AREA = abs(np.linalg.det(RECIPROCAL))
GAMMA = np.zeros(2)
K_POINT = (2.0 * G1 + G2) / 3.0
M_POINT = (G1 + G2) / 2.0
BZ_CORNERS = np.stack((
    K_POINT, -K_POINT + G1 + G2, K_POINT - G1,
    -K_POINT, K_POINT - G1 - G2, -K_POINT + G1,
))


#%% Kagomé 单磁振子 Hamiltonian 与 FHS 曲率
def hamiltonian(k, dmi_ratio, *, bond_scales=1.0, h_bar=None):
    """返回 H/(JS)。bond_scales 按 a1、a2、a3 依次缩放跃迁项。"""
    field = H_BAR if h_bar is None else h_bar
    c1, c2, c3 = np.moveaxis(np.cos(k @ BOND_VECTORS.T) * bond_scales, -1, 0)
    hopping = -2.0 * (1.0 - 1j * dmi_ratio)  # 对应 -2 t0 exp(-i phi)/J。
    matrix = np.broadcast_to(
        (TZ_BAR + field) * np.eye(3, dtype=complex), k.shape[:-1] + (3, 3),
    ).copy()
    # 有向键 A→B、B→C、C→A 分别沿 a2、a1、a3，同向系数均为 -2(J-iD)/J。
    matrix[..., 0, 1] = hopping * c2
    matrix[..., 1, 2] = hopping * c1
    matrix[..., 2, 0] = hopping * c3
    matrix[..., 1, 0] = matrix[..., 0, 1].conj()
    matrix[..., 2, 1] = matrix[..., 1, 2].conj()
    matrix[..., 0, 2] = matrix[..., 2, 0].conj()
    return matrix


def fhs_link(start, end):
    """逐带取 <w_end|w_start> 的单位相位，对应 A = i w†∇w。"""
    overlap = np.sum(end.conj() * start, axis=-2)
    return overlap / np.abs(overlap)


def fhs_plaquette_phase(w00, w10, w11, w01):
    """沿正定向面元的四条边计算各带 Berry 通量。"""
    return np.angle(
        fhs_link(w00, w10)
        * fhs_link(w10, w11)
        * fhs_link(w11, w01)
        * fhs_link(w01, w00)
    )


def fhs_chern(dmi_ratio, n, *, bond_scales=1.0):
    """对一个倒格平行四边形积分，按能量升序返回三带陈数。"""
    fractions = np.linspace(0.0, 1.0, n + 1)
    k = fractions[:, None, None] * G1 + fractions[None, :, None] * G2
    # 材料的基底计入胞内相位，倒格边界上的 Hamiltonian 由亚晶格相位联系。
    # 网格保留两端并逐点对角化，以实际的相邻角点组成每个面元。
    _, w = np.linalg.eigh(hamiltonian(k, dmi_ratio, bond_scales=bond_scales))
    flux = fhs_plaquette_phase(w[:-1, :-1], w[1:, :-1], w[1:, 1:], w[:-1, 1:])
    return flux.sum(axis=(0, 1)) / (2.0 * np.pi)


def fhs_curvature(k, dmi_ratio, n):
    """用以每个 k 为中心的 FHS 面元通量除以面元面积。"""
    step1, step2 = G1 / n, G2 / n
    offsets = 0.5 * np.array([
        -step1 - step2, step1 - step2, step1 + step2, -step1 + step2,
    ])
    _, w = np.linalg.eigh(hamiltonian(k[..., None, :] + offsets, dmi_ratio))
    flux = fhs_plaquette_phase(*np.moveaxis(w, -3, 0))
    return flux / (BZ_AREA / n**2)


#%% PDF 输出与三维能带图
def math_label(expression):
    # 使用 Symbol 的 Γ 和负号，避免 PDF 数学字体子集遗漏字形。
    expression = expression.replace(r"\Gamma", r"{\text{\usefont{U}{psy}{m}{n}G}}")
    expression = expression.replace("-", r"{\text{\usefont{U}{psy}{m}{n}\char45}}")
    return "$" + expression + "$"


def save_figure(fig, stem):
    pdf_path = os.path.join(script_dir, f"{stem}.pdf")
    fig.savefig(pdf_path, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f"图像已保存到 {pdf_path}")


def plot_band_surfaces(k_x, k_y, energies, dmi_ratio, energy_limits, stem):
    fig = plt.figure(figsize=SURFACE_SIZE)
    # 浅色坐标网格提供深度参考，沿用此前的正交投影。
    with plt.rc_context({"grid.color": "#c0cbd4", "grid.linewidth": 0.7}):
        ax = fig.add_axes([0.07, 0.03, 0.86, 0.88], projection="3d", proj_type="ortho")
    fig.text(
        0.10, 0.925,
        math_label(rf"D/J={dmi_ratio:g},\quad h/(JS)={H_BAR:.2f}"),
        fontsize=17,
    )

    handles = []
    for band, (color, alpha) in enumerate(zip(BAND_COLORS, SURFACE_ALPHA)):
        ax.plot_surface(
            k_x, k_y, energies[..., band], color=color, alpha=alpha,
            rstride=SURFACE_STRIDE, cstride=SURFACE_STRIDE,
            linewidth=0, rasterized=True,
        )
        handles.append(Patch(
            facecolor=color, edgecolor="none", label=math_label(rf"\varepsilon_{band + 1}"),
        ))

    # 两张图使用相同的正方形边界和能量轴范围，便于比较开隙前后的能谱。
    square_outline = np.pi * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])
    ax.plot(*square_outline.T, zs=energy_limits[0], color="#506172", linewidth=1.45)
    ax.set(xlim=(-np.pi, np.pi), ylim=(-np.pi, np.pi), zlim=energy_limits)
    ticks = [-np.pi, 0.0, np.pi]
    labels = [math_label(symbol) for symbol in (r"-\pi", "0", r"\pi")]
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    ax.zaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_xlabel(r"$k_x$", fontsize=20, labelpad=10)
    ax.set_ylabel(r"$k_y$", fontsize=20, labelpad=16)
    ax.set_zlabel(r"$\varepsilon/(JS)$", fontsize=20, labelpad=10)
    ax.tick_params(labelsize=16, pad=3)
    ax.tick_params(axis="y", pad=12)  # 错开投影前角的两个 ±π 刻度。
    ax.set_box_aspect((5.4, 5.4, 5.5), zoom=0.93)
    ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("#f3f6f8")
        axis.pane.set_edgecolor("#dce2e7")

    fig.legend(
        handles=handles, loc="upper right", bbox_to_anchor=(0.94, 0.966),
        ncol=3, frameon=False, fontsize=17, handlelength=1.20, columnspacing=1.20,
    )
    save_figure(fig, stem)


#%% 扫描 k_x 的三带 Berry 曲率
def plot_berry_curvature():
    chern = np.rint(fhs_chern(DMI_RATIO, BERRY_N)).astype(int)
    k_x = np.linspace(0.0, np.pi, BERRY_POINTS)
    cuts = [
        fhs_curvature(np.column_stack((k_x, np.full_like(k_x, k_y))), DMI_RATIO, BERRY_N)
        for k_y, _ in BERRY_CUTS
    ]
    limit = 1.10 * np.max(np.abs(cuts))  # 所有面板使用对称的共同纵轴。
    fig, axes = plt.subplots(
        1, 2, figsize=BERRY_SIZE, sharex=True, sharey=True, layout="constrained",
    )
    for ax, panel, (_, cut_label), curves in zip(axes, ("a", "b"), BERRY_CUTS, cuts):
        ax.axhline(0.0, color="#abb3bc", linewidth=0.75, zorder=1)
        for band, (color, linestyle, number) in enumerate(zip(BAND_COLORS, BERRY_STYLES, chern)):
            index = band + 1
            chern_text = f"{number:+d}" if number else "0"
            label = math_label(rf"\Omega_{index}(\mathbf{{k}}),\ C_{index}={chern_text}")
            ax.plot(
                k_x, curves[:, band], color=color, linestyle=linestyle,
                linewidth=2.25, label=label,
            )

        ax.set_title(
            rf"\textbf{{({panel})}}\enspace " + math_label(rf"{cut_label},\quad D/J={DMI_RATIO:g}"),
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
            facecolor="none", edgecolor="#282b30", fontsize=15,
        )

    axes[0].set(xlim=(0.0, np.pi), ylim=(-limit, limit))
    axes[0].set_xticks([0.0, np.pi / 2.0, np.pi], [r"$0$", r"$\pi/2$", r"$\pi$"])
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True, integer=True))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: math_label(f"{value:g}")))
    axes[0].set_ylabel(r"$\Omega_n(\mathbf{k})$", fontsize=22)
    save_figure(fig, "kagome_berry_curvature")
    print(f"D/J={DMI_RATIO:g}，能量升序的陈数为 {tuple(chern.tolist())}")


#%% 第一布里渊区内的规范选取范围
def plot_gauge_regions():
    # 这个六角形从 k_x 正半轴上的 K_+ 开始，逆时针列出六个角。
    valley = K_POINT
    corners = BZ_CORNERS
    x_extent, y_extent = np.max(np.abs(corners), axis=0)
    k_x, k_y = np.meshgrid(
        np.linspace(-x_extent, x_extent, GAUGE_POINTS),
        np.linspace(-y_extent, y_extent, GAUGE_POINTS),
    )
    k = np.stack((k_x, k_y), axis=-1)
    _, eigenvectors = np.linalg.eigh(hamiltonian(k, DMI_RATIO))
    weights = np.abs(eigenvectors) ** 2

    # W1、W2、W3 分别通过 A、B、C 分量定相，使所选分量为正实数。
    # 选模最大的分量。选区边界是最大分量权重相等的位置。
    palette = (custom_colors[2], custom_colors[0], custom_colors[3])
    fills = [
        1.0 - tint * (1.0 - np.array(to_rgb(color)))
        for tint, color in zip(GAUGE_TINTS, palette)
    ]
    outline = np.vstack((corners, corners[0]))
    outline_color = "#283d51"
    axis_color = "#596b7c"

    fig, axes = plt.subplots(1, 2, figsize=GAUGE_SIZE)
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.16, top=0.855, wspace=0.12)
    fig.text(0.95, 0.876, math_label(rf"D/J={DMI_RATIO:g}"), fontsize=18, ha="right")

    # 去掉公共对角项后的谱投影对角元由其余两亚晶格的耦合模方决定。
    # 外侧两带的谱投影分母同为正，所以三亚晶格的权重排序相同。
    panels = ((0, r"\varepsilon_1,\ \varepsilon_3"), (1, r"\varepsilon_2"))
    for ax, letter, (band, title) in zip(axes, ("a", "b"), panels):
        zone = Polygon(corners, facecolor=fills[0], edgecolor="none", zorder=1)
        ax.add_patch(zone)

        # W1 作底色，W2 和 W3 分别填在自身权重超过另外两项的区域内。
        band_weights = weights[..., :, band]
        for component in (1, 2):
            other_weights = np.delete(band_weights, component, axis=-1)
            margin = band_weights[..., component] - other_weights.max(axis=-1)
            patch = ax.contourf(
                k_x, k_y, margin, levels=[0.0, 1.0], colors=[fills[component]],
                antialiased=False, zorder=2,
            )
            patch.set_clip_path(zone)

        for start, end in (
            ((-1.19 * x_extent, 0), (1.20 * x_extent, 0)),
            ((0, -1.14 * y_extent), (0, 1.16 * y_extent)),
        ):
            ax.annotate(
                "", xy=end, xytext=start, zorder=3,
                arrowprops=dict(
                    arrowstyle="->", color=axis_color, lw=1.0, shrinkA=0, shrinkB=0,
                    mutation_scale=12,
                ),
            )
        ax.text(1.26 * x_extent, 0, r"$k_x$", va="center", color=axis_color, fontsize=17)
        ax.text(0, 1.22 * y_extent, r"$k_y$", ha="center", va="bottom", color=axis_color, fontsize=17)
        ax.plot(*outline.T, color=outline_color, linewidth=1.5, zorder=4)

        ax.scatter(
            [-valley[0], 0.0, valley[0]], [0.0, 0.0, 0.0],
            s=21, color=outline_color, linewidths=0, zorder=5,
        )
        # 谷点标签朝六角形的外侧偏移，排版距离以点为单位。
        for position, label, offset, ha, va in (
            (valley, "K_+", (8, 6), "left", "bottom"),
            (-valley, "K_-", (-8, 6), "right", "bottom"),
            ((0, 0), r"\Gamma", (7, -7), "left", "top"),
        ):
            ax.annotate(
                math_label(label), position, xytext=offset, textcoords="offset points",
                ha=ha, va=va, fontsize=16, color=outline_color, zorder=6,
            )

        ax.set_title(rf"\textbf{{({letter})}}\enspace " + math_label(title), loc="left", fontsize=21, pad=4)
        ax.set(
            xlim=(-1.31 * x_extent, 1.43 * x_extent),
            ylim=(-1.18 * y_extent, 1.43 * y_extent),
            aspect="equal",
        )
        ax.set_axis_off()

    handles = [
        Patch(
            facecolor=fill, edgecolor=outline_color, linewidth=0.6,
            label=math_label(rf"W_{index}\quad u_{{n,{site}}}>0"),
        )
        for index, (site, fill) in enumerate(zip("ABC", fills), start=1)
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.50, 0.031),
        ncol=3, fontsize=17, frameon=False, handlelength=1.5, columnspacing=1.8,
    )
    save_figure(fig, "kagome_gauge_regions")


#%% 静态路径能带与第一布里渊区 Berry 曲率
def kagome_symmetry_path():
    """返回 Γ→K→M→Γ 路径及其累计长度。M 取 K 所邻边的中点。"""
    vertices = (GAMMA, K_POINT, M_POINT, GAMMA)
    segments = [
        np.linspace(start, end, PATH_STEPS, endpoint=False)
        for start, end in zip(vertices[:-1], vertices[1:])
    ]
    k_path = np.vstack((*segments, GAMMA))
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(k_path, axis=0), axis=1))]
    return k_path, distance, distance[::PATH_STEPS]


def chern_tuple(chern):
    """格式化按能量排序的三带陈数。"""
    values = [f"{c:+d}" if c else "0" for c in chern]
    return r"\left(" + r",\, ".join(values) + r"\right)"


class StraightDashOutline(AbstractPathEffect):
    """把直线导线描边写成等宽矢量矩形，减少 PDF 查看器对细线的取整差异。"""

    def draw_path(self, renderer, gc, tpath, affine, rgbFace=None):
        start, end = affine.transform(tpath.vertices)
        direction = end - start
        length = np.linalg.norm(direction)
        tangent = direction / length
        dash_offset, dash_lengths = gc.get_dashes()
        ink, gap = renderer.points_to_pixels(np.asarray(dash_lengths))
        starts = np.arange(-renderer.points_to_pixels(dash_offset), length, ink + gap)
        stops = np.minimum(starts + ink, length)
        starts = np.maximum(starts, 0.0)
        visible = stops > starts

        half_width = 0.5 * renderer.points_to_pixels(gc.get_linewidth())
        side = half_width * np.array([-tangent[1], tangent[0]])
        first = start + starts[visible, None] * tangent
        last = start + stops[visible, None] * tangent
        rectangles = Path.make_compound_path_from_polys(
            np.stack((first - side, last - side, last + side, first + side), axis=1),
        )
        fill = renderer.new_gc()
        fill.copy_properties(gc)
        fill.set_linewidth(0)
        renderer.draw_path(fill, rectangles, IdentityTransform(), rgbFace=gc.get_rgb())
        fill.restore()


COMPOSITE_GUIDE = dict(**COMPOSITE_DASHED, path_effects=[StraightDashOutline()])


def draw_path_bands(ax, distance, nodes, energies, letter, subtitle):
    # 三列始终对应静态本征态的顺序，圆偏振驱动后也按这三列配色。
    for values, color in zip(energies.T, BAND_COLORS):
        ax.plot(distance, values, color=color, linewidth=2.1, zorder=3)
    for node in nodes[1:-1]:
        ax.axvline(node, color="#aeb8c3", **COMPOSITE_GUIDE)
    ax.set_title(
        rf"\textbf{{({letter})}}\enspace " + math_label(subtitle),
        loc="left", fontsize=20, pad=7,
    )
    pad = 0.026 * nodes[-1]  # 左右留白，便于画出 Γ 点的带接触和间隙标记。
    ax.set_xlim(-pad, nodes[-1] + pad)
    ax.set_xticks(nodes, [math_label(label) for label in (r"\Gamma", "K", "M", r"\Gamma")])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: math_label(f"{value:g}")))
    ax.tick_params(direction="out", length=4, width=0.85, pad=5, labelsize=17)


def annotate_static_path(axes, nodes, gapless, gapped):
    left, right = axes
    # 无 DMI 时在 K 标出下、中带接触，在路径末端的 Γ 标出中、上带接触。
    corner_energy = gapless[PATH_STEPS, 0]
    gamma_energy = gapless[-1, 2]
    left.scatter(
        [nodes[1], nodes[-1]], [corner_energy, gamma_energy], s=30,
        facecolors="white", edgecolors="#33455b", linewidths=1.05, zorder=6,
    )
    pointer = dict(arrowstyle="-", color="#33455b", linewidth=0.8)
    left.annotate(
        "Dirac touching", (nodes[1], corner_energy),
        xytext=(nodes[1] - 0.40, corner_energy - 0.01),
        ha="right", va="center", fontsize=14, arrowprops=pointer,
    )
    left.annotate(
        "Quadratic touching", (nodes[-1], gamma_energy),
        xytext=(nodes[-1] - 0.45, gamma_energy + 0.35),
        ha="right", va="center", fontsize=14, arrowprops=pointer,
    )
    left.annotate(
        "Flat band", (0.28 * nodes[-1], gamma_energy),
        xytext=(0, 8), textcoords="offset points", ha="center",
        fontsize=14, color=BAND_COLORS[2],
    )

    # 间隙箭头从该动量点的一支能带指向相邻能带。
    for x, values, symbol, offset, alignment in (
        (nodes[1], gapped[PATH_STEPS, :2], r"\Delta_K", (9, 0), "left"),
        (nodes[-1], gapped[-1, 1:], r"\Delta_{\Gamma}", (-9, 0), "right"),
    ):
        lower, upper = values
        right.annotate(
            "", (x, upper), (x, lower), zorder=7,
            arrowprops=dict(
                arrowstyle="<->", color="#33455b", linewidth=1.0,
                mutation_scale=10, shrinkA=0, shrinkB=0,
            ),
        )
        right.annotate(
            math_label(symbol), (x, (lower + upper) / 2.0),
            xytext=offset, textcoords="offset points", ha=alignment,
            va="center", fontsize=15, zorder=8,
        )


def draw_static_berry_maps(fig, axes, color_axis, chern):
    # 矩形网格的像素中心处用 FHS 求 Ω，显示时沿第一布里渊区六边形裁切。
    kx_extent, ky_extent = np.max(np.abs(BZ_CORNERS), axis=0)
    x_edges = np.linspace(-kx_extent, kx_extent, BERRY_MAP_POINTS + 1)
    y_edges = np.linspace(-ky_extent, ky_extent, BERRY_MAP_POINTS + 1)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    mesh = np.stack(np.meshgrid(x_centers, y_centers), axis=-1)
    curvature = fhs_curvature(mesh, DMI_RATIO, BERRY_N)
    limit = np.ceil(np.max(np.abs(curvature)))
    norm = SymLogNorm(linthresh=BERRY_MAP_LINTHRESH, vmin=-limit, vmax=limit)
    # 沿用配置中的两种青蓝和两种珊瑚色，零点用白色。
    cmap = LinearSegmentedColormap.from_list(
        "kagome_signed_curvature",
        [custom_colors[1], custom_colors[0], "#ffffff", custom_colors[2], custom_colors[3]],
        N=257,
    )
    outline = np.vstack((BZ_CORNERS, BZ_CORNERS[0]))
    for band, (ax, letter) in enumerate(zip(axes, ("c", "d", "e"))):
        zone = Polygon(BZ_CORNERS, facecolor="none", edgecolor="none")
        ax.add_patch(zone)
        image = ax.pcolormesh(
            x_edges, y_edges, curvature[..., band], cmap=cmap, norm=norm, rasterized=True,
        )
        image.set_clip_path(zone)
        ax.plot(*outline.T, linewidth=1.10, color="#33455b")
        ax.scatter(
            [0.0, K_POINT[0], -K_POINT[0]], [0.0, 0.0, 0.0], s=18,
            facecolors="white", edgecolors="#33455b", linewidths=0.85, zorder=5,
        )
        for point, label, offset, align in (
            (GAMMA, r"\Gamma", (5, 6), "left"),
            (K_POINT, "K", (5, 6), "left"),
            (-K_POINT, "K'", (-5, 6), "right"),
        ):
            ax.annotate(
                math_label(label), point, xytext=offset, textcoords="offset points",
                ha=align, va="bottom", fontsize=13, color="#283d51",
            )

        index = band + 1
        c_number = f"{chern[band]:+d}" if chern[band] else "0"
        ax.set_title(
            rf"\textbf{{({letter})}}\enspace " + math_label(rf"\Omega_{index},\ C_{index}={c_number}"),
            loc="left", fontsize=19, pad=6,
        )
        ax.set(
            xlim=(-1.19 * kx_extent, 1.19 * kx_extent),
            ylim=(-1.16 * ky_extent, 1.16 * ky_extent),
            aspect="equal",
        )
        ticks = [-2, 0, 2]
        tick_text = [math_label(str(value)) for value in ticks]
        ax.set_xticks(ticks, tick_text)
        ax.set_yticks(ticks, tick_text)
        ax.set_xlabel(r"$k_x$", fontsize=18)
        ax.tick_params(labelsize=15, length=3.5, pad=3)
    axes[0].set_ylabel(r"$k_y$", fontsize=18)

    ticks = np.array([1.0, 5.0, 20.0])
    ticks = ticks[ticks < limit]
    fig.colorbar(
        image, cax=color_axis, ticks=np.r_[-ticks[::-1], 0.0, ticks],
        format=FuncFormatter(lambda value, _: math_label(f"{value:g}")),
        label=r"$\Omega_n(\mathbf{k})$",
    )
    color_axis.set_box_aspect(14.0)  # 色条的高度与宽度之比，使其贴合下排热图。
    color_axis.minorticks_off()
    color_axis.tick_params(labelsize=14, length=3.5)
    color_axis.yaxis.label.set_size(18)


def plot_static_summary(distance, nodes, gapless, gapped, chern):
    fig = plt.figure(figsize=STATIC_FIG_SIZE, layout="constrained")
    rows = fig.add_gridspec(2, 1, height_ratios=(1.0, 1.0))
    top = rows[0].subgridspec(1, 2, wspace=0.12)
    bottom = rows[1].subgridspec(1, 4, width_ratios=(1, 1, 1, 0.064), wspace=0.10)
    left = fig.add_subplot(top[0, 0])
    right = fig.add_subplot(top[0, 1], sharey=left)
    for ax, values, letter, ratio in (
        (left, gapless, "a", 0.0), (right, gapped, "b", DMI_RATIO),
    ):
        draw_path_bands(ax, distance, nodes, values, letter, rf"D/J={ratio:g},\quad h=0")
    left.set_ylim(-0.12, gapped.max() + 0.28)
    left.set_ylabel(r"$\varepsilon/(JS)$", fontsize=20)
    annotate_static_path((left, right), nodes, gapless, gapped)

    maps = [fig.add_subplot(bottom[0, i]) for i in range(3)]
    draw_static_berry_maps(fig, maps, fig.add_subplot(bottom[0, 3]), chern)
    save_figure(fig, "kagome_static_bands_berry")


#%% 圆偏振高频零阶准能谱与闭隙
def plot_circular_summary(distance, nodes, static_energies, chern, root):
    fig = plt.figure(figsize=FLOQUET_FIG_SIZE, layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.0, 0.94), wspace=0.15)
    first = fig.add_subplot(grid[0, 0])
    second = fig.add_subplot(grid[0, 1])
    gap_ax = fig.add_subplot(grid[1, :])

    # Owerre 式 (6)–(9) 中，等振幅圆偏振使三个跃迁都乘 J0(α)。
    # 将静态 ε_n 减去 t_z 后乘同一个 Bessel 因子，列序（本征态标签）保持原样。
    centered = static_energies - TZ_BAR
    for ax, letter, alpha in zip((first, second), ("a", "b"), DRIVE_CASES):
        quasienergy = j0(alpha) * centered
        draw_path_bands(ax, distance, nodes, quasienergy, letter, rf"\alpha={alpha:g},\quad D/J={DMI_RATIO:g}")
        ax.set_ylabel(math_label(r"(\varepsilon\, -\, t_z)/(JS)"), fontsize=19)
        ax.margins(y=0.18)  # 各幅使用自己的能量范围，便于观察负 Bessel 因子下的换序。
        ax.set_xlim(right=1.19 * nodes[-1])  # 为右端 Γ 点旁的陈数标注留出横向空间。
        for number, energy, color in zip(chern, quasienergy[-1], BAND_COLORS):
            signed_number = f"{number:+d}" if number else "0"
            ax.annotate(
                math_label(rf"\mathcal{{C}}={signed_number}"), (nodes[-1], energy),
                xytext=(6, 0), textcoords="offset points", ha="left", va="center",
                color=color, fontsize=15,
            )

    gap_k = static_energies[PATH_STEPS, 1] - static_energies[PATH_STEPS, 0]
    gap_gamma = static_energies[-1, 2] - static_energies[-1, 1]
    alphas = np.union1d(np.linspace(0, DRIVE_ALPHA_MAX, DRIVE_ALPHA_POINTS), [root])
    abs_bessel = np.abs(j0(alphas))
    gap_ax.plot(alphas, gap_k * abs_bessel, color=custom_colors[1], lw=2.25, label=r"$\Delta_K$")
    gap_ax.plot(
        alphas, gap_gamma * abs_bessel, color=custom_colors[3],
        label=math_label(r"\Delta_{\Gamma}"), **COMPOSITE_DASHED,
    )
    gap_ax.axvline(root, color="#536474", **COMPOSITE_GUIDE)
    gap_ax.plot(root, 0, "o", markersize=5.5, color="#33455b", markeredgecolor="white", zorder=6)
    gap_ax.annotate(
        math_label(rf"\alpha_c\simeq {root:.6f}"), (root, 1.14 * gap_gamma),
        xytext=(7, 0), textcoords="offset points", ha="left", va="center", fontsize=15,
    )
    for x, ordering in ((root * 0.52, chern), ((root + DRIVE_ALPHA_MAX) / 2.0, chern[::-1])):
        gap_ax.text(
            x, 0.94 * gap_gamma, math_label(r"(C_1,C_2,C_3)=" + chern_tuple(ordering)),
            ha="center", va="center", fontsize=14,
        )
    gap_ax.set(
        xlim=(0, DRIVE_ALPHA_MAX),
        ylim=(-0.065 * gap_gamma, 1.22 * gap_gamma),
        xlabel=r"$\alpha$",
    )
    gap_ax.set_ylabel(r"$\Delta/(JS)$", fontsize=19)
    gap_ax.xaxis.label.set_size(20)
    gap_ax.set_title(r"\textbf{(c)}\enspace Gap closing and band inversion", loc="left", fontsize=20, pad=7)
    gap_ax.set_xticks(np.arange(0.0, DRIVE_ALPHA_MAX + 0.01, 0.4))
    gap_ax.tick_params(length=4.0, width=0.85, pad=4, labelsize=16)
    gap_ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=16, handlelength=2.2)
    save_figure(fig, "kagome_circular_floquet")


#%% 高频驱动零阶 Chern 相图及最小直接带隙
def equal_drive_arguments(phi_degrees):
    """返回等振幅驱动下 (ρ1, ρ2, ρ3)/α。"""
    modulation = (SQRT3 / 2.0) * np.cos(np.deg2rad(phi_degrees))
    return np.stack((
        np.ones_like(modulation), np.sqrt(1.0 + modulation), np.sqrt(1.0 - modulation),
    ), axis=-1)


def minimum_adjacent_gaps(scales_by_sample):
    """在一个倒格原胞搜索两对相邻带的直接带隙，逐对细化最小值。"""
    u = np.arange(PHASE_GAP_GRID, dtype=float) / PHASE_GAP_GRID
    k_mesh = (u[:, None, None] * G1 + u[None, :, None] * G2).reshape(-1, 2)
    minimum_gaps = []

    def gap_at(k, scales, band):
        energies = np.linalg.eigvalsh(hamiltonian(k, DMI_RATIO, bond_scales=scales, h_bar=0.0))
        return energies[band + 1] - energies[band]

    for scales in scales_by_sample:
        energies = np.linalg.eigvalsh(
            hamiltonian(k_mesh, DMI_RATIO, bond_scales=scales, h_bar=0.0),
        )
        gaps = np.diff(energies, axis=-1)
        seeds = np.argmin(gaps, axis=0)
        refined = [
            minimize(
                gap_at, k_mesh[seed], args=(scales, band), method="Nelder-Mead",
                options={"xatol": 1e-7, "fatol": 1e-10},
            ).fun
            for band, seed in enumerate(seeds)
        ]
        minimum_gaps.append(min(gaps.min(), *refined))
    return np.asarray(minimum_gaps)


def plot_anisotropic_phases(chern, root):
    fig, axes = plt.subplots(
        2, 2, figsize=PHASE_FIG_SIZE, layout="constrained",
        gridspec_kw={"height_ratios": (1.30, 0.84), "wspace": 0.13, "hspace": 0.12},
    )
    equal, elliptical = axes[0]
    equal_gap, elliptical_gap = axes[1]
    blue, coral = [
        1.0 - PHASE_FILL_TINT * (1.0 - np.array(to_rgb(color)))
        for color in (custom_colors[0], custom_colors[2])
    ]
    boundary = dict(color="#283d51", linewidth=1.65)
    same_boundary = dict(color=boundary["color"], **COMPOSITE_DASHED)
    guide = dict(color="#647587", **COMPOSITE_GUIDE)
    diagonal = dict(color=custom_colors[1], **COMPOSITE_GUIDE)

    # 在所画的振幅范围内每个因子至多跨越 J0 的第一个零点。
    angles = np.linspace(0.0, 180.0, 721)
    crossings = root / equal_drive_arguments(angles)
    ordered = np.clip(np.sort(crossings, axis=-1), 0.0, DRIVE_ALPHA_MAX)
    edges = np.column_stack((np.zeros_like(angles), ordered, np.full_like(angles, DRIVE_ALPHA_MAX)))
    for interval, color in enumerate((blue, coral, blue, coral)):
        equal.fill_between(angles, edges[:, interval], edges[:, interval + 1], color=color, lw=0)
    for curve in crossings.T:
        equal.plot(angles, curve, **boundary)

    # α=2 截线与 ρ2、ρ3 零线的精确交点。
    cosine = ((root / PHASE_LEVEL_ALPHA) ** 2 - 1.0) / (SQRT3 / 2.0)
    left_crossing = np.rad2deg(np.arccos(cosine))
    phase_crossings = np.array([left_crossing, 180.0 - left_crossing])
    equal.axhline(PHASE_LEVEL_ALPHA, **guide)
    equal.plot(
        phase_crossings, [PHASE_LEVEL_ALPHA] * 2, "o", markersize=5.5,
        markerfacecolor="white", markeredgecolor="#283d51", zorder=5,
    )
    for index, angle, dy in ((0, 29.0, 5), (1, 34.0, -7), (2, 146.0, -7)):
        height = root / equal_drive_arguments(angle)[index]
        equal.annotate(
            math_label(rf"\rho_{index + 1}=z_1"), (angle, height), xytext=(0, dy),
            textcoords="offset points", ha="center", va="bottom" if dy > 0 else "top", fontsize=13,
        )
    equal.annotate(
        math_label(rf"\alpha={PHASE_LEVEL_ALPHA:g}"), (174, PHASE_LEVEL_ALPHA),
        xytext=(0, 4), textcoords="offset points", va="bottom", ha="right", fontsize=13,
    )
    equal.set(xlim=(0, 180), ylim=(0, DRIVE_ALPHA_MAX))
    equal.set_xlabel(r"$\phi\ ({}^\circ)$", fontsize=19)
    equal.set_ylabel(r"$\alpha$", fontsize=20)
    equal.set_title(
        r"\textbf{(a)}\enspace " + math_label(r"\alpha_x=\alpha_y=\alpha"),
        loc="left", fontsize=20, pad=7,
    )

    # φ=π/2 时 ρ2=ρ3，所以椭圆两侧的乘积符号只由 J0(αx) 决定。
    elliptical.axvspan(0, root, facecolor=blue, linewidth=0)
    elliptical.axvspan(root, PHASE_AXIS_MAX, facecolor=coral, linewidth=0)
    elliptical.axvline(root, **boundary)
    ellipse_x = np.linspace(0, min(PHASE_AXIS_MAX, 2.0 * root), 601)
    ellipse_y = np.sqrt((4.0 * root**2 - ellipse_x**2) / 3.0)
    elliptical.plot(ellipse_x, ellipse_y, **same_boundary)
    elliptical.plot([0, PHASE_AXIS_MAX], [0, PHASE_AXIS_MAX], **diagonal)
    elliptical.axvline(PHASE_LEVEL_X, **guide)
    ellipse_crossing = np.sqrt((4.0 * root**2 - PHASE_LEVEL_X**2) / 3.0)
    elliptical.plot(
        [root, PHASE_LEVEL_X], [root, ellipse_crossing], "o", markersize=5.5,
        markerfacecolor="white", markeredgecolor="#283d51", zorder=6,
    )
    elliptical.annotate(
        r"$(z_1,z_1)$", (root, root), xytext=(15, -25), textcoords="offset points",
        ha="left", va="top", fontsize=13,
        arrowprops=dict(arrowstyle="-", color="#647587", linewidth=0.8),
    )
    elliptical.annotate(
        r"$\alpha_x=\alpha_y$", (4.10, 4.10), xytext=(2, -17),
        textcoords="offset points", fontsize=13, color=custom_colors[1],
    )
    elliptical.annotate(
        r"$\alpha_x=z_1$", (root, 4.64), xytext=(6, 0),
        textcoords="offset points", va="center", fontsize=13,
    )
    elliptical.annotate(
        math_label(rf"\alpha_x={PHASE_LEVEL_X:g}"), (PHASE_LEVEL_X, 4.64), xytext=(-6, 0),
        textcoords="offset points", va="center", ha="right", fontsize=13,
    )
    elliptical.set(xlim=(0, PHASE_AXIS_MAX), ylim=(0, PHASE_AXIS_MAX))
    elliptical.set_xlabel(r"$\alpha_x$", fontsize=19)
    elliptical.set_ylabel(r"$\alpha_y$", fontsize=20)
    elliptical.set_title(
        r"\textbf{(b)}\enspace " + math_label(rf"\phi=\pi/2,\quad D/J={DMI_RATIO:g}"),
        loc="left", fontsize=20, pad=7,
    )

    fig.legend(
        handles=[
            Patch(facecolor=blue, label=math_label(chern_tuple(chern))),
            Patch(facecolor=coral, label=math_label(chern_tuple(chern[::-1]))),
            Line2D([], [], **boundary, label="Chern reversal"),
            Line2D([], [], **same_boundary, label="Closing with same Chern numbers"),
        ],
        loc="outside upper center", ncol=4, frameon=False, fontsize=15,
        handlelength=2.1, columnspacing=1.75,
    )

    phase_cut = np.union1d(np.linspace(0.0, 180.0, PHASE_CUT_POINTS), phase_crossings)
    y_cut = np.union1d(np.linspace(0.0, PHASE_AXIS_MAX, PHASE_CUT_POINTS), [ellipse_crossing])
    scale_on_phase_cut = j0(PHASE_LEVEL_ALPHA * equal_drive_arguments(phase_cut))
    rho_equal = 0.5 * np.sqrt(PHASE_LEVEL_X**2 + 3.0 * y_cut**2)
    scale_on_y_cut = j0(np.column_stack((np.full_like(y_cut, PHASE_LEVEL_X), rho_equal, rho_equal)))
    cuts = (
        (equal_gap, "c", phase_cut, scale_on_phase_cut, phase_crossings,
         r"$\phi\ ({}^\circ)$", rf"\alpha={PHASE_LEVEL_ALPHA:g}"),
        (elliptical_gap, "d", y_cut, scale_on_y_cut, [ellipse_crossing],
         r"$\alpha_y$", rf"\alpha_x={PHASE_LEVEL_X:g},\quad\phi=\pi/2"),
    )
    for ax, letter, parameter, scales, critical_values, xlabel, title in cuts:
        gap = minimum_adjacent_gaps(scales)
        gap_scale = gap.max()
        ax.plot(parameter, gap, color=custom_colors[1], linewidth=2.0)
        for closing_at in critical_values:
            ax.axvline(closing_at, **guide)
            ax.plot(
                closing_at, 0.0, "o", markersize=5, markerfacecolor="white",
                markeredgecolor="#283d51", zorder=5,
            )
            value_text = rf"{closing_at:.2f}^\circ" if letter == "c" else rf"\alpha_y={closing_at:.2f}"
            ax.annotate(
                math_label(value_text), (closing_at, 0.85), xycoords=("data", "axes fraction"),
                xytext=(6, 0), textcoords="offset points", ha="left", va="center", fontsize=13,
            )
        ax.set(xlim=(parameter[0], parameter[-1]), ylim=(-0.055 * gap_scale, 1.13 * gap_scale))
        ax.set_xlabel(xlabel, fontsize=19)
        ax.set_ylabel(r"$\Delta_{\min}/(JS)$", fontsize=18)
        ax.set_title(
            rf"\textbf{{({letter})}}\enspace " + math_label(title),
            loc="left", fontsize=19, pad=7,
        )
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        print(f"截线 {letter} 的闭隙点：{np.round(critical_values, 6)}")
    for ax in axes.flat:
        ax.tick_params(length=4, width=0.85, pad=4, labelsize=16)
    equal.set_xticks(np.arange(0, 181, 30))
    equal_gap.set_xticks(np.arange(0, 181, 30))
    save_figure(fig, "kagome_floquet_chern_phase")


def plot_kagome_composites():
    k_path, distance, nodes = kagome_symmetry_path()
    gapless, gapped = [
        np.linalg.eigvalsh(hamiltonian(k_path, ratio, h_bar=0.0))
        for ratio in (0.0, DMI_RATIO)
    ]
    chern = np.rint(fhs_chern(DMI_RATIO, BERRY_N)).astype(int)
    root = jn_zeros(0, 1)[0]
    plot_static_summary(distance, nodes, gapless, gapped, chern)
    plot_circular_summary(distance, nodes, gapped, chern, root)
    plot_anisotropic_phases(chern, root)


def main():
    # 在相同的 k 网格上求两组能谱，统一它们的纵向能量尺度。
    axis = np.linspace(-np.pi, np.pi, SURFACE_POINTS)
    k_x, k_y = np.meshgrid(axis, axis)
    k = np.stack((k_x, k_y), axis=-1)
    dmi_stem = f"kagome_bands_d{DMI_RATIO:g}".replace(".", "")
    cases = ((0.0, "kagome_bands_d0"), (DMI_RATIO, dmi_stem))
    spectra = [np.linalg.eigvalsh(hamiltonian(k, ratio)) for ratio, _ in cases]
    energy_limits = (
        min(0.0, *(values.min() for values in spectra)),
        max(values.max() for values in spectra) + 0.35,
    )
    for (ratio, stem), energies in zip(cases, spectra):
        plot_band_surfaces(k_x, k_y, energies, ratio, energy_limits, stem)
    plot_berry_curvature()
    plot_gauge_regions()
    plot_kagome_composites()


if __name__ == "__main__":
    main()
