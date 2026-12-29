"""
SolarForge：太陽能電池設計師（單一檔案版）
=============================================
以 Python 最佳化矽太陽能電池的抗反射膜與 pn 接面，從「光照到表面」一路算到「輸出功率」。

使用方式
--------
    python solarforge.py demo          產生所有分析圖表與結果表（docs/figures/、docs/results.md）
    python solarforge.py test          執行 21 項物理正確性測試（需要 pytest）
    streamlit run solarforge.py        打開互動介面（需要 streamlit）

在其他程式中使用：
    from solarforge import SolarCell, Stack
    print(SolarCell(stack=Stack.from_spec(["SiO2", "TiO2"], [99, 68])).iv().summary())

檔案結構（各部分以 ==== 分隔線標示）
--------------------------------------
    第 1 部分  太陽光譜與物理常數        第 7 部分  最佳化與 Monte Carlo
    第 2 部分  材料光學常數              第 8 部分  圖表樣式
    第 3 部分  薄膜光學（轉移矩陣法）    第 9 部分  一鍵產生分析圖表
    第 4 部分  pn 接面與 I–V 曲線        第 10 部分 Streamlit 互動介面
    第 5 部分  SolarCell                 第 11 部分 物理正確性測試
    第 6 部分  薄膜顏色                  第 12 部分 主程式入口
"""
from __future__ import annotations

import csv
import itertools
import sys
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import matplotlib
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, differential_evolution, minimize_scalar

try:  # pytest 只有跑測試時才需要
    import pytest
except ImportError:  # pragma: no cover
    pytest = None

HERE = Path(__file__).resolve().parent


# ============================================================================
# 第 1 部分：太陽光譜與物理常數
# ============================================================================
# spectrum.py — 太陽光譜
#
# 預設提供「近似 AM1.5G 光譜」：5778 K 黑體輻射，等比例縮放到總照度 1000 W/m²（標準測試條件 STC）。
# 黑體近似沒有大氣吸收帶，紅外光的比例偏高，所以縮放到 1000 W/m² 後，矽可用波段（< 1107 nm）的
# 光子反而偏少：理論最大光電流約 39.9 mA/cm²，低於真實 AM1.5G，因此效率的「絕對值」會被低估。
# 但比較不同膜層設計時的「相對好壞」不受影響。
#
# 要得到更準確的結果，請從 NREL 下載 ASTM G173-03 光譜（AM1.5G），
# 存成 CSV 後用 load_astm_g173() 讀入，程式其餘部分完全不必修改。

# 物理常數（SI）
H = 6.62607015e-34  # 普朗克常數 J·s
C = 2.99792458e8  # 光速 m/s
KB = 1.380649e-23  # 波茲曼常數 J/K
Q = 1.602176634e-19  # 基本電荷 C


def planck_spectral_irradiance(wl_nm, T=5778.0):
    """黑體光譜輻射度（相對值），B_λ(T) ∝ (2hc²/λ⁵) / (exp(hc/λkT) − 1)。"""
    lam = np.asarray(wl_nm, dtype=float) * 1e-9
    return (2 * H * C**2 / lam**5) / np.expm1(H * C / (lam * KB * T))


class Spectrum:
    """太陽光譜 E(λ)，單位 W·m⁻²·nm⁻¹。"""

    def __init__(self, wl_nm, irradiance, name="spectrum"):
        self.wl = np.asarray(wl_nm, dtype=float)
        self.E = np.asarray(irradiance, dtype=float)
        self.name = name

    def irradiance(self, wl_nm):
        return np.interp(wl_nm, self.wl, self.E, left=0.0, right=0.0)

    def photon_flux(self, wl_nm):
        """光子通量 Φ(λ) = E(λ)·λ / (hc)，單位 photons·m⁻²·s⁻¹·nm⁻¹。"""
        wl = np.asarray(wl_nm, dtype=float)
        return self.irradiance(wl) * (wl * 1e-9) / (H * C)

    @property
    def total_power(self):
        """總照度 (W/m²)。"""
        return float(np.trapezoid(self.E, self.wl))


def approx_am15g(T=5778.0, total=1000.0) -> Spectrum:
    """以黑體近似 AM1.5G：280–4000 nm 積分總照度 = total (W/m²)。"""
    wl = np.arange(280.0, 4000.0 + 1, 1.0)
    B = planck_spectral_irradiance(wl, T)
    E = B * total / np.trapezoid(B, wl)
    return Spectrum(wl, E, name=f"Blackbody {T:.0f} K scaled to {total:.0f} W/m² (approx. AM1.5G)")


def load_astm_g173(path: str, column: str = "global") -> Spectrum:
    """讀取 NREL ASTM G173-03 CSV。

    CSV 欄位通常為：Wvlgth nm, Etr W*m-2*nm-1, Global tilt W*m-2*nm-1, Direct+circumsolar W*m-2*nm-1
    column 可為 "global"（AM1.5G，預設）、"direct"（AM1.5D）或 "etr"（AM0）。
    """
    idx = {"etr": 1, "global": 2, "direct": 3}[column.lower()]
    wl, E = [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            try:
                wl.append(float(row[0]))
                E.append(float(row[idx]))
            except (ValueError, IndexError):
                continue
    return Spectrum(wl, E, name=f"ASTM G173 ({column})")


def max_photocurrent(spectrum: Spectrum, wl_max_nm=1107.0):
    """理論上限：所有 λ < wl_max 的光子都轉成電子時的電流密度 (mA/cm²)。

    1107 nm 對應矽的能隙 1.12 eV。
    """
    wl = np.arange(280.0, wl_max_nm, 1.0)
    J = Q * np.trapezoid(spectrum.photon_flux(wl), wl)  # A/m²
    return J * 0.1  # A/m² -> mA/cm²


G173_PATH = Path(__file__).resolve().parent / "data" / "ASTMG173.csv"


@lru_cache(maxsize=1)
def default_spectrum() -> Spectrum:
    """若 data/ASTMG173.csv 存在就用真實 AM1.5G，否則用黑體近似。整個程式都透過這裡取得預設光譜。"""
    if G173_PATH.exists():
        return load_astm_g173(str(G173_PATH))
    return approx_am15g()


# ============================================================================
# 第 2 部分：材料光學常數
# ============================================================================
# materials.py — 材料光學常數（複數折射率 N = n - i k）
#
# 包含：
# * 抗反射膜材料的 Sellmeier / Cauchy 色散模型（文獻係數）
# * 矽（Si）的 n、k 表格資料（Green 2008，取自 PVEducation 資料表），以內插取得任意波長的值
# * 讀取外部 CSV（例如從 refractiveindex.info 下載的資料）的函式
#
# 慣例：本程式全部採用 N = n - i k（Macleod 薄膜光學慣例），k ≥ 0 代表吸收。
# 波長單位一律用 nm。

# ---------------------------------------------------------------------------
# 1. 色散模型
# ---------------------------------------------------------------------------


def sellmeier(B, C) -> Callable[[np.ndarray], np.ndarray]:
    """回傳 Sellmeier 色散函式 n(λ)。

    n^2 - 1 = Σ B_i λ^2 / (λ^2 - C_i^2)，λ 以 µm 計。
    B、C 為等長序列（C 單位 µm）。
    """
    B = np.asarray(B, dtype=float)
    C = np.asarray(C, dtype=float)

    def n_of(wl_nm):
        lam = np.asarray(wl_nm, dtype=float) / 1000.0  # nm -> µm
        lam2 = lam[..., None] ** 2
        n2 = 1.0 + np.sum(B * lam2 / (lam2 - C**2), axis=-1)
        return np.sqrt(n2)

    return n_of


def constant(n_value: float) -> Callable[[np.ndarray], np.ndarray]:
    """固定折射率（無色散）。"""

    def n_of(wl_nm):
        return np.full_like(np.asarray(wl_nm, dtype=float), n_value)

    return n_of


def devore_tio2(wl_nm):
    """TiO2（金紅石 rutile，ordinary ray）— DeVore (1951)：n^2 = 5.913 + 0.2441/(λ^2 - 0.0803)，λ 以 µm 計。

    注意：鍍膜用的 TiO2 薄膜（多為非晶或銳鈦礦）折射率通常較低（約 2.3–2.5），
    此處取 0.93 倍做為薄膜的近似修正。
    DeVore 公式在 283 nm 有極點，而 TiO2 在 380 nm 以下本來就會強烈吸收（能隙約 3.2 eV），
    所以 360 nm 以下固定取 360 nm 的值，避免公式失真（UV 吸收未納入模型）。
    """
    lam = np.maximum(np.asarray(wl_nm, dtype=float), 360.0) / 1000.0
    n_bulk = np.sqrt(5.913 + 0.2441 / (lam**2 - 0.0803))
    return 0.93 * n_bulk


@dataclass
class Material:
    """一種材料：名稱 + 回傳複數折射率的函式。"""

    name: str
    n_func: Callable[[np.ndarray], np.ndarray]
    k_func: Callable[[np.ndarray], np.ndarray] | None = None
    note: str = ""

    def N(self, wl_nm) -> np.ndarray:
        """複數折射率 N = n - i k。"""
        wl = np.asarray(wl_nm, dtype=float)
        n = self.n_func(wl)
        k = self.k_func(wl) if self.k_func is not None else np.zeros_like(wl)
        return n - 1j * k


# 抗反射膜材料庫（皆視為在 300–1200 nm 幾乎不吸收）
COATINGS: Dict[str, Material] = {
    "MgF2": Material(
        "MgF2",
        sellmeier([0.48755108, 0.39875031, 2.3120353], [0.04338408, 0.09461442, 23.793604]),
        note="Dodge (1984), ordinary ray",
    ),
    "SiO2": Material(
        "SiO2",
        sellmeier([0.6961663, 0.4079426, 0.8974794], [0.0684043, 0.1162414, 9.896161]),
        note="Malitson (1965), fused silica",
    ),
    "Al2O3": Material(
        "Al2O3",
        sellmeier([1.4313493, 0.65054713, 5.3414021], [0.0726631, 0.1193242, 18.028251]),
        note="Malitson (1962), sapphire ordinary ray",
    ),
    "Si3N4": Material(
        "Si3N4",
        sellmeier([3.0249, 40314.0], [0.1353406, 1239.842]),
        note="Luke et al. (2015), stoichiometric Si3N4",
    ),
    "TiO2": Material("TiO2", devore_tio2, note="DeVore (1951) rutile × 0.93 thin-film correction"),
}

# 入射介質（環境）
AMBIENTS: Dict[str, float] = {
    "Air (n=1.00)": 1.00,
    "Glass/EVA (n=1.50)": 1.50,  # 封裝在模組玻璃與 EVA 膠膜下
}

# ---------------------------------------------------------------------------
# 2. 矽的光學常數（表格 + 內插）
# ---------------------------------------------------------------------------

# Green, M. A. (2008). Sol. Energy Mater. Sol. Cells 92, 1305–1310.
# 數值取自 PVEducation「Optical Properties of Silicon」資料表（50 nm 間隔）。
# 欄位：波長 (nm), 吸收係數 α (1/cm), n
_SI_TABLE = np.array(
    [
        [300, 1.73e6, 5.055],
        [350, 1.04e6, 5.483],
        [400, 9.52e4, 5.587],
        [450, 2.55e4, 4.676],
        [500, 1.11e4, 4.293],
        [550, 6.39e3, 4.077],
        [600, 4.14e3, 3.939],
        [650, 2.81e3, 3.844],
        [700, 1.90e3, 3.774],
        [750, 1.30e3, 3.723],
        [800, 8.50e2, 3.681],
        [850, 5.35e2, 3.650],
        [900, 3.06e2, 3.620],
        [950, 1.57e2, 3.592],
        [1000, 6.40e1, 3.570],
        [1050, 1.63e1, 3.554],
        [1100, 3.50e0, 3.541],
        [1150, 6.80e-1, 3.530],
        [1200, 2.20e-2, 3.520],
    ]
)


class TabulatedSilicon:
    """以表格內插的矽光學常數。

    * n 以線性內插
    * α 在對數空間內插（α 跨越 8 個數量級，線性內插會嚴重失真）
    * k 由 α 換算：k = α λ / (4π)
    """

    def __init__(self, table: np.ndarray | None = None):
        t = _SI_TABLE if table is None else np.asarray(table, dtype=float)
        self.wl = t[:, 0]
        self.alpha_tab = t[:, 1]
        self.n_tab = t[:, 2]

    def n(self, wl_nm):
        return np.interp(wl_nm, self.wl, self.n_tab)

    def alpha(self, wl_nm):
        """吸收係數 α，單位 1/cm。"""
        log_a = np.interp(wl_nm, self.wl, np.log10(self.alpha_tab))
        return 10.0**log_a

    def k(self, wl_nm):
        wl_cm = np.asarray(wl_nm, dtype=float) * 1e-7
        return self.alpha(wl_nm) * wl_cm / (4 * np.pi)

    def N(self, wl_nm):
        return self.n(wl_nm) - 1j * self.k(wl_nm)


SILICON = TabulatedSilicon()


def load_nk_csv(path: str) -> Material:
    """讀取三欄 CSV（wavelength_nm, n, k）並回傳 Material。

    可用於替換成自己下載的實驗數據（例如 refractiveindex.info 的 CSV，
    注意該網站的波長單位是 µm，若是 µm 請先乘以 1000）。
    """
    wl, n, k = [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            try:
                wl.append(float(row[0]))
                n.append(float(row[1]))
                k.append(float(row[2]) if len(row) > 2 and row[2] else 0.0)
            except (ValueError, IndexError):
                continue  # 跳過標題列
    wl, n, k = map(np.asarray, (wl, n, k))
    order = np.argsort(wl)
    wl, n, k = wl[order], n[order], k[order]
    name = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return Material(name, lambda x: np.interp(x, wl, n), lambda x: np.interp(x, wl, k), note=f"CSV: {path}")


# ============================================================================
# 第 3 部分：薄膜光學（轉移矩陣法）
# ============================================================================
# optics.py — 多層薄膜光學：轉移矩陣法（Transfer Matrix Method, TMM）
#
# 結構：入射介質 (n0) | 第 1 層 | 第 2 層 | ... | 第 m 層 | 基板（矽，半無限厚）
#
# 每一層 j 的特徵矩陣（Macleod, Thin-Film Optical Filters）：
#     M_j = [[cos δ_j,          i sin δ_j / η_j],
#            [i η_j sin δ_j,    cos δ_j        ]]
#     δ_j = 2π N_j d_j cos θ_j / λ            （相位厚度）
#     η_j = N_j cos θ_j  (s 偏振)  或  N_j / cos θ_j  (p 偏振)   （光學導納，以 Y0 為單位）
#
# 整個膜堆：[B, C]^T = (Π_j M_j) · [1, η_sub]^T
#     反射係數 r = (η0 B − C) / (η0 B + C)，反射率 R = |r|²
#     穿透率   T = 4 η0 Re(η_sub) / |η0 B + C|²
#
# 全部以 NumPy 陣列對「所有波長」同時運算（向量化），不寫 Python 迴圈跑波長。

@dataclass
class Layer:
    material: Material
    thickness_nm: float

    def __repr__(self):
        return f"{self.material.name}({self.thickness_nm:.1f} nm)"


@dataclass
class Stack:
    """抗反射膜堆。layers[0] 是最靠近入射介質（最上面）的一層。"""

    layers: List[Layer] = field(default_factory=list)
    n_ambient: float = 1.0

    @classmethod
    def from_spec(cls, names: Sequence[str], thicknesses: Sequence[float], n_ambient=1.0):
        return cls([Layer(COATINGS[n], float(d)) for n, d in zip(names, thicknesses)], n_ambient)

    def __repr__(self):
        return " / ".join(map(repr, self.layers)) + " / Si" if self.layers else "bare Si"


def _cos_theta(N, n0_sin0):
    """由 Snell 定律 N_j sin θ_j = n0 sin θ0 求 cos θ_j（複數）。

    在 N = n − ik 慣例下，取 Im(N cos θ) ≤ 0 的分支，對應波在介質中往前傳播時衰減。
    """
    cos_t = np.sqrt(1 - (n0_sin0 / N) ** 2 + 0j)
    flip = np.imag(N * cos_t) > 0
    return np.where(flip, -cos_t, cos_t)


def _admittance(N, cos_t, pol):
    return N * cos_t if pol == "s" else N / cos_t


def rt_coefficients(stack: Stack, wl_nm, angle_deg=0.0, pol="s", substrate=SILICON):
    """計算單一偏振的反射率 R 與進入基板的穿透率 T。回傳 (R, T)。"""
    wl = np.atleast_1d(np.asarray(wl_nm, dtype=float))
    th0 = np.deg2rad(angle_deg)
    n0 = stack.n_ambient
    s0 = n0 * np.sin(th0)

    eta0 = _admittance(n0 + 0j, np.cos(th0) + 0j, pol)

    N_sub = substrate.N(wl)
    eta_sub = _admittance(N_sub, _cos_theta(N_sub, s0), pol)

    # 膜堆總矩陣 M = M1·M2·…·Mm，逐元素寫成 2×2 以便對所有波長向量化
    m11 = np.ones_like(wl, dtype=complex)
    m12 = np.zeros_like(wl, dtype=complex)
    m21 = np.zeros_like(wl, dtype=complex)
    m22 = np.ones_like(wl, dtype=complex)
    for layer in stack.layers:
        N = layer.material.N(wl) + 0j
        cos_t = _cos_theta(N, s0)
        eta = _admittance(N, cos_t, pol)
        delta = 2 * np.pi * N * layer.thickness_nm * cos_t / wl
        c, s = np.cos(delta), np.sin(delta)
        a11, a12, a21, a22 = c, 1j * s / eta, 1j * eta * s, c
        m11, m12, m21, m22 = (
            m11 * a11 + m12 * a21,
            m11 * a12 + m12 * a22,
            m21 * a11 + m22 * a21,
            m21 * a12 + m22 * a22,
        )

    B = m11 + m12 * eta_sub
    Cc = m21 + m22 * eta_sub
    denom = eta0 * B + Cc
    r = (eta0 * B - Cc) / denom
    R = np.abs(r) ** 2
    T = 4 * np.real(eta0) * np.real(eta_sub) / np.abs(denom) ** 2
    return R, T


def reflectance(stack: Stack, wl_nm, angle_deg=0.0, pol="unpolarized", substrate=SILICON):
    """反射率 R(λ)。陽光是非偏振光，取 s、p 平均。"""
    if pol in ("s", "p"):
        return rt_coefficients(stack, wl_nm, angle_deg, pol, substrate)[0]
    Rs, _ = rt_coefficients(stack, wl_nm, angle_deg, "s", substrate)
    Rp, _ = rt_coefficients(stack, wl_nm, angle_deg, "p", substrate)
    return 0.5 * (Rs + Rp)


def transmittance(stack: Stack, wl_nm, angle_deg=0.0, substrate=SILICON):
    """進入矽的穿透率 T(λ)（s、p 平均）。膜層不吸收時 T = 1 − R。"""
    _, Ts = rt_coefficients(stack, wl_nm, angle_deg, "s", substrate)
    _, Tp = rt_coefficients(stack, wl_nm, angle_deg, "p", substrate)
    return 0.5 * (Ts + Tp)


def quarter_wave(n_film, wl0_nm=600.0):
    """四分之一波長膜厚度 d = λ0 / (4 n)。"""
    return wl0_nm / (4.0 * n_film)


def ideal_single_layer_index(n0, n_sub):
    """單層膜在設計波長達到零反射的理想折射率 n = √(n0·n_sub)。"""
    return np.sqrt(n0 * n_sub)


# ============================================================================
# 第 4 部分：pn 接面與 I–V 曲線
# ============================================================================
# device.py — pn 接面與太陽能電池電性
#
# 從半導體物理參數（摻雜濃度、少數載子壽命、厚度、溫度）算出暗飽和電流密度 J0，
# 再用單二極體模型（含串聯電阻 Rs、並聯電阻 Rsh）解出 I–V 曲線。
#
# 單位：長度 cm、濃度 cm⁻³、電流密度 A/cm²、電壓 V、電阻 Ω·cm²。
#
# 單二極體模型（隱函數，J 同時出現在等號兩邊）：
#     J = J_ph − J0·[exp((V + J·Rs) / (n·V_T)) − 1] − (V + J·Rs) / Rsh
# 因為沒有解析解，對每個 V 都用 Brent 法（scipy.optimize.brentq）數值求根。

# ---------------------------------------------------------------------------
# 1. 矽的材料參數
# ---------------------------------------------------------------------------


def thermal_voltage(T):
    """熱電壓 V_T = kT/q (V)。"""
    return KB * T / Q


def bandgap_si(T):
    """Varshni 方程：Eg(T) = Eg(0) − αT²/(T + β)，矽 Eg(0)=1.170 eV、α=4.73e-4 eV/K、β=636 K。"""
    return 1.170 - 4.73e-4 * T**2 / (T + 636.0)


def intrinsic_concentration(T):
    """本質載子濃度 n_i = √(Nc·Nv)·exp(−Eg / 2kT)。

    有效能態密度 Nc = 2.86e19、Nv = 3.10e19 cm⁻³（300 K，Green 1990），並隨 T^1.5 變化。
    300 K 時約 1.0e10 cm⁻³。
    """
    Nc = 2.86e19 * (T / 300.0) ** 1.5
    Nv = 3.10e19 * (T / 300.0) ** 1.5
    return np.sqrt(Nc * Nv) * np.exp(-bandgap_si(T) * Q / (2 * KB * T))


def mobility(N_doping, carrier, T=300.0):
    """Caughey–Thomas 遷移率模型 (cm²/V·s)：μ = μ_min + (μ_max − μ_min) / (1 + (N/N_ref)^α)。

    參數為矽的常用值；μ_max 依晶格散射隨溫度下降（電子 T^-2.5、電洞 T^-2.2）。
    """
    if carrier == "electron":
        mu_min, mu_max, N_ref, a, texp = 68.5, 1414.0, 9.20e16, 0.711, -2.5
    elif carrier == "hole":
        mu_min, mu_max, N_ref, a, texp = 44.9, 470.5, 2.23e17, 0.719, -2.2
    else:
        raise ValueError("carrier must be 'electron' or 'hole'")
    mu_max = mu_max * (T / 300.0) ** texp
    return mu_min + (mu_max - mu_min) / (1.0 + (N_doping / N_ref) ** a)


def _region_saturation(N_dop, D, L, W, S):
    """單一準中性區對 J0 的貢獻（有限厚度 + 表面復合速度 S 的修正）。

    J0 = q n_i² D / (N L) · G，幾何因子
    G = [ (S L/D) cosh(W/L) + sinh(W/L) ] / [ (S L/D) sinh(W/L) + cosh(W/L) ]
    W ≫ L 時 G → 1（長二極體）。這裡回傳不含 q n_i² 的部分。
    """
    x = W / L
    s = S * L / D
    G = (s * np.cosh(x) + np.sinh(x)) / (s * np.sinh(x) + np.cosh(x))
    return D / (N_dop * L) * G


# ---------------------------------------------------------------------------
# 2. 元件
# ---------------------------------------------------------------------------


@dataclass
class PNJunction:
    """n⁺p 矽太陽能電池（n⁺ 射極在受光面、p 型基極）。"""

    N_A: float = 1.0e16  # 基極受體濃度 (cm⁻³)
    N_D: float = 1.0e19  # 射極施體濃度 (cm⁻³)
    tau_n: float = 100e-6  # 基極電子壽命 (s)
    tau_p: float = 1e-6  # 射極電洞壽命 (s)
    W_base: float = 180e-4  # 基極（晶圓）厚度 (cm)，180 µm
    W_emitter: float = 0.5e-4  # 射極厚度 (cm)，0.5 µm
    S_rear: float = 100.0  # 背面表面復合速度 (cm/s)
    S_front: float = 1.0e4  # 正面表面復合速度 (cm/s)
    T: float = 298.15  # 溫度 (K)，STC 為 25 °C
    n_ideality: float = 1.0
    Rs: float = 0.5  # 串聯電阻 (Ω·cm²)
    Rsh: float = 1.0e4  # 並聯電阻 (Ω·cm²)

    def diffusion(self):
        """回傳 (D_n, L_n, D_p, L_p)：愛因斯坦關係 D = μ kT/q，擴散長度 L = √(D τ)。"""
        Vt = thermal_voltage(self.T)
        Dn = mobility(self.N_A, "electron", self.T) * Vt
        Dp = mobility(self.N_D, "hole", self.T) * Vt
        return Dn, np.sqrt(Dn * self.tau_n), Dp, np.sqrt(Dp * self.tau_p)

    def J0(self):
        """暗飽和電流密度 (A/cm²) = 基極貢獻 + 射極貢獻。"""
        ni = intrinsic_concentration(self.T)
        Dn, Ln, Dp, Lp = self.diffusion()
        base = _region_saturation(self.N_A, Dn, Ln, self.W_base, self.S_rear)
        emitter = _region_saturation(self.N_D, Dp, Lp, self.W_emitter, self.S_front)
        return Q * ni**2 * (base + emitter)


def diode_current(V, J_ph, J0, Vt_n, Rs, Rsh):
    """解單二極體隱函數，回傳電流密度 J (A/cm²)。V 可為純量或陣列。"""

    def f(J, v):
        x = (v + J * Rs) / Vt_n
        return J_ph - J0 * np.expm1(min(x, 700.0)) - (v + J * Rs) / Rsh - J

    def solve_one(v):
        if Rs == 0:  # 沒有串聯電阻時方程式是顯式的，直接代入
            return J_ph - J0 * np.expm1(min(v / Vt_n, 700.0)) - v / Rsh
        hi = J_ph + 1e-12  # f(hi) ≤ 0（電流不可能超過光電流）
        lo = -1e-3
        while f(lo, v) < 0:  # 往負方向擴大搜尋區間直到變號
            lo *= 2
            if lo < -1e6:
                raise RuntimeError("找不到求根區間")
        if f(hi, v) > 0:
            return hi
        return brentq(f, lo, hi, args=(v,), xtol=1e-15, rtol=1e-12)

    V = np.asarray(V, dtype=float)
    if V.ndim == 0:
        return solve_one(float(V))
    return np.array([solve_one(v) for v in V])


@dataclass
class IVResult:
    V: np.ndarray
    J: np.ndarray  # A/cm²
    Jsc: float  # A/cm²
    Voc: float  # V
    Vmp: float
    Jmp: float
    Pmax: float  # W/cm²
    FF: float
    efficiency: float  # 0–1

    def summary(self):
        return (
            f"Jsc = {self.Jsc*1e3:6.2f} mA/cm² | Voc = {self.Voc*1e3:6.1f} mV | "
            f"FF = {self.FF*100:5.2f} % | η = {self.efficiency*100:5.2f} %"
        )


def solve_iv(J_ph, device: PNJunction, P_in=0.1, n_points=200) -> IVResult:
    """由光電流 J_ph (A/cm²) 與元件參數求 I–V 曲線與效率。P_in 為入射功率 (W/cm²)，STC 為 0.1。"""
    J0 = device.J0()
    Vt_n = device.n_ideality * thermal_voltage(device.T)
    Rs, Rsh = device.Rs, device.Rsh

    Jsc = diode_current(0.0, J_ph, J0, Vt_n, Rs, Rsh)

    # 開路電壓：J(V) = 0 的根。理想二極體的 Voc 是上限（Rsh 只會讓它更低），用來當搜尋區間
    Voc_ideal = Vt_n * np.log(J_ph / J0 + 1.0)
    Voc = brentq(lambda v: diode_current(v, J_ph, J0, Vt_n, Rs, Rsh), 0.0, Voc_ideal + 1e-6, xtol=1e-10)

    # 最大功率點：在 [0, Voc] 內最大化 P = V·J
    res = minimize_scalar(
        lambda v: -v * diode_current(v, J_ph, J0, Vt_n, Rs, Rsh),
        bounds=(0.0, Voc),
        method="bounded",
        options={"xatol": 1e-7},
    )
    Vmp = res.x
    Jmp = diode_current(Vmp, J_ph, J0, Vt_n, Rs, Rsh)
    Pmax = Vmp * Jmp

    V = np.linspace(0.0, Voc, n_points)
    J = diode_current(V, J_ph, J0, Vt_n, Rs, Rsh)
    FF = Pmax / (Jsc * Voc)
    return IVResult(V, J, Jsc, Voc, Vmp, Jmp, Pmax, FF, Pmax / P_in)


# ============================================================================
# 第 5 部分：SolarCell（串起光學與電學）
# ============================================================================
# cell.py — 把「光學」與「電學」串起來的 SolarCell 類別
#
# 光 → 抗反射膜（TMM 算出 T(λ)）→ 進入矽 → 被吸收的比例 A_Si(λ) → 光電流 J_ph → I–V → 效率
#
# 光電流：
#     J_ph = q ∫ Φ(λ) · T(λ) · A_Si(λ) · IQE(λ) dλ
# 其中 Φ 為太陽光子通量，本程式假設 IQE = 1（被吸收的光子都產生並收集到載子）。
#
# 矽內部吸收 A_Si 兩種模型：
# * single_pass：光只穿過晶圓一次，A = 1 − exp(−α W / cos θ_Si)
# * lambertian ：背面理想粗化散射（Lambertian 光捕捉），
#                 A = (1 − e^{−4αW}) / (1 − (1 − 1/n²) e^{−4αW})   （Green 2002 近似式）

WL_DEFAULT = np.arange(300.0, 1201.0, 5.0)  # 計算用波長網格 (nm)


def silicon_absorptance(wl_nm, W_cm, model="lambertian", angle_si_deg=0.0):
    """矽晶圓對「已進入矽內的光」的吸收比例。"""
    alpha = SILICON.alpha(wl_nm)  # 1/cm
    if model == "single_pass":
        return 1.0 - np.exp(-alpha * W_cm / np.cos(np.deg2rad(angle_si_deg)))
    if model == "lambertian":
        n = SILICON.n(wl_nm)
        e = np.exp(-4.0 * alpha * W_cm)
        return (1.0 - e) / (1.0 - (1.0 - 1.0 / n**2) * e)
    raise ValueError("model must be 'single_pass' or 'lambertian'")


@dataclass
class SolarCell:
    stack: Stack = field(default_factory=Stack)
    device: PNJunction = field(default_factory=PNJunction)
    spectrum: Spectrum = field(default_factory=default_spectrum)
    light_trapping: str = "lambertian"
    angle_deg: float = 0.0
    wl: np.ndarray = field(default_factory=lambda: WL_DEFAULT.copy())

    # ---- 光學 ----
    def optical(self):
        """回傳 dict：T（進入矽）、R（反射）、A（矽吸收，相對入射光）。"""
        T = transmittance(self.stack, self.wl, self.angle_deg)
        n0 = self.stack.n_ambient
        sin_si = n0 * np.sin(np.deg2rad(self.angle_deg)) / SILICON.n(self.wl)
        angle_si = np.rad2deg(np.arcsin(np.clip(sin_si, -1, 1)))
        A_si = silicon_absorptance(self.wl, self.device.W_base, self.light_trapping, angle_si)
        return {"wl": self.wl, "T": T, "R": 1.0 - T, "A": T * A_si}

    def photocurrent(self):
        """光電流密度 J_ph (A/cm²)。

        斜向入射時，單位電池面積接收到的光通量乘上 cos θ（光斑變大、能量密度變小）。
        """
        A = self.optical()["A"]
        flux = self.spectrum.photon_flux(self.wl)  # photons / (m² s nm)
        J = Q * np.trapezoid(flux * A, self.wl) * np.cos(np.deg2rad(self.angle_deg))  # A/m²
        return J * 1e-4  # A/m² -> A/cm²

    # ---- 電學 ----
    def iv(self, n_points=200) -> IVResult:
        P_in = self.spectrum.total_power * 1e-4  # W/m² -> W/cm²（以正入射功率為基準）
        return solve_iv(self.photocurrent(), self.device, P_in=P_in, n_points=n_points)

    def efficiency(self):
        return self.iv(n_points=2).efficiency


# ============================================================================
# 第 6 部分：薄膜顏色
# ============================================================================
# color.py — 把反射光譜轉成人眼看到的顏色（sRGB）
#
# 步驟：
# 1. 反射光 = 照明光源 S(λ) × 反射率 R(λ)
# 2. 與 CIE 1931 配色函數 x̄, ȳ, z̄ 積分得到三刺激值 XYZ
# 3. XYZ → 線性 sRGB（3×3 矩陣）→ gamma 校正 → 0–255
#
# CIE 配色函數使用 Wyman, Sloan & Shirley (2013) 的多段高斯解析近似，免去查表。
# 照明光源以 6504 K 黑體近似 D65 日光。

def _g(x, mu, s1, s2):
    s = np.where(x < mu, s1, s2)
    return np.exp(-0.5 * ((x - mu) / s) ** 2)


def cie_cmf(wl_nm):
    """CIE 1931 2° 配色函數 (x̄, ȳ, z̄) 的解析近似。"""
    x = np.asarray(wl_nm, dtype=float)
    xb = 1.056 * _g(x, 599.8, 37.9, 31.0) + 0.362 * _g(x, 442.0, 16.0, 26.7) - 0.065 * _g(x, 501.1, 20.4, 26.2)
    yb = 0.821 * _g(x, 568.8, 46.9, 40.5) + 0.286 * _g(x, 530.9, 16.3, 31.1)
    zb = 1.217 * _g(x, 437.0, 11.8, 36.0) + 0.681 * _g(x, 459.0, 26.0, 13.8)
    return xb, yb, zb


_XYZ_TO_RGB = np.array(
    [[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]]
)


def _gamma(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def reflectance_to_rgb(wl_nm, R, exposure=1.0):
    """反射光譜 → sRGB（0–1 的三元組）。

    exposure > 1 會整體提亮：太陽能電池反射率很低、看起來很暗，提亮後較容易比較色調。
    """
    wl = np.arange(380.0, 781.0, 5.0)
    Rv = np.interp(wl, wl_nm, R)
    S = planck_spectral_irradiance(wl, 6504.0)
    xb, yb, zb = cie_cmf(wl)
    k = 1.0 / np.trapezoid(S * yb, wl)  # 讓完美反射體 Y = 1
    XYZ = k * np.array([np.trapezoid(S * Rv * c, wl) for c in (xb, yb, zb)])
    XYZ_white = k * np.array([np.trapezoid(S * c, wl) for c in (xb, yb, zb)])
    # 白平衡：讓完美反射體顯示成純白 (1,1,1)，修正黑體與真正 D65 的微小色偏
    rgb_lin = (_XYZ_TO_RGB @ (XYZ * exposure)) / (_XYZ_TO_RGB @ XYZ_white)
    return tuple(float(v) for v in _gamma(rgb_lin))


def rgb_to_hex(rgb):
    return "#" + "".join(f"{int(round(255 * c)):02x}" for c in rgb)


# ============================================================================
# 第 7 部分：最佳化與 Monte Carlo
# ============================================================================
# optimize.py — 抗反射膜最佳化與製程容忍度分析
#
# * optimize_thicknesses：固定材料組合，用差分進化法（Differential Evolution）找各層最佳厚度
# * search_designs     ：列舉材料組合（排列）× 每組做厚度最佳化，找出全域最佳設計
# * landscape          ：雙層膜「厚度1 × 厚度2」的光電流地形圖（二維參數掃描）
# * monte_carlo        ：膜厚有製程誤差時，效率的統計分布（Monte Carlo）
#
# 最佳化目標是光電流 J_ph：元件參數固定時，效率隨 J_ph 單調增加，
# 而 J_ph 只需一次積分、比完整解 I–V 快很多。找到最佳解後再算完整的效率。

def _cell_with(cell: SolarCell, names, thicknesses) -> SolarCell:
    return replace(cell, stack=Stack.from_spec(names, thicknesses, cell.stack.n_ambient))


@dataclass
class Design:
    names: tuple
    thicknesses: tuple
    J_ph: float  # A/cm²
    efficiency: float = float("nan")

    def label(self):
        if not self.names:
            return "bare Si"
        return " / ".join(f"{n} {d:.0f} nm" for n, d in zip(self.names, self.thicknesses))


def optimize_thicknesses(cell: SolarCell, names: Sequence[str], d_max=250.0, seed=0, maxiter=60) -> Design:
    """固定材料（由上到下 names），以差分進化法最大化 J_ph。"""
    names = tuple(names)
    if not names:
        return Design((), (), cell.photocurrent())

    def objective(d):
        return -_cell_with(cell, names, d).photocurrent()

    res = differential_evolution(
        objective,
        bounds=[(0.0, d_max)] * len(names),
        seed=seed,
        maxiter=maxiter,
        popsize=12,
        tol=1e-7,
        polish=True,
    )
    return Design(names, tuple(float(x) for x in res.x), -float(res.fun))


def search_designs(cell: SolarCell, max_layers=2, materials: Sequence[str] | None = None, **kw) -> List[Design]:
    """列舉 1…max_layers 層的所有材料排列，逐一最佳化厚度，回傳依效率排序的結果。"""
    materials = list(materials or COATINGS.keys())
    designs = [Design((), (), cell.photocurrent())]
    for m in range(1, max_layers + 1):
        for combo in itertools.permutations(materials, m):
            designs.append(optimize_thicknesses(cell, combo, **kw))
    # 最佳化有時會把某層厚度壓到 ≈ 0（代表「這層不要比較好」）：移除 < 1 nm 的層，並去除重複設計
    unique = {}
    for d in designs:
        keep = [(n, t) for n, t in zip(d.names, d.thicknesses) if t >= 1.0]
        names = tuple(n for n, _ in keep)
        thick = tuple(t for _, t in keep)
        if names not in unique or unique[names].J_ph < d.J_ph:
            unique[names] = Design(names, thick, d.J_ph)
    designs = list(unique.values())
    for d in designs:
        d.efficiency = _cell_with(cell, d.names, d.thicknesses).efficiency()
    return sorted(designs, key=lambda d: d.efficiency, reverse=True)


def landscape(cell: SolarCell, names: Sequence[str], d1, d2):
    """雙層膜的 J_ph(d1, d2) 地形圖。回傳 shape = (len(d2), len(d1)) 的陣列 (A/cm²)。"""
    Z = np.empty((len(d2), len(d1)))
    for i, b in enumerate(d2):
        for j, a in enumerate(d1):
            Z[i, j] = _cell_with(cell, names, (a, b)).photocurrent()
    return Z


def monte_carlo(cell: SolarCell, sigma_nm=5.0, n_samples=500, seed=1):
    """每一層膜厚加上常態分布誤差 N(0, σ²)，回傳效率陣列（0–1）。"""
    rng = np.random.default_rng(seed)
    names = [l.material.name for l in cell.stack.layers]
    d0 = np.array([l.thickness_nm for l in cell.stack.layers])
    eff = np.empty(n_samples)
    for i in range(n_samples):
        d = np.clip(d0 + rng.normal(0.0, sigma_nm, size=d0.shape), 0.0, None)
        eff[i] = _cell_with(cell, names, d).efficiency()
    return eff


# ============================================================================
# 第 8 部分：圖表樣式
# ============================================================================
# plotting.py — 統一的 Matplotlib 圖表樣式（中文字型、顏色、格線）。

# 類別色（固定順序，色盲友善）
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SEQ_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "blue_seq", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)


def apply_style():
    mpl.rcParams.update(
        {
            # 依序嘗試：Linux (Noto)、Windows (微軟正黑體)、macOS (蘋方)
            "font.sans-serif": ["Noto Sans CJK TC", "Microsoft JhengHei", "PingFang TC", "Heiti TC", "DejaVu Sans"],
            "font.family": "sans-serif",
            "axes.unicode_minus": False,
            "font.size": 11,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK2,
            "axes.titlecolor": INK,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "lines.linewidth": 2.0,
            "legend.frameon": False,
            "legend.labelcolor": INK2,
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def label_line_end(ax, x, y, text, color=INK2, dx=6, dy=0):
    """在線條末端加上直接標籤（文字用中性墨色，不用系列色）。"""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center", fontsize=10, color=color)


# ============================================================================
# 第 9 部分：一鍵產生所有分析圖表（python solarforge.py demo）
# ============================================================================
# demo.py — 一鍵產生所有分析結果與圖表
#
# 執行：python demo.py
# 輸出：docs/figures/*.png 與 docs/results.md（約需 30 秒）

def run_demo():
    """產生 docs/figures/*.png 與 docs/results.md。"""
    matplotlib.use("Agg")
    OUT = HERE / "docs" / "figures"
    OUT.mkdir(parents=True, exist_ok=True)
    apply_style()
    lines = []  # 寫進 results.md 的內容


    def log(s=""):
        print(s)
        lines.append(s)


    def save(fig, name):
        fig.savefig(OUT / name)
        plt.close(fig)
        print(f"  -> docs/figures/{name}")


    spectrum = default_spectrum()
    wl = np.arange(300.0, 1201.0, 2.0)
    base = SolarCell()

    log("# SolarForge 執行結果\n")
    log(f"光譜：{spectrum.name}")
    log(f"矽可利用光子的理論最大電流（λ < 1107 nm）：{max_photocurrent(spectrum):.2f} mA/cm²\n")

    # ------------------------------------------------------------------ 1. 設計搜尋
    log("## 1. 抗反射膜設計搜尋（入射介質：空氣，最多 2 層）\n")
    designs = search_designs(base, max_layers=2)
    log("| 排名 | 設計（由上到下） | Jph (mA/cm²) | 效率 η (%) |")
    log("| --- | --- | --- | --- |")
    for i, d in enumerate(designs[:8], 1):
        log(f"| {i} | {d.label()} | {d.J_ph*1e3:.2f} | {d.efficiency*100:.2f} |")
    bare = next(d for d in designs if not d.names)
    log(f"| — | bare Si（無鍍膜） | {bare.J_ph*1e3:.2f} | {bare.efficiency*100:.2f} |\n")
    best = designs[0]

    single = [d for d in designs if len(d.names) == 1]
    log("單層膜各材料的最佳厚度，與四分之一波長公式 d = λ0/(4n) 比較（λ0 = 600 nm）：\n")
    log("| 材料 | 最佳化厚度 (nm) | λ0/4n (nm) | 效率 η (%) |")
    log("| --- | --- | --- | --- |")
    for d in sorted(single, key=lambda d: -d.efficiency):
        n600 = COATINGS[d.names[0]].N(np.array([600.0])).real[0]
        log(f"| {d.names[0]} | {d.thicknesses[0]:.1f} | {quarter_wave(n600):.1f} | {d.efficiency*100:.2f} |")
    log()

    # 封裝在玻璃下的情況
    glass_cell = SolarCell(stack=Stack(n_ambient=1.5))
    glass_designs = search_designs(glass_cell, max_layers=2)
    log("## 2. 封裝在玻璃／EVA 下（n0 = 1.5）的最佳設計\n")
    log("| 排名 | 設計 | 效率 η (%) |")
    log("| --- | --- | --- |")
    for i, d in enumerate(glass_designs[:4], 1):
        log(f"| {i} | {d.label()} | {d.efficiency*100:.2f} |")
    log("\n在玻璃下，MgF2、SiO2 這類低折射率材料的折射率和玻璃太接近，幾乎失去作用，最佳設計因此改變。\n")


    def cell_of(d, **kw):
        return SolarCell(stack=Stack.from_spec(d.names, d.thicknesses), **kw)


    sin_d = max((d for d in single if d.names == ("Si3N4",)), key=lambda d: d.efficiency)
    cases = [
        ("無鍍膜", Stack()),
        ("SiO2 單層", Stack.from_spec(["SiO2"], [quarter_wave(1.458)])),
        (f"Si3N4 單層 {sin_d.thicknesses[0]:.0f} nm", Stack.from_spec(sin_d.names, sin_d.thicknesses)),
        ("最佳雙層", Stack.from_spec(best.names, best.thicknesses)),
    ]

    # ------------------------------------------------------------------ 圖 1：反射光譜
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for (name, st), col in zip(cases, [SERIES[0], SERIES[3], SERIES[2], SERIES[1]]):  # 最佳設計固定用橘色
        R = reflectance(st, wl) * 100
        ax.plot(wl, R, color=col, label=name)
    ax.set_xlabel("波長 (nm)")
    ax.set_ylabel("反射率 (%)")
    ax.set_xlim(300, 1200)
    ax.set_ylim(0, 70)
    ax.set_title("抗反射膜讓矽表面的反射率從三成以上降到幾 %")
    ax.legend(loc="upper right")
    save(fig, "fig1_reflectance.png")

    # ------------------------------------------------------------------ 圖 2：I–V 與 P–V
    log("## 3. 電性比較\n")
    log("| 情況 | Jsc (mA/cm²) | Voc (mV) | FF (%) | η (%) |")
    log("| --- | --- | --- | --- | --- |")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    for (name, st), col in zip([cases[0], cases[3]], [SERIES[0], SERIES[1]]):
        r = SolarCell(stack=st).iv()
        log(f"| {name} | {r.Jsc*1e3:.2f} | {r.Voc*1e3:.1f} | {r.FF*100:.2f} | {r.efficiency*100:.2f} |")
        a1.plot(r.V, r.J * 1e3, color=col, label=name)
        a1.plot(r.Vmp, r.Jmp * 1e3, "o", color=col, ms=8, mec="white", mew=2)
        a2.plot(r.V, r.V * r.J * 1e3, color=col, label=name)
        a2.plot(r.Vmp, r.Pmax * 1e3, "o", color=col, ms=8, mec="white", mew=2)
        label_line_end(a2, r.Vmp, r.Pmax * 1e3, f"η = {r.efficiency*100:.1f}%", dx=-40, dy=12)
    a1.set(xlabel="電壓 V (V)", ylabel="電流密度 J (mA/cm²)", ylim=(0, 42), xlim=(0, 0.7))
    a1.set_title("I–V 曲線（圓點＝最大功率點）")
    a1.legend(loc="lower left")
    a2.set(xlabel="電壓 V (V)", ylabel="輸出功率 P (mW/cm²)", ylim=(0, 24), xlim=(0, 0.7))
    a2.set_title("P–V 曲線")
    fig.tight_layout()
    save(fig, "fig2_iv_curve.png")
    log()

    # ------------------------------------------------------------------ 圖 3：雙層膜地形圖
    top, bottom = best.names
    d1 = np.linspace(0, 180, 61)
    d2 = np.linspace(0, 120, 41)
    Z = landscape(base, best.names, d1, d2) * 1e3
    fig, ax = plt.subplots(figsize=(7, 5))
    cs = ax.contourf(d1, d2, Z, levels=16, cmap=SEQ_CMAP)
    ax.contour(d1, d2, Z, levels=16, colors="white", linewidths=0.4, alpha=0.6)
    ax.plot(best.thicknesses[0], best.thicknesses[1], marker="*", ms=16, color=SERIES[1], mec="white", mew=1.5)
    ax.annotate(f"最佳點 ({best.thicknesses[0]:.0f}, {best.thicknesses[1]:.0f}) nm\nJph = {best.J_ph*1e3:.2f} mA/cm²",
                best.thicknesses, xytext=(12, 12), textcoords="offset points", color=INK, fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))
    ax.set_xlabel(f"上層 {top} 厚度 (nm)")
    ax.set_ylabel(f"下層 {bottom} 厚度 (nm)")
    ax.set_title(f"{top}/{bottom} 雙層膜的光電流地形圖")
    ax.grid(False)
    cb = fig.colorbar(cs, ax=ax)
    cb.set_label("光電流 Jph (mA/cm²)", color=INK2)
    save(fig, "fig3_landscape.png")

    # ------------------------------------------------------------------ 圖 4：各設計效率排名
    show = designs[:10] + [bare]
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(show))[::-1]
    eff = [d.efficiency * 100 for d in show]
    ax.barh(y, eff, height=0.62, color=[SERIES[0]] * (len(show) - 1) + ["#c2c2c2"])
    for yi, e in zip(y, eff):
        ax.text(e + 0.15, yi, f"{e:.2f}%", va="center", fontsize=9, color=INK2)
    ax.set_yticks(y, [d.label() for d in show], fontsize=9)
    ax.set_xlim(0, max(eff) + 2.5)
    ax.set_xlabel("轉換效率 η (%)")
    ax.set_title("自動搜尋：前 10 名設計 vs. 無鍍膜")
    ax.grid(axis="y", visible=False)
    save(fig, "fig4_design_ranking.png")

    # ------------------------------------------------------------------ 圖 5：Monte Carlo
    log("## 4. 製程容忍度（Monte Carlo，每層膜厚加常態誤差）\n")
    log("| 膜厚誤差 σ | 平均效率 (%) | 標準差 (%) | 最差 5% 效率 (%) |")
    log("| --- | --- | --- | --- |")
    best_cell = cell_of(best)
    fig, ax = plt.subplots(figsize=(8, 4.3))
    sigmas = [2.0, 5.0, 10.0]
    samples = {sg: monte_carlo(best_cell, sigma_nm=sg, n_samples=600) * 100 for sg in sigmas}
    allv = np.concatenate(list(samples.values()))
    bins = np.linspace(np.percentile(allv, 1), best.efficiency * 100 + 0.02, 36)
    for sigma, col in zip(sigmas, SERIES):
        e = samples[sigma]
        log(f"| σ = {sigma:.0f} nm | {e.mean():.2f} | {e.std():.3f} | {np.percentile(e, 5):.2f} |")
        ax.hist(np.clip(e, bins[0], None), bins=bins, histtype="step", lw=2, color=col, label=f"σ = {sigma:.0f} nm")
    ax.axvline(best.efficiency * 100, color=INK2, lw=1, ls="--")
    ax.text(best.efficiency * 100, ax.get_ylim()[1] * 0.95, "設計值 ", color=INK2, fontsize=9, va="top", ha="right")
    ax.set_xlabel("轉換效率 η (%)")
    ax.set_ylabel("樣本數（共 600 片）")
    ax.set_title(f"膜厚誤差下的效率分布：{best.label()}")
    ax.legend(loc="upper left")
    save(fig, "fig5_monte_carlo.png")
    log()

    # ------------------------------------------------------------------ 圖 6：溫度
    log("## 5. 溫度效應（最佳設計）\n")
    T_C = np.arange(0, 81, 5)
    res = [cell_of(best, device=PNJunction(T=273.15 + t)).iv(n_points=2) for t in T_C]
    Voc = np.array([r.Voc for r in res]) * 1e3
    eta = np.array([r.efficiency for r in res]) * 100
    dV = np.polyfit(T_C, Voc, 1)[0]
    deta = np.polyfit(T_C, eta, 1)[0]
    log(f"Voc 溫度係數 ≈ {dV:.2f} mV/°C；效率每升高 1 °C 下降 {abs(deta):.3f} 個百分點（相對值 {deta/eta[T_C==25][0]*100:.2f} %/°C）\n")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.plot(T_C, Voc, color=SERIES[0], marker="o", ms=5)
    a1.set(xlabel="電池溫度 (°C)", ylabel="Voc (mV)")
    a1.set_title(f"開路電壓：{dV:.2f} mV/°C")
    a2.plot(T_C, eta, color=SERIES[0], marker="o", ms=5)
    a2.set(xlabel="電池溫度 (°C)", ylabel="效率 η (%)")
    a2.set_title(f"效率：每 °C 下降 {abs(deta):.3f} 個百分點")
    fig.tight_layout()
    save(fig, "fig6_temperature.png")

    # ------------------------------------------------------------------ 圖 7：薄膜顏色
    thick = np.arange(0, 201, 5)
    fig, ax = plt.subplots(figsize=(9, 2.2))
    for t in thick:
        st = Stack.from_spec(["Si3N4"], [t]) if t > 0 else Stack()
        rgb = reflectance_to_rgb(wl, reflectance(st, wl), exposure=2.5)
        ax.add_patch(plt.Rectangle((t - 2.5, 0), 5, 1, color=rgb))
    ax.set_xlim(-2.5, 202.5)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.grid(False)
    ax.axvline(sin_d.thicknesses[0], color="white", lw=1.5)
    ax.text(sin_d.thicknesses[0] + 3, 0.5, f"最佳 {sin_d.thicknesses[0]:.0f} nm：深藍色", color=INK, va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none"))
    ax.set_xlabel("Si3N4 膜厚 (nm)")
    ax.set_title("模擬的薄膜顏色：為什麼太陽能板是深藍色（亮度提高 2.5 倍以便觀察）")
    save(fig, "fig7_film_color.png")

    # ------------------------------------------------------------------ 圖 8：入射角
    log("## 6. 入射角效應\n")
    angles = np.arange(0, 81, 5)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (name, st), col in zip([cases[0], cases[2], cases[3]], [SERIES[0], SERIES[2], SERIES[1]]):
        J = np.array([SolarCell(stack=st, angle_deg=a).photocurrent() for a in angles]) * 1e3
        J_cos = J[0] * np.cos(np.deg2rad(angles))
        ax.plot(angles, J / J_cos * 100, color=col, label=name)
        log(f"- {name}：60° 入射時，Jph 為「只考慮 cos θ 投影」預期值的 {J[12]/J_cos[12]*100:.1f}%")
    ax.set_xlabel("入射角 θ (°)")
    ax.set_ylabel("相對 cos θ 預期的光電流 (%)")
    ax.set_title("斜射時反射增加：光電流相對 cos θ 預期的比例")
    ax.legend(loc="lower left")
    save(fig, "fig8_angle.png")
    log()

    (HERE / "docs" / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("完成！結果已寫入 docs/results.md")


# ============================================================================
# 第 10 部分：Streamlit 互動介面（streamlit run solarforge.py）
# ============================================================================
# app.py — SolarForge 互動介面（Streamlit）
#
# 執行：streamlit run app.py
# 瀏覽器會自動打開 http://localhost:8501

def run_app():
    """Streamlit 互動介面。"""
    import streamlit as st

    apply_style()
    st.set_page_config(page_title="SolarForge 太陽能電池設計師", page_icon="☀️", layout="wide")
    st.title("☀️ SolarForge：太陽能電池設計師")
    st.caption("調整抗反射膜與元件參數，即時看反射光譜、I–V 曲線與轉換效率。")

    WL = np.arange(300.0, 1201.0, 5.0)
    MATERIALS = list(COATINGS.keys())

    # 「套用最佳化結果」：必須在拉桿建立之前改 session_state（Streamlit 的規定）
    if "pending_thickness" in st.session_state:
        for i, t in enumerate(st.session_state.pop("pending_thickness")):
            st.session_state[f"d{i}"] = t

    # ---------------------------------------------------------------- 側邊欄：輸入
    with st.sidebar:
        st.header("① 抗反射膜")
        ambient_name = st.selectbox("入射介質", list(AMBIENTS.keys()))
        n_layers = st.slider("膜層數", 0, 4, 1)
        names, thick = [], []
        for i in range(n_layers):
            c1, c2 = st.columns([1, 1.4])
            default = ["Si3N4", "TiO2", "SiO2", "MgF2"][i]
            m = c1.selectbox(f"第 {i+1} 層", MATERIALS, index=MATERIALS.index(default), key=f"m{i}")
            key = f"d{i}"
            if key not in st.session_state:
                st.session_state[key] = 75.0
            d = c2.slider("厚度 (nm)", 0.0, 250.0, step=1.0, key=key)
            names.append(m)
            thick.append(d)
        st.caption("第 1 層是最上面（最靠近陽光）的一層。")

        st.header("② 光學條件")
        angle = st.slider("入射角 θ (°)", 0, 85, 0)
        trapping = st.radio("矽內部吸收模型", ["lambertian", "single_pass"],
                            format_func=lambda s: {"lambertian": "背面粗化（Lambertian 光捕捉）", "single_pass": "單次通過"}[s])

        st.header("③ pn 接面")
        W_um = st.slider("晶圓厚度 (µm)", 20, 400, 180, step=10)
        NA_exp = st.slider("基極摻雜 log₁₀(N_A / cm⁻³)", 14.0, 18.0, 16.0, step=0.1)
        tau_us = st.select_slider("基極少數載子壽命 (µs)", [1, 3, 10, 30, 100, 300, 1000], value=100)
        T_C = st.slider("電池溫度 (°C)", -10, 90, 25)
        Rs = st.slider("串聯電阻 Rs (Ω·cm²)", 0.0, 3.0, 0.5, step=0.05)
        Rsh_exp = st.slider("並聯電阻 log₁₀(Rsh / Ω·cm²)", 1.0, 6.0, 4.0, step=0.1)


    def build_cell(names_, thick_):
        dev = PNJunction(N_A=10**NA_exp, tau_n=tau_us * 1e-6, W_base=W_um * 1e-4, T=273.15 + T_C,
                         Rs=Rs, Rsh=10**Rsh_exp)
        stack = Stack.from_spec(names_, thick_, AMBIENTS[ambient_name])
        return SolarCell(stack=stack, device=dev, light_trapping=trapping, angle_deg=float(angle), wl=WL)


    cell = build_cell(names, thick)
    bare = build_cell([], [])
    r, r0 = cell.iv(), bare.iv()

    # ---------------------------------------------------------------- 主畫面：指標
    c = st.columns(5)
    c[0].metric("轉換效率 η", f"{r.efficiency*100:.2f} %", f"{(r.efficiency-r0.efficiency)*100:+.2f}（相對無鍍膜）")
    c[1].metric("短路電流 Jsc", f"{r.Jsc*1e3:.2f} mA/cm²")
    c[2].metric("開路電壓 Voc", f"{r.Voc*1e3:.1f} mV")
    c[3].metric("填充因子 FF", f"{r.FF*100:.1f} %")
    rgb = reflectance_to_rgb(WL, reflectance(cell.stack, WL), exposure=2.5)
    c[4].markdown(f"**薄膜顏色**<div style='height:46px;border-radius:8px;background:{rgb_to_hex(rgb)};'></div>",
                  unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        opt = bare.optical()
        ax.plot(WL, opt["R"] * 100, color=SERIES[0], label="無鍍膜")
        ax.plot(WL, cell.optical()["R"] * 100, color=SERIES[1], label=str(cell.stack))
        ax.set(xlabel="波長 (nm)", ylabel="反射率 (%)", xlim=(300, 1200), ylim=(0, 70))
        ax.set_title("反射光譜")
        ax.legend(loc="upper right", fontsize=9)
        st.pyplot(fig)
    with right:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.plot(r0.V, r0.J * 1e3, color=SERIES[0], label="無鍍膜")
        ax.plot(r.V, r.J * 1e3, color=SERIES[1], label="目前設計")
        ax.plot(r.Vmp, r.Jmp * 1e3, "o", color=SERIES[1], ms=8, mec="white", mew=2)
        ax.set(xlabel="電壓 (V)", ylabel="電流密度 (mA/cm²)", ylim=(0, 45), xlim=(0, max(r.Voc, r0.Voc) * 1.05))
        ax.set_title("I–V 曲線（圓點＝最大功率點）")
        ax.legend(loc="lower left", fontsize=9)
        st.pyplot(fig)

    # ---------------------------------------------------------------- 最佳化與 Monte Carlo
    st.divider()
    a, b = st.columns(2)
    with a:
        st.subheader("🔍 自動最佳化膜厚")
        st.caption("固定目前選的材料，用差分進化法找出效率最高的各層厚度。")
        if st.button("開始最佳化", disabled=n_layers == 0):
            with st.spinner("最佳化中…"):
                d = optimize_thicknesses(cell, names)
            eff = build_cell(names, d.thicknesses).efficiency()
            st.session_state["last_opt"] = (d.label(), eff, [round(float(t)) for t in d.thicknesses])
        if "last_opt" in st.session_state:
            label, eff, ts = st.session_state["last_opt"]
            st.success(f"最佳設計：{label} → η = {eff*100:.2f} %")
            if st.button("套用到側邊欄"):
                st.session_state["pending_thickness"] = ts
                del st.session_state["last_opt"]
                st.rerun()
    with b:
        st.subheader("🎲 製程誤差 Monte Carlo")
        sigma = st.slider("膜厚誤差 σ (nm)", 1.0, 20.0, 5.0)
        if st.button("模擬 300 片晶圓", disabled=n_layers == 0):
            with st.spinner("模擬中…"):
                e = monte_carlo(cell, sigma_nm=sigma, n_samples=300) * 100
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.hist(e, bins=30, color=SERIES[0], edgecolor="white", linewidth=1)
            ax.axvline(r.efficiency * 100, color=INK2, ls="--", lw=1)
            ax.set(xlabel="效率 (%)", ylabel="晶圓數")
            st.pyplot(fig)
            st.write(f"平均 {e.mean():.2f} %，最差 5 % 的晶圓低於 {np.percentile(e, 5):.2f} %")


# ============================================================================
# 第 11 部分：物理正確性測試（python solarforge.py test）
# ============================================================================
# 物理正確性驗證：把數值結果和「有解析解的情況」比對。
# 執行：python -m pytest -v

WL_TEST = np.arange(300.0, 1201.0, 10.0)


class LosslessSubstrate:
    """n = 4、不吸收的假想基板，用來對照解析公式。"""

    def N(self, wl):
        return np.full_like(np.asarray(wl, float), 4.0) + 0j


# ---------------- 光學 ----------------

def test_bare_interface_matches_fresnel():
    """沒有膜層時，正入射反射率 = ((n0 − N)/(n0 + N))²（Fresnel 公式）。"""
    R = reflectance(Stack(), WL_TEST)
    N = SILICON.N(WL_TEST)
    R_fresnel = np.abs((1 - N) / (1 + N)) ** 2
    assert np.allclose(R, R_fresnel, atol=1e-12)


def test_ideal_quarter_wave_gives_zero_reflection():
    """n = √(n0·ns)、d = λ0/4n 的單層膜，在 λ0 反射率應為 0。"""
    sub = LosslessSubstrate()
    n_film = ideal_single_layer_index(1.0, 4.0)  # = 2
    film = Material("ideal", constant(n_film))
    stack = Stack([Layer(film, quarter_wave(n_film, 600.0))])
    R = reflectance(stack, np.array([600.0]), substrate=sub)
    assert R[0] < 1e-12


def test_quarter_wave_analytic_formula():
    """非理想折射率的四分之一波長膜：R = ((n0·ns − n²)/(n0·ns + n²))²。"""
    sub = LosslessSubstrate()
    n_film = 1.45
    film = Material("f", constant(n_film))
    stack = Stack([Layer(film, quarter_wave(n_film, 550.0))])
    R = reflectance(stack, np.array([550.0]), substrate=sub)[0]
    R_analytic = ((1 * 4 - n_film**2) / (1 * 4 + n_film**2)) ** 2
    assert R == pytest.approx(R_analytic, rel=1e-10)


def test_half_wave_layer_is_absentee():
    """二分之一波長膜在設計波長是「隱形層」：反射率和沒有膜一樣。"""
    sub = LosslessSubstrate()
    film = Material("f", constant(2.3))
    stack = Stack([Layer(film, 600.0 / (2 * 2.3))])
    R = reflectance(stack, np.array([600.0]), substrate=sub)[0]
    assert R == pytest.approx(((1 - 4) / (1 + 4)) ** 2, rel=1e-10)


def test_energy_conservation_lossless():
    """膜層與基板都不吸收時，R + T = 1（能量守恆），s、p 偏振 × 0°/30°/60° 都檢查。"""
    stack = Stack.from_spec(["MgF2", "TiO2", "SiO2"], [100, 60, 30])
    for angle in (0.0, 30.0, 60.0):
        for pol in ("s", "p"):
            R, T = rt_coefficients(stack, WL_TEST, angle, pol, substrate=LosslessSubstrate())
            assert np.allclose(R + T, 1.0, atol=1e-12)


def test_brewster_angle_p_polarization():
    """在 Brewster 角 θB = atan(ns/n0)，p 偏振反射率為 0。"""
    sub = LosslessSubstrate()
    theta_b = np.degrees(np.arctan(4.0))
    R = reflectance(Stack(), np.array([600.0]), theta_b, pol="p", substrate=sub)[0]
    assert R < 1e-20


def test_arc_reduces_reflection_on_silicon():
    """75 nm 氮化矽應把 400–1000 nm 的平均反射率從 30% 以上降到 10% 以下。"""
    band = (WL_TEST >= 400) & (WL_TEST <= 1000)
    R_bare = reflectance(Stack(), WL_TEST)[band].mean()
    R_arc = reflectance(Stack.from_spec(["Si3N4"], [75]), WL_TEST)[band].mean()
    assert R_bare > 0.30 and R_arc < 0.10


def test_transmittance_is_one_minus_r_with_absorbing_substrate():
    """膜層不吸收時，進入矽的能量 = 1 − R（矽本身吸收不影響這個關係）。"""
    stack = Stack.from_spec(["SiO2", "Si3N4"], [90, 60])
    assert np.allclose(transmittance(stack, WL_TEST) + reflectance(stack, WL_TEST), 1.0, atol=1e-10)


# ---------------- 材料 ----------------

def test_material_indices_reasonable():
    n = {k: m.N(np.array([600.0])).real[0] for k, m in COATINGS.items()}
    assert 1.37 < n["MgF2"] < 1.39
    assert 1.45 < n["SiO2"] < 1.47
    assert 1.95 < n["Si3N4"] < 2.10
    assert n["MgF2"] < n["SiO2"] < n["Al2O3"] < n["Si3N4"] < n["TiO2"]


def test_silicon_table_values():
    assert SILICON.n(600.0) == pytest.approx(3.939)
    assert SILICON.alpha(800.0) == pytest.approx(850.0)
    # k = αλ/4π
    assert SILICON.k(600.0) == pytest.approx(4.14e3 * 600e-7 / (4 * np.pi))


# ---------------- 電學 ----------------

def test_intrinsic_concentration_300K():
    assert 0.8e10 < intrinsic_concentration(300.0) < 1.2e10


def test_ideal_diode_voc_matches_analytic():
    """Rs = 0、Rsh = ∞ 時，Voc = n·V_T·ln(J_ph/J0 + 1)。"""
    dev = PNJunction(Rs=0.0, Rsh=1e30)
    J_ph = 0.035
    r = solve_iv(J_ph, dev)
    Voc_analytic = thermal_voltage(dev.T) * np.log(J_ph / dev.J0() + 1)
    assert r.Voc == pytest.approx(Voc_analytic, abs=1e-6)
    assert r.Jsc == pytest.approx(J_ph, rel=1e-9)


def test_series_resistance_lowers_fill_factor():
    J_ph = 0.035
    ff_low = solve_iv(J_ph, PNJunction(Rs=0.1)).FF
    ff_high = solve_iv(J_ph, PNJunction(Rs=2.0)).FF
    assert ff_high < ff_low


def test_implicit_equation_is_satisfied():
    """解出的 J 代回隱函數，誤差應接近 0。"""
    dev = PNJunction()
    J0, Vt = dev.J0(), thermal_voltage(dev.T)
    for V in [0.0, 0.3, 0.55, 0.62]:
        J = diode_current(V, 0.035, J0, Vt, dev.Rs, dev.Rsh)
        resid = 0.035 - J0 * np.expm1((V + J * dev.Rs) / Vt) - (V + J * dev.Rs) / dev.Rsh - J
        assert abs(resid) < 1e-12


def test_voc_decreases_with_temperature():
    """矽電池 Voc 溫度係數約 −2 mV/K。"""
    v1 = SolarCell(device=PNJunction(T=298.15)).iv().Voc
    v2 = SolarCell(device=PNJunction(T=348.15)).iv().Voc
    slope = (v2 - v1) / 50.0
    assert -2.6e-3 < slope < -1.6e-3


def test_efficiency_in_realistic_range():
    """75 nm 氮化矽 + Lambertian 光捕捉的矽電池，效率應落在 15–25%。"""
    eff = SolarCell(stack=Stack.from_spec(["Si3N4"], [75])).efficiency()
    assert 0.15 < eff < 0.25


# ============================================================================
# 第 12 部分：主程式入口
# ============================================================================


def _running_in_streamlit():
    """判斷是否正被 `streamlit run` 執行。"""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except ImportError:
        return False
    return get_script_run_ctx() is not None


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else "demo"
    if cmd == "demo":
        run_demo()
    elif cmd == "test":
        if pytest is None:
            sys.exit("請先安裝 pytest：pip install pytest")
        sys.exit(pytest.main([__file__, "-v"]))
    else:
        print(__doc__)


if _running_in_streamlit():
    run_app()
elif __name__ == "__main__":
    main()
