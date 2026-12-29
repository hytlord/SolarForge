# ☀️ SolarForge：太陽能電池設計師

> 計算機程式（CHEME1004-02）Term Project
> 以 Python 最佳化矽太陽能電池的**抗反射膜**與 **pn 接面**，從「光照到表面」一路算到「輸出功率」，找出轉換效率最高的設計。

![反射光譜](docs/figures/fig1_reflectance.png)

---

## 目錄

1. [程式功能與目的](#1-程式功能與目的)
2. [主要原理與理論依據](#2-主要原理與理論依據)
3. [安裝與使用方式](#3-安裝與使用方式)
4. [執行成果展示](#4-執行成果展示)
5. [程式架構說明](#5-程式架構說明)
6. [參考資料來源](#6-參考資料來源)

---

## 1. 程式功能與目的

### 要解決的問題

沒有鍍膜的矽晶片表面，會把**三成以上**的入射陽光直接反射掉（本程式算出 400–1000 nm 平均反射率超過 30%）。
太陽能電池的效率取決於兩件事：

1. **光能進來多少**：由表面的抗反射膜決定，屬於**光學**問題。
2. **進來的光有多少能變成電**：由 pn 接面的半導體物理決定，屬於**電學**問題。

這兩件事都沒有簡單的公式可以直接算：多層薄膜的干涉要用矩陣連乘，二極體方程式是隱函數，最佳的膜厚組合也要靠演算法搜尋。
SolarForge 把整條鏈串起來，讓使用者能**設計、比較、最佳化**一顆矽太陽能電池。

### 主要功能

| 功能 | 說明 |
| --- | --- |
| 反射光譜計算 | 1–4 層抗反射膜（MgF2、SiO2、Al2O3、Si3N4、TiO2）在 300–1200 nm 的反射率，可設定斜向入射與空氣／玻璃封裝 |
| 光電流計算 | 結合太陽光譜、矽的吸收係數與光捕捉模型，數值積分算出光電流 Jph |
| 元件電性 | 由摻雜濃度、載子壽命、溫度算出暗飽和電流 J0，數值解出 I–V 曲線、Voc、FF、效率 |
| 自動設計搜尋 | 列舉所有材料組合，每一組用差分進化法找最佳膜厚，排出效率排行榜 |
| 製程容忍度 | Monte Carlo 模擬膜厚誤差下的效率分布 |
| 溫度與入射角分析 | 效率隨電池溫度、陽光角度的變化 |
| 薄膜顏色 | 把反射光譜轉成人眼看到的顏色，解釋太陽能板為什麼是深藍色 |
| 互動介面 | Streamlit 網頁：拉桿調參數，即時更新圖表與效率 |

---

## 2. 主要原理與理論依據

全程式採用的符號與單位：波長 λ（nm）、膜厚 d（nm）、長度 cm、濃度 cm⁻³、電流密度 A/cm²。
複數折射率採 **N = n − ik**（Macleod 薄膜光學慣例），k 為消光係數，k > 0 表示材料會吸收光。

### 2.1 薄膜干涉：轉移矩陣法（TMM）→ `solarforge.py` 第 3 部分

光在每一層薄膜的上下表面都會反射，多道反射光互相干涉。對第 j 層（複數折射率 $N_j$、厚度 $d_j$、層內折射角 $\theta_j$），定義**特徵矩陣**：

$$
M_j=\begin{bmatrix}\cos\delta_j & \dfrac{i\sin\delta_j}{\eta_j}\\[4pt] i\,\eta_j\sin\delta_j & \cos\delta_j\end{bmatrix},\qquad
\delta_j=\frac{2\pi N_j d_j\cos\theta_j}{\lambda}
$$

- $\delta_j$：相位厚度，光穿過這一層累積的相位
- $\eta_j$：光學導納；s 偏振 $\eta_j=N_j\cos\theta_j$，p 偏振 $\eta_j=N_j/\cos\theta_j$
- $\theta_j$ 由 Snell 定律決定：$n_0\sin\theta_0=N_j\sin\theta_j$

整個膜堆就是所有矩陣相乘，再乘上基板（矽）的導納 $\eta_{\text{sub}}$：

$$
\begin{bmatrix}B\\C\end{bmatrix}=\left(\prod_{j=1}^{m}M_j\right)\begin{bmatrix}1\\ \eta_{\text{sub}}\end{bmatrix},\qquad
r=\frac{\eta_0B-C}{\eta_0B+C},\qquad R=|r|^2,\qquad T=\frac{4\,\eta_0\,\mathrm{Re}(\eta_{\text{sub}})}{|\eta_0B+C|^2}
$$

陽光是非偏振光，所以取 $R=(R_s+R_p)/2$。

**四分之一波長膜**（單層膜的解析解，用來驗證程式）：厚度 $d=\lambda_0/(4n)$ 時，上下表面的反射光相差半個波長而互相抵消，反射率為

$$
R(\lambda_0)=\left(\frac{n_0n_s-n^2}{n_0n_s+n^2}\right)^2
$$

當 $n=\sqrt{n_0n_s}$ 時 $R=0$。矽的 $n_s\approx3.9$，所以理想單層膜的折射率約 2.0，正好接近 Si3N4，這就是工業界用氮化矽的原因。

### 2.2 材料色散 → `solarforge.py` 第 2 部分

折射率會隨波長改變（色散），本程式用文獻的 **Sellmeier 方程式**計算鍍膜材料的折射率（λ 以 µm 計）：

$$
n^2(\lambda)-1=\sum_i\frac{B_i\lambda^2}{\lambda^2-C_i^2}
$$

各材料的係數 $B_i$、$C_i$ 與出處列在[參考資料](#6-參考資料來源)。矽則使用 Green (2008) 的實驗數據表：n 用線性內插；吸收係數 α 橫跨 8 個數量級，所以在**對數空間內插**，再換算 $k=\alpha\lambda/(4\pi)$。

### 2.3 矽的吸收與光電流 → `solarforge.py` 第 5 部分

進入矽的光並不會全部被吸收，長波長的光吸收係數很小，可能直接穿過晶圓。設晶圓厚度 $W$：

- **單次通過**：$A_{\text{Si}}=1-e^{-\alpha W/\cos\theta_{\text{Si}}}$
- **Lambertian 光捕捉**（背面粗化，光在晶圓內來回反彈）：
  $$A_{\text{Si}}=\frac{1-e^{-4\alpha W}}{1-\left(1-\dfrac{1}{n^2}\right)e^{-4\alpha W}}$$

光電流就是「每個波長被吸收的光子數」乘上電荷，再對波長積分（假設內部量子效率 IQE = 1）：

$$
J_{ph}=q\int\Phi(\lambda)\,T(\lambda)\,A_{\text{Si}}(\lambda)\,d\lambda,\qquad \Phi(\lambda)=\frac{E(\lambda)\,\lambda}{hc}
$$

- $E(\lambda)$：太陽光譜照度（W·m⁻²·nm⁻¹），$\Phi$：光子通量
- 積分用 `numpy.trapezoid`（梯形法）

### 2.4 pn 接面的暗飽和電流 → `solarforge.py` 第 4 部分

**能隙與本質載子濃度**（Varshni 方程式）：

$$
E_g(T)=1.170-\frac{4.73\times10^{-4}\,T^2}{T+636}\ \text{eV},\qquad n_i=\sqrt{N_cN_v}\,\exp\!\left(-\frac{E_g}{2kT}\right)
$$

**遷移率**（Caughey–Thomas 模型）與擴散長度：

$$
\mu=\mu_{\min}+\frac{\mu_{\max}-\mu_{\min}}{1+(N/N_{\text{ref}})^{\alpha}},\qquad D=\mu\frac{kT}{q},\qquad L=\sqrt{D\tau}
$$

**暗飽和電流密度**（基極 + 射極，含有限厚度與表面復合速度 $S$ 的修正）：

$$
J_0=q\,n_i^2\sum_{\text{基極、射極}}\frac{D}{N\,L}\cdot\frac{\dfrac{SL}{D}\cosh\dfrac{W}{L}+\sinh\dfrac{W}{L}}{\dfrac{SL}{D}\sinh\dfrac{W}{L}+\cosh\dfrac{W}{L}}
$$

溫度升高 → $n_i$ 指數上升 → $J_0$ 變大 → $V_{oc}$ 下降，這就是太陽能板在夏天效率變差的原因。

### 2.5 I–V 曲線：單二極體模型 → `solarforge.py` 第 4 部分

$$
J=J_{ph}-J_0\left[\exp\!\left(\frac{V+JR_s}{n_{id}V_T}\right)-1\right]-\frac{V+JR_s}{R_{sh}},\qquad V_T=\frac{kT}{q}
$$

- $R_s$：串聯電阻，$R_{sh}$：並聯電阻，$n_{id}$：理想因子
- $J$ 同時出現在等號兩邊（**隱函數**），沒有解析解，所以對每個電壓用 **Brent 法**（`scipy.optimize.brentq`）數值求根。

由曲線求出效能指標：

$$
V_{oc}:\ J(V_{oc})=0,\qquad P_{\max}=\max_V\,V\cdot J(V),\qquad FF=\frac{P_{\max}}{J_{sc}V_{oc}},\qquad \eta=\frac{P_{\max}}{P_{in}}
$$

$P_{in}=100$ mW/cm²（標準測試條件 STC）。最大功率點用 `scipy.optimize.minimize_scalar` 有界搜尋。

### 2.6 最佳化與統計 → `solarforge.py` 第 7 部分

- **差分進化法（Differential Evolution）**：一種全域最佳化演算法，一群候選解彼此「突變、交配、選擇」演化。膜厚的效率地形有很多局部極值（見[圖 3](#圖-3雙層膜的光電流地形圖)），一般梯度法容易卡住，所以選用全域方法。目標函數是 $J_{ph}$：元件參數固定時，效率隨 $J_{ph}$ 單調增加，而 $J_{ph}$ 只要一次積分，比完整解 I–V 快很多。
- **Monte Carlo**：每層膜厚加上常態分布誤差 $d_j\to d_j+\mathcal N(0,\sigma^2)$，模擬數百片晶圓，統計效率分布。

### 2.7 薄膜顏色 → `solarforge.py` 第 6 部分

$$
X=\int S(\lambda)R(\lambda)\bar x(\lambda)\,d\lambda,\quad Y=\int S R\,\bar y\,d\lambda,\quad Z=\int S R\,\bar z\,d\lambda
$$

$S$ 為日光光譜，$\bar x,\bar y,\bar z$ 為 CIE 1931 配色函數（Wyman 2013 解析近似），再用 3×3 矩陣與 gamma 校正轉成螢幕的 sRGB。

---

## 3. 安裝與使用方式

### 執行環境

- Python **3.10 以上**（開發時使用 3.13）
- 必要套件：NumPy 2.0 以上（使用 `numpy.trapezoid`）、SciPy、Matplotlib；互動介面另需 Streamlit；測試用 pytest

### 安裝步驟

```bash
git clone https://github.com/<你的帳號>/SolarForge.git
cd SolarForge
pip install -r requirements.txt
```

### 操作方式

| 我想要… | 指令 |
| --- | --- |
| 產生全部分析圖表與結果表 | `python solarforge.py demo` → 輸出到 `docs/figures/` 與 `docs/results.md`（約 10 秒） |
| 打開互動介面 | `streamlit run solarforge.py` → 瀏覽器開啟 http://localhost:8501 |
| 跑物理正確性測試 | `python solarforge.py test` |

**互動介面操作：**

1. 左側欄 ①：選入射介質、膜層數，每一層選材料並拉厚度（第 1 層是最上面那層）
2. 左側欄 ②③：調整入射角、光捕捉模型、晶圓厚度、摻雜、載子壽命、溫度、電阻
3. 上方即時顯示效率、Jsc、Voc、FF 與薄膜顏色，中間是反射光譜與 I–V 曲線
4. 下方按「開始最佳化」自動找最佳膜厚，再按「套用到側邊欄」；或按「模擬 300 片晶圓」看製程誤差的影響

**在自己的程式裡使用：**

```python
from solarforge import SolarCell, Stack, PNJunction

cell = SolarCell(stack=Stack.from_spec(["SiO2", "TiO2"], [99, 68]),
                 device=PNJunction(T=298.15))
print(cell.iv().summary())
# Jsc =  38.50 mA/cm² | Voc =  652.5 mV | FF = 81.04 % | η = 20.36 %
```

### 使用真實的 AM1.5G 光譜（建議）

預設光譜是「5778 K 黑體縮放到 1000 W/m²」的近似（見[限制](#模型假設與限制)）。若要更準確：

1. 到 NREL 下載 ASTM G173-03 參考光譜，存成 CSV
2. 放在 `data/ASTMG173.csv`
3. 重新執行，程式會**自動改用真實光譜**，其他程式碼不必修改

---

## 4. 執行成果展示

以下結果都由 `python solarforge.py demo` 產生（入射介質為空氣、晶圓 180 µm、Lambertian 光捕捉、25 °C）。

### 圖 1：反射光譜

![反射光譜](docs/figures/fig1_reflectance.png)

無鍍膜的矽在 400–1200 nm 反射 30–50%；75 nm 的 Si3N4 在 600 nm 附近幾乎零反射；最佳雙層膜則在 480–1100 nm 的寬波段都壓到 4% 以下。

### 設計搜尋結果（前 5 名）

| 排名 | 設計（由上到下） | Jph (mA/cm²) | 效率 η (%) |
| --- | --- | --- | --- |
| 1 | SiO2 99 nm / TiO2 68 nm | 38.50 | 20.36 |
| 2 | MgF2 106 nm / TiO2 70 nm | 38.46 | 20.34 |
| 3 | Al2O3 67 nm / TiO2 39 nm | 38.11 | 20.15 |
| 4 | MgF2 92 nm / Si3N4 65 nm | 37.83 | 19.99 |
| 5 | SiO2 83 nm / Si3N4 61 nm | 37.68 | 19.92 |
| — | 無鍍膜 | 25.99 | 13.63 |

最佳設計都是「上層低折射率、下層高折射率」，折射率從空氣（1.0）逐步爬升到矽（約 3.9），這和光學文獻中經典的 MgF2/TiO2 雙層抗反射膜一致。

![設計排名](docs/figures/fig4_design_ranking.png)

### 驗證：最佳化結果 vs. 四分之一波長公式

| 材料 | 最佳化厚度 (nm) | λ0/4n，λ0 = 600 nm (nm) |
| --- | --- | --- |
| Si3N4 | 75.3 | 73.4 |
| Al2O3 | 88.4 | 84.9 |
| SiO2 | 108.8 | 102.9 |
| MgF2 | 115.4 | 108.9 |

演算法在完全不知道公式的情況下，找到的厚度和四分之一波長理論只差 2–6%。差異來自：太陽光譜的峰值與矽的量子響應讓「最佳設計波長」略大於 600 nm。

### 圖 2：I–V 與 P–V 曲線

![I-V 曲線](docs/figures/fig2_iv_curve.png)

| 情況 | Jsc (mA/cm²) | Voc (mV) | FF (%) | η (%) |
| --- | --- | --- | --- | --- |
| 無鍍膜 | 25.99 | 642.4 | 81.64 | 13.63 |
| 最佳雙層 | 38.50 | 652.5 | 81.04 | 20.36 |

抗反射膜讓效率**相對提升 49%**。Voc 也稍微上升，因為 $V_{oc}\propto\ln(J_{ph}/J_0)$。

### 圖 3：雙層膜的光電流地形圖

![地形圖](docs/figures/fig3_landscape.png)

### 圖 5：製程容忍度（Monte Carlo，每種 600 片）

![Monte Carlo](docs/figures/fig5_monte_carlo.png)

| 膜厚誤差 σ | 平均效率 (%) | 最差 5% 的效率 (%) |
| --- | --- | --- |
| 2 nm | 20.35 | 20.34 |
| 5 nm | 20.33 | 20.27 |
| 10 nm | 20.25 | 19.98 |

分布向左拖尾：最佳點在地形頂端，往任何方向偏都只會變差。σ = 10 nm 時最差的 5% 掉了約 0.4 個百分點，代表製程至少要把膜厚控制在 ±5 nm 內。

### 圖 6：溫度效應

![溫度](docs/figures/fig6_temperature.png)

Voc 溫度係數 −2.11 mV/°C，效率相對溫度係數 −0.42 %/°C，落在商用矽電池常見的範圍（約 −0.3 ～ −0.5 %/°C）。

### 圖 7：薄膜顏色

![薄膜顏色](docs/figures/fig7_film_color.png)

Si3N4 厚度從 0 增加時，顏色依序是灰 → 褐 → 紫 → **深藍（約 75 nm，最佳效率）** → 淺藍 → 黃。實際的矽晶圓氮化矽顏色也是依這個順序變化，所以看顏色就能大致判斷膜厚。

### 圖 8：入射角效應

![入射角](docs/figures/fig8_angle.png)

有鍍膜時，60° 斜射的光電流只剩「cos θ 投影」預期值的 93–95%，因為抗反射膜是針對正入射設計的。

### 模型假設與限制

- **光譜**：預設黑體近似沒有大氣吸收帶，紅外光比例偏高，矽可用波段的光子反而偏少（理論最大光電流 39.9 mA/cm²），所以效率的**絕對值偏低**；但比較不同設計的**相對好壞**不受影響。放入真實 ASTM G173 光譜即可修正。
- 假設內部量子效率 IQE = 1，忽略正面金屬柵線遮光與膜層本身的吸收（TiO2 在 380 nm 以下會吸收，未納入）。
- 單二極體模型未包含空乏區復合（第二個二極體項）與 Auger 復合。

### 物理正確性測試（`solarforge.py` 第 11 部分，16 項全部通過）

- 無鍍膜反射率 = Fresnel 公式
- 理想四分之一波長膜反射率 = 0；非理想折射率時 = 解析公式
- 二分之一波長膜是「隱形層」
- 不吸收時 R + T = 1（s、p 偏振 × 0°/30°/60°，共 6 種組合）
- Brewster 角時 p 偏振反射率 = 0
- Rs = 0 時 Voc 與解析解 $V_T\ln(J_{ph}/J_0+1)$ 一致
- 解出的 J 代回隱函數，殘差 < 10⁻¹²
- 300 K 時 $n_i\approx10^{10}$ cm⁻³、Voc 溫度係數約 −2 mV/K

---

## 5. 程式架構說明

```
SolarForge/
├── solarforge.py          ← 全部程式（核心計算、產圖、互動介面、測試）
├── README.md              說明文件（本檔）
├── DEVELOPMENT.md         開發歷程
├── AI_USAGE.md            AI 使用紀錄
├── requirements.txt       需要安裝的套件
├── data/                  （選用）放 ASTMG173.csv 等外部數據
└── docs/                  圖表、結果表、AI 對話截圖
```

`solarforge.py` 內部用 `# ====` 分隔線分成 12 個部分，每部分開頭都有說明：

| 部分 | 內容 |
| --- | --- |
| 第 1 部分 | 太陽光譜與物理常數（黑體近似、讀取 ASTM G173） |
| 第 2 部分 | 材料光學常數（Sellmeier 色散、矽的 n、k 表格） |
| 第 3 部分 | 薄膜光學：轉移矩陣法 |
| 第 4 部分 | pn 接面物理與 I–V 求解 |
| 第 5 部分 | `SolarCell`：串起光學與電學 |
| 第 6 部分 | 反射光譜 → sRGB 顏色 |
| 第 7 部分 | 差分進化、設計搜尋、地形圖、Monte Carlo |
| 第 8 部分 | 圖表樣式（中文字型、配色） |
| 第 9 部分 | `run_demo()`：一鍵產生所有圖表與結果表 |
| 第 10 部分 | `run_app()`：Streamlit 互動介面 |
| 第 11 部分 | 物理正確性測試 |
| 第 12 部分 | 主程式入口：依指令執行 demo／test，被 `streamlit run` 執行時開介面 |

### 資料流程

```
材料色散（第 2 部分）─┐
                     ├─► 轉移矩陣法（第 3 部分）─► T(λ) ─┐
抗反射膜設計 Stack ───┘                                 │
                                                        ├─► 光電流 Jph（第 5 部分）─► 單二極體 I–V（第 4 部分）─► η
太陽光譜（第 1 部分）────────────────────────────────────┤                                    ▲
矽吸收 + 光捕捉模型（第 5 部分）─────────────────────────┘           J0 ← ni、μ、L（第 4 部分）
                                                                          ▲
           最佳化／Monte Carlo（第 7 部分）反覆呼叫上面整條流程 ──────────┘
```

### 各部分、函式與理論的對應

| `solarforge.py` 中的位置 | 主要函式／類別 | 實現的理論（第 2 節） | 使用的數值方法 |
| --- | --- | --- | --- |
| 第 2 部分 | `sellmeier()`、`TabulatedSilicon` | 2.2 材料色散 | 對數空間內插 |
| 第 3 部分 | `rt_coefficients()`、`reflectance()` | 2.1 轉移矩陣法 | NumPy 複數陣列，所有波長同時運算（向量化） |
| 第 3 部分 | `quarter_wave()`、`ideal_single_layer_index()` | 2.1 四分之一波長解析解 | 解析公式（驗證用） |
| 第 1 部分 | `approx_am15g()`、`load_astm_g173()` | 2.3 光子通量 | 普朗克公式、CSV 讀取 |
| 第 5 部分 | `silicon_absorptance()`、`SolarCell.photocurrent()` | 2.3 矽吸收與光電流 | 梯形法數值積分 |
| 第 4 部分 | `intrinsic_concentration()`、`mobility()`、`PNJunction.J0()` | 2.4 暗飽和電流 | 解析公式 |
| 第 4 部分 | `diode_current()`、`solve_iv()` | 2.5 單二極體模型 | Brent 法求根、有界一維最佳化 |
| 第 7 部分 | `optimize_thicknesses()`、`search_designs()` | 2.6 最佳化 | 差分進化法、排列組合列舉 |
| 第 7 部分 | `landscape()`、`monte_carlo()` | 2.6 統計分析 | 二維參數掃描、Monte Carlo |
| 第 6 部分 | `reflectance_to_rgb()` | 2.7 顏色 | 數值積分、矩陣轉換 |

### 物件導向設計

- `Layer`（材料 + 厚度）→ `Stack`（多層膜 + 入射介質）
- `PNJunction`（元件參數）
- `SolarCell` 組合 `Stack` + `PNJunction` + `Spectrum`，提供 `optical()`、`photocurrent()`、`iv()`、`efficiency()`

想加入新材料，只要在第 2 部分的 `COATINGS` 新增一筆，或用 `load_nk_csv()` 讀入實驗數據，最佳化與介面就會自動納入。

---

## 6. 參考資料來源

### 文獻

1. H. A. Macleod, *Thin-Film Optical Filters*, 4th ed., CRC Press, 2010.（轉移矩陣法、光學導納）
2. M. A. Green, "Self-consistent optical parameters of intrinsic silicon at 300 K including temperature coefficients," *Sol. Energy Mater. Sol. Cells* **92**, 1305–1310 (2008).（矽的 n、k、α）
3. I. H. Malitson, "Interspecimen comparison of the refractive index of fused silica," *J. Opt. Soc. Am.* **55**, 1205 (1965).（SiO2）
4. M. J. Dodge, "Refractive properties of magnesium fluoride," *Appl. Opt.* **23**, 1980 (1984).（MgF2）
5. I. H. Malitson, "Refraction and dispersion of synthetic sapphire," *J. Opt. Soc. Am.* **52**, 1377 (1962).（Al2O3）
6. K. Luke et al., "Broadband mid-infrared frequency comb generation in a Si3N4 microresonator," *Opt. Lett.* **40**, 4823 (2015).（Si3N4）
7. J. R. DeVore, "Refractive indices of rutile and sphalerite," *J. Opt. Soc. Am.* **41**, 416 (1951).（TiO2）
8. D. M. Caughey and R. E. Thomas, "Carrier mobilities in silicon empirically related to doping and field," *Proc. IEEE* **55**, 2192 (1967).（遷移率）
9. Y. P. Varshni, "Temperature dependence of the energy gap in semiconductors," *Physica* **34**, 149 (1967).（能隙）
10. M. A. Green, "Intrinsic concentration, effective densities of states, and effective mass in silicon," *J. Appl. Phys.* **67**, 2944 (1990).（Nc、Nv）
11. M. A. Green, "Lambertian light trapping in textured solar cells and light-emitting diodes," *Prog. Photovolt.* **10**, 235 (2002).（光捕捉）
12. C. Wyman, P.-P. Sloan, P. Shirley, "Simple analytic approximations to the CIE XYZ color matching functions," *JCGT* **2**(2), 1 (2013).（配色函數）
13. R. Storn and K. Price, "Differential evolution," *J. Global Optim.* **11**, 341 (1997).（差分進化法）
14. ASTM G173-03, *Standard Tables for Reference Solar Spectral Irradiances*.（AM1.5G）

### 網路資源

- PVEducation, "Optical Properties of Silicon": https://www.pveducation.org/pvcdrom/materials/optical-properties-of-silicon（矽數據表）
- PVEducation 太陽能電池原理教材：https://www.pveducation.org
- refractiveindex.info 折射率資料庫：https://refractiveindex.info
- NREL, Reference Air Mass 1.5 Spectra：https://www.nrel.gov/grid/solar-resource/spectra-am1.5.html
- SciPy 文件（`brentq`、`differential_evolution`、`minimize_scalar`）：https://docs.scipy.org
- Streamlit 文件：https://docs.streamlit.io

### AI 工具

開發過程使用 Claude 協助，詳見 [AI_USAGE.md](AI_USAGE.md)；開發歷程見 [DEVELOPMENT.md](DEVELOPMENT.md)。
