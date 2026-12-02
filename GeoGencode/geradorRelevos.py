# ==============================================================================
# GEOGEN 3D — PROTÓTIPO INTERATIVO LOCAL (VS CODE / DASH), AUDITORIA E EXPORTAÇÃO
# Malha: 100x100 células (101x101 = 10.201 vértices | 20.000 triângulos)
# Motor de Ruído: Perlin Noise 2D Determinístico (seed = 42)
# Exportação Local: PDFs Individuais (300 DPI) + Catálogo PDF Multipáginas + CSV
# ==============================================================================

import os
import webbrowser
from threading import Timer

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")  # Backend sem janela gráfica para evitar conflito de threads com Dash
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.backends.backend_pdf import PdfPages

from dash import Dash, dcc, html, Input, Output, State, ctx, no_update

# ------------------------------------------------------------------------------
# 0. DIRETÓRIO LOCAL DE EXPORTAÇÃO
# ------------------------------------------------------------------------------
BASE_EXPORT_DIR = os.path.abspath("GeoGen_3D_Exports")
DIR_RENDERS_PDF = os.path.join(BASE_EXPORT_DIR, "imagens_3d_pdf")
os.makedirs(DIR_RENDERS_PDF, exist_ok=True)


# ------------------------------------------------------------------------------
# 1. GERADOR DETERMINÍSTICO DE PERLIN NOISE 2D (SEED = 42)
# ------------------------------------------------------------------------------
class PerlinNoise2D:
    def __init__(self, seed: int = 42):
        p = list(range(256))
        s = seed
        for i in range(255, 0, -1):
            s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
            j = s % (i + 1)
            p[i], p[j] = p[j], p[i]
        self.perm = np.array(p + p, dtype=np.int32)

    @staticmethod
    def _fade(t: np.ndarray) -> np.ndarray:
        return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)

    @staticmethod
    def _lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
        return a + t * (b - a)

    @staticmethod
    def _grad(h: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        h_masked = h & 15
        u = np.where(h_masked < 8, x, y)
        v = np.where(h_masked < 4, y, np.where((h_masked == 12) | (h_masked == 14), x, 0.0))
        res_u = np.where((h_masked & 1) == 0, u, -u)
        res_v = np.where((h_masked & 2) == 0, v, -v)
        return res_u + res_v

    def noise(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        xi = np.floor(x).astype(np.int32) & 255
        yi = np.floor(y).astype(np.int32) & 255

        xf = x - np.floor(x)
        yf = y - np.floor(y)

        u = self._fade(xf)
        v = self._fade(yf)

        aa = self.perm[self.perm[xi] + yi]
        ab = self.perm[self.perm[xi] + yi + 1]
        ba = self.perm[self.perm[xi + 1] + yi]
        bb = self.perm[self.perm[xi + 1] + yi + 1]

        x1 = self._lerp(self._grad(aa, xf, yf), self._grad(ba, xf - 1.0, yf), u)
        x2 = self._lerp(self._grad(ab, xf, yf - 1.0), self._grad(bb, xf - 1.0, yf - 1.0), u)

        raw = self._lerp(x1, x2, v)
        return np.clip((raw + 1.0) * 0.5, 0.0, 1.0)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    return a + t * (b - a)


# ------------------------------------------------------------------------------
# 2. DEFINIÇÃO EXATA DOS 10 PERFIS GEOLÓGICOS (MALHA 100x100)
# ------------------------------------------------------------------------------
PERFIS_INFO = {
    1: {
        "nome": "1. O Desfiladeiro",
        "slug": "01_Desfiladeiro",
        "referencia": "Grand Canyon, EUA",
        "descricao": "Fenda assimétrica com Domain Warping e costura gradual SmoothStep + Lerp entre encostas.",
        "colorscale": [[0.0, "#3b2314"], [0.35, "#8c4a27"], [0.7, "#c97a4b"], [1.0, "#e6b88a"]],
    },
    2: {
        "nome": "2. O Continente Gelado",
        "slug": "02_Continente_Gelado",
        "referencia": "Montes Urais / Alpes",
        "descricao": "Cristas alpinas escarpadas (Ridged Multi-Fractal) com distorção de domínio.",
        "colorscale": [[0.0, "#1e293b"], [0.4, "#475569"], [0.75, "#cbd5e1"], [1.0, "#ffffff"]],
    },
    3: {
        "nome": "3. O Vale Isolado",
        "slug": "03_Vale_Isolado",
        "referencia": "Bacia Endorreica / Valle Grande",
        "descricao": "Bacia parabólica radial cercada por cordilheira circular contínua.",
        "colorscale": [[0.0, "#2d4a22"], [0.45, "#5c7a38"], [0.75, "#8c7b65"], [1.0, "#e2e8f0"]],
    },
    4: {
        "nome": "4. O Arquipélago",
        "slug": "04_Arquipelago",
        "referencia": "Arquipélago da Polinésia",
        "descricao": "Ilhas costeiras baixas e dispersas separadas por amplas faixas de oceano plano (Z = 0).",
        "colorscale": [
            [0.00, "#0c4a6e"],
            [0.01, "#0284c7"],
            [0.08, "#e7d5a8"],
            [0.35, "#4d7c0f"],
            [0.75, "#3f6212"],
            [1.00, "#78716c"],
        ],
    },
    5: {
        "nome": "5. As Terras Ermas",
        "slug": "05_Terras_Ermas",
        "referencia": "Deserto de Mojave, EUA",
        "descricao": "Planície árida extensa com ondulações de baixa amplitude e micro-dunas.",
        "colorscale": [[0.0, "#78350f"], [0.4, "#b45309"], [0.75, "#d97706"], [1.0, "#fde68a"]],
    },
    6: {
        "nome": "6. A Cratera de Impacto",
        "slug": "06_Cratera_Impacto",
        "referencia": "Cratera de Barringer, EUA",
        "descricao": "Decomposição volumétrica gaussiana: cavidade central (Bowl) + anel de detritos (Rim).",
        "colorscale": [[0.0, "#292524"], [0.4, "#57534e"], [0.7, "#a8a29e"], [1.0, "#e7e5e4"]],
    },
    7: {
        "nome": "7. Os Fiordes",
        "slug": "07_Fiordes",
        "referencia": "Fiordes da Noruega / Sognefjord",
        "descricao": "Maciços rochosos íngremes seccionados por canal glacial profundo.",
        "colorscale": [[0.0, "#0f172a"], [0.25, "#1e3a8a"], [0.55, "#475569"], [1.0, "#f8fafc"]],
    },
    8: {
        "nome": "8. A Fronteira Natural",
        "slug": "08_Fronteira_Natural",
        "referencia": "Cordilheira dos Andes Centrais",
        "descricao": "Dorsal gaussiana assimétrica com transição climática barlavento/sotavento no cume.",
        "colorscale": [[0.0, "#365314"], [0.45, "#65a30d"], [0.75, "#78716c"], [1.0, "#ffffff"]],
    },
    9: {
        "nome": "9. Os Grandes Platôs",
        "slug": "09_Grandes_Platos",
        "referencia": "Chapada Diamantina, Brasil",
        "descricao": "Chapadas de topo tabular niveladas via SmoothStep com escarpas abruptas.",
        "colorscale": [[0.0, "#3f6212"], [0.35, "#854d0e"], [0.7, "#b45309"], [1.0, "#d6d3d1"]],
    },
    10: {
        "nome": "10. A Zona de Falhas",
        "slug": "10_Zona_Falhas",
        "referencia": "Zona de Rifte da Islândia",
        "descricao": "Terreno tectônico caótico gerado pelo cruzamento ortogonal de oitavas de ruído.",
        "colorscale": [[0.0, "#18181b"], [0.45, "#3f3f46"], [0.75, "#71717a"], [1.0, "#d4d4d8"]],
    },
}


def gerar_malha_terreno(
    perfil_id: int,
    grid_size: int = 100,
    height_multiplier: float = 2.0,
    sea_level: float = 0.64,
    seed: int = 42,
):
    perlin = PerlinNoise2D(seed=seed)

    lin = np.linspace(-1.0, 1.0, grid_size + 1)
    nx, nz = np.meshgrid(lin, lin)  # shape: (101, 101)
    px = nx + 1.0
    pz = nz + 1.0

    if perfil_id == 1:
        curva = nx + (perlin.noise(pz * 2.5, np.zeros_like(pz)) * 0.6 - 0.3)
        w1 = smoothstep(-0.2, 0.2, curva)
        z = (
            -np.abs(curva * 2.5)
            + lerp(
                perlin.noise(px * 5.0, pz * 5.0) * 0.25,
                perlin.noise(px * 15.0, pz * 15.0) * 0.70,
                w1,
            )
        ) * height_multiplier

    elif perfil_id == 2:
        dom_x = nx * 4.0 + perlin.noise(px * 3.0, pz * 3.0) * 2.0
        dom_z = nz * 4.0 + perlin.noise(pz * 3.0, px * 3.0) * 2.0
        z = (
            np.abs(np.sin(dom_x + np.cos(dom_z))) * 1.5
            + perlin.noise(px * 12.0, pz * 12.0) * 0.4
        ) * height_multiplier

    elif perfil_id == 3:
        z = ((nx**2 + nz**2) * 2.0 + perlin.noise(px * 4.0, pz * 4.0) * 0.3) * height_multiplier

    elif perfil_id == 4:
        warp_x = px * 1.6 + perlin.noise(px * 1.4, pz * 1.4) * 0.85
        warp_z = pz * 1.6 + perlin.noise(pz * 1.4 + 3.1, px * 1.4 + 3.1) * 0.85
        sinal = perlin.noise(warp_x, warp_z) * 0.82 + perlin.noise(px * 3.8, pz * 3.8) * 0.28
        elev = np.maximum(0.0, sinal - sea_level)
        fc = smoothstep(0.0, 0.22, elev)
        detalhe = np.where(elev > 0.0, perlin.noise(px * 9.0, pz * 9.0) * 0.14 * fc, 0.0)
        z = (elev * 2.1 * fc + detalhe) * height_multiplier

    elif perfil_id == 5:
        z = (
            perlin.noise(px * 2.0, pz * 2.0) * 0.5
            + perlin.noise(px * 12.0, pz * 12.0) * 0.1
        ) * height_multiplier

    elif perfil_id == 6:
        dist = np.sqrt(nx**2 + nz**2)
        bowl = -np.exp(-((dist * 4.5) ** 2)) * 1.5
        rim = np.exp(-(((dist - 0.35) * 12.0) ** 2)) * 0.6
        noise = perlin.noise(px * 15.0, pz * 15.0) * 0.1
        z = (bowl + rim + noise) * height_multiplier

    elif perfil_id == 7:
        z = (
            np.abs(perlin.noise(px * 3.0, pz * 3.0)) * 3.0
            - np.exp(-np.abs(nx * 8.0))
            + perlin.noise(px * 20.0, pz * 20.0) * 0.05
        ) * height_multiplier

    elif perfil_id == 8:
        desvio = nx + (perlin.noise(px * 2.0, pz * 2.0) * 0.5 - 0.25)
        w8 = smoothstep(-0.15, 0.15, desvio)
        z = (
            np.exp(-((desvio * 3.5) ** 2)) * 3.0
            + lerp(
                perlin.noise(px * 10.0, pz * 10.0) * 0.80,
                perlin.noise(px * 20.0, pz * 20.0) * 0.20,
                w8,
            )
        ) * height_multiplier

    elif perfil_id == 9:
        base_noise = perlin.noise(px * 4.0, pz * 4.0) * 3.0
        z = (smoothstep(0.5, 1.5, base_noise) + perlin.noise(px * 15.0, pz * 15.0) * 0.05) * height_multiplier

    elif perfil_id == 10:
        z = (
            perlin.noise(px * 5.0, pz * 5.0)
            - perlin.noise(pz * 7.0, px * 7.0)
            + perlin.noise(px * 12.0, pz * 12.0) * 0.3
        ) * height_multiplier

    else:
        raise ValueError("Perfil inválido. Escolha de 1 a 10.")

    return nx * 10.0, nz * 10.0, z


# ------------------------------------------------------------------------------
# 3. EXTRAÇÃO EXATA DAS MÉTRICAS ESTATÍSTICAS E GEOESTATÍSTICAS
# ------------------------------------------------------------------------------
def calcular_metricas(z: np.ndarray) -> dict:
    h, w = z.shape
    n = z.size  # 10.201 vértices

    z_min = float(np.min(z))
    z_max = float(np.max(z))
    amp = z_max - z_min

    mean = float(np.mean(z))
    diff = z - mean
    var = float(np.mean(diff**2))
    std = float(np.sqrt(var))

    if std > 1e-12:
        skew = float(np.mean(diff**3) / (std**3))
        kurt = float(np.mean(diff**4) / (var**2))
    else:
        skew = 0.0
        kurt = 0.0

    total_w = 2 * h * (w - 1) + 2 * (h - 1) * w
    cross_sum = 2.0 * (
        np.sum(diff[:, :-1] * diff[:, 1:]) + np.sum(diff[:-1, :] * diff[1:, :])
    )
    denom = np.sum(diff**2)
    moran_i = float((n / total_w) * (cross_sum / denom)) if denom > 1e-12 else 0.0

    hi = (mean - z_min) / amp if amp > 1e-12 else 0.0
    sigma_norm = std / amp if amp > 1e-12 else 0.0
    ocean_pct = float(np.mean(z <= 1e-6) * 100.0)

    return {
        "Z_min (u.a.)": round(z_min, 4),
        "Z_max (u.a.)": round(z_max, 4),
        "Amplitude ΔH_3D": round(amp, 4),
        "Média (Z̄)": round(mean, 4),
        "Variância (S²)": round(var, 4),
        "Desvio Padrão (S)": round(std, 4),
        "Assimetria (Sk)": round(skew, 4),
        "Curtose (K)": round(kurt, 4),
        "Moran I (Rook)": round(moran_i, 4),
        "Integral Hipsométrica (HI)": round(hi, 4),
        "Rugosidade Norm. (σ_norm)": round(sigma_norm, 4),
        "Área Nível Zero / Mar (%)": round(ocean_pct, 2),
    }


def gerar_tabela_geral(height_multiplier: float = 2.0, sea_level: float = 0.64) -> pd.DataFrame:
    registros = []
    for pid in range(1, 11):
        _, _, z = gerar_malha_terreno(pid, 100, height_multiplier, sea_level, seed=42)
        m = calcular_metricas(z)
        linha = {
            "ID": pid,
            "Perfil Geológico": PERFIS_INFO[pid]["nome"],
            "Análogo Real": PERFIS_INFO[pid]["referencia"],
            **m,
        }
        registros.append(linha)
    return pd.DataFrame(registros)


# ------------------------------------------------------------------------------
# 4. AUXILIAR DE RENDERIZAÇÃO 3D MATPLOTLIB PARA EXPORTAÇÃO PDF
# ------------------------------------------------------------------------------
def criar_figura_3d_pdf(pid: int, height_multiplier: float = 2.0, sea_level: float = 0.64):
    info = PERFIS_INFO[pid]
    x, y, z = gerar_malha_terreno(pid, 100, height_multiplier, sea_level, seed=42)
    m = calcular_metricas(z)

    cmap = LinearSegmentedColormap.from_list(info["slug"], info["colorscale"])
    fig_mpl = plt.figure(figsize=(8.5, 6.2), dpi=300, facecolor="#0b1120")
    ax = fig_mpl.add_subplot(111, projection="3d", facecolor="#0b1120")

    surf = ax.plot_surface(
        x,
        y,
        z,
        cmap=cmap,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=True,
        shade=True,
    )

    ax.set_box_aspect((1.0, 1.0, 0.42))
    ax.view_init(elev=32, azim=-135)
    ax.set_title(
        f"{info['nome']} ({info['referencia']})\n"
        f"ΔH={m['Amplitude ΔH_3D']} | HI={m['Integral Hipsométrica (HI)']} | "
        f"Sk={m['Assimetria (Sk)']} | Moran I={m['Moran I (Rook)']}",
        color="#f8fafc",
        fontsize=10.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Eixo X", color="#94a3b8", fontsize=8)
    ax.set_ylabel("Eixo Z", color="#94a3b8", fontsize=8)
    ax.set_zlabel("Altitude Y", color="#94a3b8", fontsize=8)
    ax.tick_params(colors="#64748b", labelsize=7)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(color="#1e293b", linestyle="--", linewidth=0.4)

    cbar = fig_mpl.colorbar(surf, ax=ax, shrink=0.55, aspect=14, pad=0.08)
    cbar.ax.tick_params(colors="#cbd5e1", labelsize=7)
    cbar.set_label("Elevação (u.a.)", color="#cbd5e1", fontsize=8)

    return fig_mpl


# ------------------------------------------------------------------------------
# 5. FUNÇÃO DE EXPORTAÇÃO LOCAL (PDFs + CSV)
# ------------------------------------------------------------------------------
def salvar_todos_local(height_multiplier: float = 2.0, sea_level: float = 0.64):
    os.makedirs(DIR_RENDERS_PDF, exist_ok=True)

    df_geral = gerar_tabela_geral(height_multiplier, sea_level)
    csv_path = os.path.join(BASE_EXPORT_DIR, "metricas_10_perfis_100x100.csv")
    df_geral.to_csv(csv_path, index=False, sep=";", decimal=",")

    catalogo_pdf_path = os.path.join(BASE_EXPORT_DIR, "Catalogo_10_Perfis_GeoGen3D.pdf")
    with PdfPages(catalogo_pdf_path) as pdf_catalogo:
        for pid in range(1, 11):
            info = PERFIS_INFO[pid]
            fig_mpl = criar_figura_3d_pdf(pid, height_multiplier, sea_level)

            render_pdf_path = os.path.join(DIR_RENDERS_PDF, f"{info['slug']}_Relevo3D.pdf")
            fig_mpl.savefig(render_pdf_path, format="pdf", dpi=300, bbox_inches="tight", facecolor="#0b1120")

            pdf_catalogo.savefig(fig_mpl, dpi=300, bbox_inches="tight", facecolor="#0b1120")
            plt.close(fig_mpl)

    return catalogo_pdf_path, csv_path


# ------------------------------------------------------------------------------
# 6. INTERFACE VISUAL INTERATIVA 3D LOCAL (DASH)
# ------------------------------------------------------------------------------
app = Dash(__name__)
app.title = "GeoGen 3D — Auditoria Geoestatística"

app.layout = html.Div(
    style={
        "backgroundColor": "#0b1120",
        "color": "#f8fafc",
        "minHeight": "100vh",
        "padding": "20px 28px",
        "fontFamily": "Segoe UI, sans-serif",
    },
    children=[
        # Painel de Controles
        html.Div(
            style={
                "backgroundColor": "#0f172a",
                "border": "1px solid #334155",
                "borderRadius": "10px",
                "padding": "16px",
                "marginBottom": "14px",
                "display": "grid",
                "gridTemplateColumns": "repeat(auto-fit, minmax(240px, 1fr))",
                "gap": "16px",
                "alignItems": "center",
            },
            children=[
                html.Div([
                    html.Label("Perfil Geológico:", style={"fontSize": "12px", "color": "#94a3b8"}),
                    dcc.Dropdown(
                        id="dropdown-perfil",
                        options=[{"label": PERFIS_INFO[i]["nome"], "value": i} for i in range(1, 11)],
                        value=4,
                        clearable=False,
                        style={"color": "#0f172a", "marginTop": "4px"},
                    ),
                ]),
                html.Div([
                    html.Label("Altura (Multiplicador):", style={"fontSize": "12px", "color": "#94a3b8"}),
                    dcc.Slider(
                        id="slider-altura",
                        min=0.5,
                        max=5.0,
                        step=0.1,
                        value=2.0,
                        marks={0.5: "0.5", 2.0: "2.0", 3.5: "3.5", 5.0: "5.0"},
                        tooltip={"placement": "bottom", "always_visible": True},
                    ),
                ]),
                html.Div([
                    html.Label("Nível do Mar (#4 Arquipélago):", style={"fontSize": "12px", "color": "#94a3b8"}),
                    dcc.Slider(
                        id="slider-mar",
                        min=0.40,
                        max=0.85,
                        step=0.01,
                        value=0.64,
                        marks={0.40: "0.40", 0.64: "0.64", 0.85: "0.85"},
                        tooltip={"placement": "bottom", "always_visible": True},
                    ),
                ]),
                html.Div(
                    style={"display": "flex", "flexDirection": "column", "gap": "8px"},
                    children=[
                        dcc.Checklist(
                            id="check-wireframe",
                            options=[{"label": " Exibir Wireframe (100×100)", "value": "wire"}],
                            value=[],
                            style={"fontSize": "13px", "color": "#e2e8f0"},
                        ),
                        html.Div(
                            style={"display": "flex", "gap": "8px", "flexWrap": "wrap"},
                            children=[
                                html.Button(
                                    "Salvar Atual (PDF)",
                                    id="btn-salvar-atual",
                                    n_clicks=0,
                                    style={
                                        "backgroundColor": "#0284c7",
                                        "color": "white",
                                        "border": "none",
                                        "borderRadius": "6px",
                                        "padding": "8px 12px",
                                        "cursor": "pointer",
                                        "fontWeight": "600",
                                    },
                                ),
                                html.Button(
                                    "Salvar TODOS os 10 (PDF + CSV)",
                                    id="btn-exportar-todos",
                                    n_clicks=0,
                                    style={
                                        "backgroundColor": "#059669",
                                        "color": "white",
                                        "border": "none",
                                        "borderRadius": "6px",
                                        "padding": "8px 12px",
                                        "cursor": "pointer",
                                        "fontWeight": "600",
                                    },
                                ),
                            ],
                        ),
                    ],
                ),
            ],
        ),

        # Status de Exportação
        html.Div(id="status-exportacao", style={"marginBottom": "12px", "fontSize": "13px", "color": "#38bdf8"}),

        # Cabeçalho + Cards de Métricas
        html.Div(id="header-metricas"),

        # Gráfico 3D Interativo
        dcc.Graph(id="grafico-3d", style={"height": "600px", "marginBottom": "20px"}),

        # Tabela Consolidada
        html.H4(
            "Tabela Consolidada — Auditoria Geoestatística dos 10 Perfis (Seed = 42 | 10.201 Vértices)",
            style={"marginBottom": "10px", "color": "#e2e8f0"},
        ),
        html.Div(id="tabela-consolidada", style={"overflowX": "auto"}),
    ],
)


@app.callback(
    Output("header-metricas", "children"),
    Output("grafico-3d", "figure"),
    Output("tabela-consolidada", "children"),
    Input("dropdown-perfil", "value"),
    Input("slider-altura", "value"),
    Input("slider-mar", "value"),
    Input("check-wireframe", "value"),
)
def atualizar_dashboard(pid, h_mult, s_lvl, wire_list):
    wire = "wire" in (wire_list or [])
    info = PERFIS_INFO[pid]
    x, y, z = gerar_malha_terreno(pid, 100, h_mult, s_lvl, seed=42)
    m = calcular_metricas(z)

    cards = [
        html.Div(
            style={
                "backgroundColor": "#1e293b",
                "border": "1px solid #334155",
                "borderRadius": "8px",
                "padding": "8px 10px",
            },
            children=[
                html.Div(k, style={"fontSize": "11px", "color": "#94a3b8"}),
                html.Div(
                    str(v),
                    style={"fontSize": "15px", "fontWeight": "700", "color": "#38bdf8", "fontFamily": "monospace"},
                ),
            ],
        )
        for k, v in m.items()
    ]

    header_div = html.Div(
        style={
            "backgroundColor": "#0f172a",
            "padding": "14px 18px",
            "borderRadius": "10px",
            "border": "1px solid #334155",
            "marginBottom": "12px",
        },
        children=[
            html.Div([
                html.Span(
                    "MALHA 100×100 (10.201 VÉRTICES)",
                    style={
                        "backgroundColor": "#0284c7",
                        "color": "white",
                        "padding": "2px 8px",
                        "borderRadius": "4px",
                        "fontSize": "11px",
                        "fontWeight": "bold",
                    },
                ),
                html.Span(
                    f"SAÍDA LOCAL: {BASE_EXPORT_DIR}",
                    style={
                        "backgroundColor": "#065f46",
                        "color": "#a7f3d0",
                        "padding": "2px 8px",
                        "borderRadius": "4px",
                        "fontSize": "11px",
                        "fontWeight": "bold",
                        "marginLeft": "6px",
                    },
                ),
            ]),
            html.H3(
                [
                    info["nome"],
                    html.Span(
                        f" — Ref: {info['referencia']}",
                        style={"color": "#94a3b8", "fontWeight": "normal", "fontSize": "14px"},
                    ),
                ],
                style={"margin": "8px 0 4px 0", "fontSize": "18px"},
            ),
            html.P(info["descricao"], style={"margin": "0", "fontSize": "13px", "color": "#cbd5e1"}),
            html.Div(
                cards,
                style={
                    "display": "grid",
                    "gridTemplateColumns": "repeat(auto-fit, minmax(155px, 1fr))",
                    "gap": "8px",
                    "marginTop": "12px",
                },
            ),
        ],
    )

    fig = go.Figure(
        data=[
            go.Surface(
                x=x,
                y=y,
                z=z,
                colorscale=info["colorscale"],
                colorbar=dict(
                    title="Elevação (u.a.)",
                    tickfont=dict(color="#e2e8f0"),
                    titlefont=dict(color="#e2e8f0"),
                ),
                contours=dict(
                    x=dict(show=wire, color="rgba(255,255,255,0.22)", width=1),
                    y=dict(show=wire, color="rgba(255,255,255,0.22)", width=1),
                ),
                lighting=dict(ambient=0.45, diffuse=0.85, roughness=0.65, specular=0.15, fresnel=0.2),
                lightposition=dict(x=100, y=200, z=150),
            )
        ]
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0b1120",
        margin=dict(l=0, r=0, t=20, b=0),
        scene=dict(
            xaxis=dict(title="Eixo X", gridcolor="#1e293b", backgroundcolor="#0f172a"),
            yaxis=dict(title="Eixo Z", gridcolor="#1e293b", backgroundcolor="#0f172a"),
            zaxis=dict(title="Altitude Y (u.a.)", gridcolor="#1e293b", backgroundcolor="#0f172a"),
            aspectmode="manual",
            aspectratio=dict(x=1.0, y=1.0, z=0.42),
            camera=dict(eye=dict(x=1.45, y=1.45, z=1.15)),
        ),
    )

    df_resumo = gerar_tabela_geral(height_multiplier=h_mult, sea_level=s_lvl)
    tabela_html = html.Table(
        style={
            "width": "100%",
            "borderCollapse": "collapse",
            "fontSize": "12px",
            "backgroundColor": "#0f172a",
        },
        children=[
            html.Thead(
                html.Tr([
                    html.Th(
                        col,
                        style={
                            "border": "1px solid #334155",
                            "padding": "8px",
                            "backgroundColor": "#1e293b",
                            "textAlign": "left",
                            "color": "#38bdf8",
                        },
                    )
                    for col in df_resumo.columns
                ])
            ),
            html.Tbody([
                html.Tr([
                    html.Td(
                        row[col],
                        style={"border": "1px solid #334155", "padding": "6px 8px", "color": "#e2e8f0"},
                    )
                    for col in df_resumo.columns
                ])
                for _, row in df_resumo.iterrows()
            ]),
        ],
    )

    return header_div, fig, tabela_html


@app.callback(
    Output("status-exportacao", "children"),
    Input("btn-salvar-atual", "n_clicks"),
    Input("btn-exportar-todos", "n_clicks"),
    State("dropdown-perfil", "value"),
    State("slider-altura", "value"),
    State("slider-mar", "value"),
    prevent_initial_call=True,
)
def exportar_arquivos(_, __, pid, h_mult, s_lvl):
    triggered = ctx.triggered_id

    if triggered == "btn-salvar-atual":
        info = PERFIS_INFO[pid]
        fig_mpl = criar_figura_3d_pdf(pid, h_mult, s_lvl)
        render_pdf_path = os.path.join(DIR_RENDERS_PDF, f"{info['slug']}_Relevo3D.pdf")
        fig_mpl.savefig(render_pdf_path, format="pdf", dpi=300, bbox_inches="tight", facecolor="#0b1120")
        plt.close(fig_mpl)
        return f"✅ Relevo '{info['nome']}' salvo localmente em: {render_pdf_path}"

    if triggered == "btn-exportar-todos":
        catalogo_path, csv_path = salvar_todos_local(h_mult, s_lvl)
        return (
            f"✅ Exportação completa concluída! Pasta: {BASE_EXPORT_DIR} | "
            f"Catálogo PDF: {os.path.basename(catalogo_path)} | CSV: {os.path.basename(csv_path)}"
        )

    return no_update


def abrir_navegador():
    webbrowser.open_new("http://127.0.0.1:8050")


if __name__ == "__main__":
    print(f"Iniciando GeoGen 3D Local... Os arquivos exportados serão salvos em: {BASE_EXPORT_DIR}")
    Timer(1.2, abrir_navegador).start()
    app.run(debug=False, port=8050)