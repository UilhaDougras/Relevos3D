# ==============================================================================
# GEOGEN 3D — EXPORTADOR LOCAL DE MALHAS 3D (.OBJ) PARA QUADSPINNER GAEA
# Topologia: 100x100 células (10.201 vértices | 20.000 triângulos | Eixo Y-up)
# Motor de Ruído: Perlin Noise 2D Determinístico (seed = 42)
# ==============================================================================

import os
import zipfile
import numpy as np
import pandas as pd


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
# 2. OS 10 PERFIS GEOLÓGICOS (PARÂMETROS EXATOS DA MALHA 100x100)
# ------------------------------------------------------------------------------
PERFIS = {
    1: ("Perfil_01_Desfiladeiro", "O Desfiladeiro"),
    2: ("Perfil_02_Continente_Gelado", "O Continente Gelado"),
    3: ("Perfil_03_Vale_Isolado", "O Vale Isolado"),
    4: ("Perfil_04_Arquipelago", "O Arquipélago"),
    5: ("Perfil_05_Terras_Ermas", "As Terras Ermas"),
    6: ("Perfil_06_Cratera_Impacto", "A Cratera de Impacto"),
    7: ("Perfil_07_Fiordes", "Os Fiordes"),
    8: ("Perfil_08_Fronteira_Natural", "A Fronteira Natural"),
    9: ("Perfil_09_Grandes_Platos", "Os Grandes Platôs"),
    10: ("Perfil_10_Zona_Falhas", "A Zona de Falhas"),
}


def calcular_elevacao_y(
    perfil_id: int,
    nx: np.ndarray,
    nz: np.ndarray,
    height_multiplier: float = 2.0,
    sea_level: float = 0.64,
    seed: int = 42,
) -> np.ndarray:
    perlin = PerlinNoise2D(seed=seed)
    px = nx + 1.0
    pz = nz + 1.0

    if perfil_id == 1:
        curva = nx + (perlin.noise(pz * 2.5, np.zeros_like(pz)) * 0.6 - 0.3)
        w1 = smoothstep(-0.2, 0.2, curva)
        y = (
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
        y = (
            np.abs(np.sin(dom_x + np.cos(dom_z))) * 1.5
            + perlin.noise(px * 12.0, pz * 12.0) * 0.4
        ) * height_multiplier

    elif perfil_id == 3:
        y = ((nx**2 + nz**2) * 2.0 + perlin.noise(px * 4.0, pz * 4.0) * 0.3) * height_multiplier

    elif perfil_id == 4:
        warp_x = px * 1.6 + perlin.noise(px * 1.4, pz * 1.4) * 0.85
        warp_z = pz * 1.6 + perlin.noise(pz * 1.4 + 3.1, px * 1.4 + 3.1) * 0.85
        sinal = perlin.noise(warp_x, warp_z) * 0.82 + perlin.noise(px * 3.8, pz * 3.8) * 0.28
        elev = np.maximum(0.0, sinal - sea_level)
        fc = smoothstep(0.0, 0.22, elev)
        detalhe = np.where(elev > 0.0, perlin.noise(px * 9.0, pz * 9.0) * 0.14 * fc, 0.0)
        y = (elev * 2.1 * fc + detalhe) * height_multiplier

    elif perfil_id == 5:
        y = (
            perlin.noise(px * 2.0, pz * 2.0) * 0.5
            + perlin.noise(px * 12.0, pz * 12.0) * 0.1
        ) * height_multiplier

    elif perfil_id == 6:
        dist = np.sqrt(nx**2 + nz**2)
        bowl = -np.exp(-((dist * 4.5) ** 2)) * 1.5
        rim = np.exp(-(((dist - 0.35) * 12.0) ** 2)) * 0.6
        noise = perlin.noise(px * 15.0, pz * 15.0) * 0.1
        y = (bowl + rim + noise) * height_multiplier

    elif perfil_id == 7:
        y = (
            np.abs(perlin.noise(px * 3.0, pz * 3.0)) * 3.0
            - np.exp(-np.abs(nx * 8.0))
            + perlin.noise(px * 20.0, pz * 20.0) * 0.05
        ) * height_multiplier

    elif perfil_id == 8:
        desvio = nx + (perlin.noise(px * 2.0, pz * 2.0) * 0.5 - 0.25)
        w8 = smoothstep(-0.15, 0.15, desvio)
        y = (
            np.exp(-((desvio * 3.5) ** 2)) * 3.0
            + lerp(
                perlin.noise(px * 10.0, pz * 10.0) * 0.80,
                perlin.noise(px * 20.0, pz * 20.0) * 0.20,
                w8,
            )
        ) * height_multiplier

    elif perfil_id == 9:
        base_noise = perlin.noise(px * 4.0, pz * 4.0) * 3.0
        y = (smoothstep(0.5, 1.5, base_noise) + perlin.noise(px * 15.0, pz * 15.0) * 0.05) * height_multiplier

    elif perfil_id == 10:
        y = (
            perlin.noise(px * 5.0, pz * 5.0)
            - perlin.noise(pz * 7.0, px * 7.0)
            + perlin.noise(px * 12.0, pz * 12.0) * 0.3
        ) * height_multiplier

    else:
        raise ValueError("Perfil inválido. Use IDs de 1 a 10.")

    return y


# ------------------------------------------------------------------------------
# 3. CONSTRUTOR DE MALHA POLIGONAL 3D E EXPORTADOR WAVEFRONT (.OBJ)
# ------------------------------------------------------------------------------
def gerar_e_salvar_obj(
    caminho_obj: str,
    nome_objeto: str,
    perfil_id: int,
    grid_size: int = 100,
    scale_xz: float = 10.0,
    height_multiplier: float = 2.0,
    sea_level: float = 0.64,
    seed: int = 42,
) -> dict:
    # Grade normalizada [-1, 1] com 101x101 = 10.201 vértices
    lin = np.linspace(-1.0, 1.0, grid_size + 1)
    nx, nz = np.meshgrid(lin, lin)
    y_elev = calcular_elevacao_y(perfil_id, nx, nz, height_multiplier, sea_level, seed)

    # Coordenadas espaciais Y-up (padrão QuadSpinner Gaea / Unity / OpenGL)
    vx = (nx * scale_xz).ravel()
    vy = y_elev.ravel()
    vz = (nz * scale_xz).ravel()
    vertices = np.column_stack((vx, vy, vz))  # (10201, 3)

    # Coordenadas de textura UV [0, 1]
    u = ((nx + 1.0) * 0.5).ravel()
    v = ((nz + 1.0) * 0.5).ravel()
    uvs = np.column_stack((u, v))

    # Topologia triangular: 100x100 células * 2 triângulos = 20.000 faces
    stride = grid_size + 1
    rows = np.arange(grid_size)[:, None]
    cols = np.arange(grid_size)[None, :]

    v00 = (rows * stride + cols).ravel()
    v01 = ((rows + 1) * stride + cols).ravel()
    v10 = (rows * stride + (cols + 1)).ravel()
    v11 = ((rows + 1) * stride + (cols + 1)).ravel()

    # Ordem anti-horária (CCW) garantindo normais apontando para cima (+Y)
    tri_1 = np.column_stack((v00, v01, v10))
    tri_2 = np.column_stack((v10, v01, v11))
    faces = np.vstack((tri_1, tri_2))  # (20000, 3)

    # Cálculo exato das normais por vértice (suavização Gouraud/Phong)
    p0 = vertices[faces[:, 0]]
    p1 = vertices[faces[:, 1]]
    p2 = vertices[faces[:, 2]]
    face_normals = np.cross(p1 - p0, p2 - p0)

    vertex_normals = np.zeros_like(vertices)
    np.add.at(vertex_normals, faces[:, 0], face_normals)
    np.add.at(vertex_normals, faces[:, 1], face_normals)
    np.add.at(vertex_normals, faces[:, 2], face_normals)

    norm_len = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    vertex_normals = np.divide(vertex_normals, norm_len, where=norm_len > 1e-12)

    # Escrita do arquivo Wavefront .OBJ (índices 1-based)
    faces_1b = faces + 1
    with open(caminho_obj, "w", encoding="utf-8") as f:
        f.write("# GeoGen 3D - Malha Poligonal 100x100 para QuadSpinner Gaea\n")
        f.write(f"# Vertices: {len(vertices)} | Triangulos: {len(faces)} | Seed: {seed}\n")
        f.write(f"o {nome_objeto}\n")
        f.write("s 1\n")

        np.savetxt(f, vertices, fmt="v %.6f %.6f %.6f")
        np.savetxt(f, uvs, fmt="vt %.6f %.6f")
        np.savetxt(f, vertex_normals, fmt="vn %.6f %.6f %.6f")

        face_lines = [
            f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n"
            for a, b, c in faces_1b
        ]
        f.writelines(face_lines)

    return {
        "ID": perfil_id,
        "Arquivo (.OBJ)": os.path.basename(caminho_obj),
        "Vértices": len(vertices),
        "Triângulos": len(faces),
        "Y_min": round(float(np.min(vy)), 4),
        "Y_max": round(float(np.max(vy)), 4),
        "Amplitude ΔH_3D": round(float(np.max(vy) - np.min(vy)), 4),
    }


# ------------------------------------------------------------------------------
# 4. EXECUÇÃO EM LOTE LOCAL + COMPACTAÇÃO ZIP
# ------------------------------------------------------------------------------
def exportar_lote_gaea(abrir_pasta: bool = True):
    base_dir = os.path.abspath("GeoGen_3D_Exports")
    pasta_objs = os.path.join(base_dir, "geogen_gaea_3d_objs")
    zip_saida = os.path.join(base_dir, "GeoGen_10_Malhas_3D_Gaea.zip")
    os.makedirs(pasta_objs, exist_ok=True)

    auditoria = []
    for pid, (slug, _) in PERFIS.items():
        caminho = os.path.join(pasta_objs, f"{slug}_3D.obj")
        info = gerar_e_salvar_obj(
            caminho_obj=caminho,
            nome_objeto=slug,
            perfil_id=pid,
            grid_size=100,
            scale_xz=10.0,
            height_multiplier=2.0,
            sea_level=0.64,
            seed=42,
        )
        auditoria.append(info)

    with zipfile.ZipFile(zip_saida, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in auditoria:
            arq = item["Arquivo (.OBJ)"]
            zf.write(os.path.join(pasta_objs, arq), arcname=arq)

    df_auditoria = pd.DataFrame(auditoria)
    print("✅ Os 10 objetos 3D (.OBJ) foram gerados com sucesso!\n")
    print(df_auditoria.to_string(index=False))
    print(f"\n📁 Pasta dos .OBJs: {pasta_objs}")
    print(f"📦 Arquivo ZIP:     {zip_saida}")

    if abrir_pasta and os.name == "nt":
        os.startfile(pasta_objs)


if __name__ == "__main__":
    exportar_lote_gaea(abrir_pasta=True)