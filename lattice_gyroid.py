"""Núcleo imprimível da almofada em gyroid (TPMS), gerado a partir das medidas.

Porque não o lattice de barras do Fusion: as barras horizontais fazem pontes
de 30 mm em todas as camadas e as barras cortadas na fronteira ficam soltas.
O gyroid é uma superfície contínua, sem pontes, com células abertas (o pó do
SLS/MJF sai e o ar circula) e a espessura da parede pode variar por zona.

Fluxo:  P (medidas) -> forma da almofada (geometria.py, a MESMA do CAD)
        -> distância à superfície -> gyroid com rigidez por zonas
        -> peças que cabem na impressora -> STL (um por peça)

Unidades: milímetros. Eixos da grelha: x = profundidade (0 = frente, rolo
cervical), y = altura (0 = base), z = comprimento (0 = centro).
Dependências: numpy, scipy, scikit-image, matplotlib (só o Path).
"""
import io
import math
import struct
import zipfile

import numpy as np
from matplotlib.path import Path as _Path
from scipy import ndimage
from skimage import measure

import geometria as geo

# ------------------------------------------------------------------
# Opções (valores iniciais plausíveis, A CALIBRAR com provetes impressos)
# ------------------------------------------------------------------
IMPRESSORAS = {           # volume útil (mm): x, y, z
    "SLS/MJF industrial (380×284×380)": (380, 284, 380),
    "FDM grande (350×350×350)": (350, 350, 350),
    "FDM comum (256×256×256)": (256, 256, 256),
}
MATERIAIS = {             # densidade (g/cm³)
    "TPU 88A em pó (SLS/MJF)": 1.20,
    "TPU 95A filamento (FDM)": 1.21,
    "Resina elastomérica 50A (SLA)": 1.05,
}
RIGIDEZ = {               # espessura da parede do gyroid (mm)
    "macio": 2.0,         # cavidade da cabeça       (~11% de material)
    "medio": 2.6,         # abas laterais e fundo    (~15%)
    "firme": 3.4,         # rolo cervical            (~19%)
}
DEFAULTS = {
    "celula": 55.0,       # período do gyroid (mm): maior = mais leve e mais macio
    "resolucao": 1.25,    # tamanho do voxel (mm): menor = mais detalhe, mais lento
    "base": 1.6,          # placa contínua na base (mm), dá estabilidade e liga tudo
    "pele": 0.0,          # pele exterior fechada (mm); 0 = células abertas
    "recuo": None,        # folga à superfície exterior (mm); None = espessura da capa
    "transicao": 20.0,    # largura da passagem suave entre zonas (mm)
}

# Protótipo à escala: a forma encolhe, mas as paredes não descem abaixo do
# que uma FDM com bico de 0,4 mm imprime bem (2-3 traços).
PAREDE_MIN = 1.0          # mm
CELULA_MIN = 12.0         # mm
MEDIDAS_LINEARES = ("comprimento", "profundidade", "altura_cabeca", "altura_cervical",
                    "altura_aba", "largura_cabeca", "largura_pescoco", "onda_nuca", "raio_filete",
                    "espessura_tecido", "flare_lateral", "raio_nariz", "ombro_recuo",
                    "raio_fundo", "abaulado_fundo")


def escalar(P, opcoes, escala):
    """Devolve (P, opcoes) para um protótipo à escala `escala` (ex.: 0.2 = 1:5)."""
    P = geo.completar(P)
    o = dict(DEFAULTS, **(opcoes or {}))
    if escala >= 1:
        return P, o
    # As medidas encolhem, mas a FORMA vem sempre da secção em tamanho real
    # (a secao() tem pontos fixos em mm, p.ex. a curva da frente): ver _secao().
    Ps = {k: (v * escala if k in MEDIDAS_LINEARES else v) for k, v in P.items()}
    Ps["_base"], Ps["_escala"] = dict(P), float(escala)
    P = Ps
    base_p = o.get("paredes", RIGIDEZ)
    f = max(escala, PAREDE_MIN / min(base_p.values()))   # mantém a proporção entre zonas
    paredes = {z: e * f for z, e in base_p.items()}
    o.update(paredes=paredes,
             celula=max(o["celula"] * escala, CELULA_MIN),
             base=max(o["base"] * escala, 0.8),
             transicao=o["transicao"] * escala,
             resolucao=min(o["resolucao"], min(paredes.values()) / 2.2))
    return P, o


def _secao(z, P):
    """geo.secao, mas num protótipo = secção real reduzida (miniatura exata)."""
    s = P.get("_escala", 1.0)
    if s == 1.0:
        return geo.secao(z, P)
    return [(x * s, y * s) for x, y in geo.secao(z / s, P["_base"])]


def _S(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------
# 1. Forma: voxels dentro da almofada e distância à superfície
# ------------------------------------------------------------------
def _grelha(P, h):
    secs = [(z, _secao(z, P)) for z in geo.posicoes_z(P)]
    max_x = max(x for _, s in secs for x, _ in s)
    max_y = max(y for _, s in secs for _, y in s)
    L = P["comprimento"]
    pad = 2 * h
    xs = np.arange(-pad, max_x + pad, h)
    ys = np.arange(-pad, max_y + pad, h)
    zs = np.arange(-L / 2 - pad, L / 2 + pad, h)
    return xs, ys, zs


def _dentro(P, xs, ys, zs):
    """Máscara booleana (nz, nx, ny): True dentro da almofada."""
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel()])
    m = np.zeros((len(zs), len(xs), len(ys)), dtype=bool)
    L = P["comprimento"]
    for i, z in enumerate(zs):
        if abs(z) > L / 2:
            continue
        poly = _secao(z, P)
        m[i] = _Path(poly + [poly[0]]).contains_points(pts).reshape(X.shape)
    return m


def _distancia(dentro, h):
    """Distância com sinal à superfície (mm): positiva dentro."""
    return (ndimage.distance_transform_edt(dentro) - ndimage.distance_transform_edt(~dentro)) * h


# ------------------------------------------------------------------
# 2. Zonas de rigidez (no plano profundidade x comprimento)
# ------------------------------------------------------------------
def mapa_rigidez(P, xs, zs, transicao=DEFAULTS["transicao"], paredes=None):
    """Espessura da parede (mm) em (x, z): macio na cavidade da cabeça, firme no rolo cervical."""
    D = P["profundidade"]
    half = P["largura_cabeca"] / 2.0
    R = paredes or RIGIDEZ
    w = max(1.0, transicao)
    X, Z = np.meshgrid(xs, zs)                  # (nz, nx)
    f = X / D
    rolo = 1 - _S((X - 0.32 * D) / w)           # f < ~0.32: rolo cervical
    cabeca = (_S((X - 0.36 * D) / w) * (1 - _S((X - 0.75 * D) / w))
              * (1 - _S((np.abs(Z) - half) / w)))
    t = R["medio"] + (R["firme"] - R["medio"]) * rolo
    t = t + (R["macio"] - t) * cabeca
    del f
    return t.astype(np.float32)


# ------------------------------------------------------------------
# 3. Campo implícito do núcleo (negativo = material)
# ------------------------------------------------------------------
def campo(P, opcoes=None):
    o = dict(DEFAULTS, **(opcoes or {}))
    P = geo.completar(P)
    h = float(o["resolucao"])
    xs, ys, zs = _grelha(P, h)
    dentro = _dentro(P, xs, ys, zs)
    sd = _distancia(dentro, h).astype(np.float32)

    k = 2 * math.pi / float(o["celula"])
    sx, cx = np.sin(k * xs).astype(np.float32), np.cos(k * xs).astype(np.float32)
    sy, cy = np.sin(k * ys).astype(np.float32), np.cos(k * ys).astype(np.float32)
    sz, cz = np.sin(k * zs).astype(np.float32), np.cos(k * zs).astype(np.float32)
    g = (sx[None, :, None] * cy[None, None, :]
         + sy[None, None, :] * cz[:, None, None]
         + sz[:, None, None] * cx[None, :, None])
    # gradiente exato -> |g|/|grad g| é a distância (mm) à superfície média do gyroid
    gx = cx[None, :, None] * cy[None, None, :] - sz[:, None, None] * sx[None, :, None]
    gy = cy[None, None, :] * cz[:, None, None] - sx[None, :, None] * sy[None, None, :]
    gz = cz[:, None, None] * cx[None, :, None] - sy[None, None, :] * sz[:, None, None]
    grad = k * np.sqrt(gx * gx + gy * gy + gz * gz)
    del gx, gy, gz
    parede = np.maximum(mapa_rigidez(P, xs, zs, o["transicao"], o.get("paredes")), 1.6 * h)[:, :, None]
    phi = np.abs(g) / np.maximum(grad, 0.25 * k) - parede / 2
    del g, grad
    # arestas arredondadas como os filetes do Fusion (abertura morfológica:
    # encolher r e voltar a crescer r arredonda as arestas convexas com raio r)
    r = float(P.get("raio_filete", 0) or 0)
    if r > h:
        miolo = sd > r
        sd = np.where(miolo, sd, r - ndimage.distance_transform_edt(~miolo).astype(np.float32) * h)
    # o núcleo fica DENTRO da capa de tecido (Capa_tecido no Fusion)
    recuo = P["espessura_tecido"] if o.get("recuo") is None else float(o["recuo"])
    sd = sd - recuo
    phi = np.maximum(phi, -sd)                   # só dentro da almofada
    Y = ys[None, None, :].astype(np.float32)
    if o["base"] > 0:                            # placa na base
        phi = np.minimum(phi, np.maximum(Y - o["base"], -sd))
    if o["pele"] > 0:                            # pele exterior opcional
        phi = np.minimum(phi, np.maximum(sd - o["pele"], -sd))
    return phi, (xs, ys, zs), h, P


def _so_maior(phi):
    """Remove pedaços soltos: fica só o maior bloco ligado (6-vizinhança)."""
    lab, n = ndimage.label(phi < 0, structure=np.ones((3, 3, 3)))
    if n <= 1:
        return phi, 0
    tam = ndimage.sum_labels(np.ones_like(lab, dtype=np.int32), lab, index=np.arange(1, n + 1))
    manter = 1 + int(np.argmax(tam))
    soltos = (lab > 0) & (lab != manter)
    phi = phi.copy()
    phi[soltos] = np.abs(phi[soltos]) + 1e-3
    return phi, n - 1


# ------------------------------------------------------------------
# 4. Divisão em peças que cabem na impressora
# ------------------------------------------------------------------
def plano_de_corte(P, impressora):
    """Escolhe a orientação com menos peças. Devolve (n_comprimento, n_profundidade)."""
    bx, by, bz = impressora
    L, D = P["comprimento"], P["profundidade"]
    op1 = (math.ceil(L / bx), math.ceil(D / by))
    op2 = (math.ceil(L / by), math.ceil(D / bx))
    return min(op1, op2, key=lambda a: (a[0] * a[1], a))


def _cortes(n, lo, hi):
    return [lo + (hi - lo) * i / n for i in range(n + 1)]


def _malha(phi, h, origem):
    pad = np.pad(phi, 1, constant_values=1.0)   # fecha as faces de corte
    v, f, _, _ = measure.marching_cubes(pad, level=0.0, spacing=(h, h, h))
    v = v - h + np.asarray(origem, dtype=np.float64)
    return v, f


def _so_maior_malha(v, f):
    """Fica só a maior parte ligada da malha (remove salpicos que o voxel não viu)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    b = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    g = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(len(v), len(v)))
    n, lab = connected_components(g, directed=False)
    if n <= 1:
        return v, f, 0
    comp = lab[f[:, 0]]
    manter = np.bincount(comp).argmax()
    f = f[comp == manter]
    usados = np.unique(f)
    novo = -np.ones(len(v), dtype=np.int64)
    novo[usados] = np.arange(len(usados))
    return v[usados], novo[f], int(n - 1)


def _volume(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0


def stl_binario(v, f, nome="nucleo"):
    """v em (z, x, y) da grelha -> STL com X = comprimento, Y = profundidade, Z = altura."""
    v = v[:, [0, 1, 2]]
    tri = v[f].astype(np.float32)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    reg = np.zeros(len(f), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    reg["n"], reg["v"] = n, tri
    cab = (f"almofada {nome}".encode()[:80]).ljust(80, b" ")
    return cab + struct.pack("<I", len(f)) + reg.tobytes()


# ------------------------------------------------------------------
# 5. Tudo junto
# ------------------------------------------------------------------
def gerar(P, impressora="SLS/MJF industrial (380×284×380)",
          material="TPU 88A em pó (SLS/MJF)", opcoes=None, progresso=None, escala=1.0):
    """Devolve dict com 'pecas' [{nome, stl(bytes), triangulos, volume_cm3, massa_g,
    caixa_mm}], 'zip' (bytes), 'massa_total_g', 'avisos'.
    escala < 1 gera um protótipo reduzido (ex.: 0.2 = 1:5) com paredes imprimíveis."""
    avisos = []
    P, opcoes = escalar(P, opcoes, escala)
    passo = progresso or (lambda *_: None)
    passo(0.05, "A calcular a forma")
    phi, (xs, ys, zs), h, P = campo(P, opcoes)
    bed = IMPRESSORAS.get(impressora, impressora)
    dens = MATERIAIS.get(material, 1.2)
    nz, nx = plano_de_corte(P, bed)
    if max(ys) > bed[2]:
        avisos.append(f"A altura (~{max(ys):.0f} mm) passa a altura útil da impressora ({bed[2]} mm).")

    L, D = P["comprimento"], P["profundidade"]
    cz = _cortes(nz, -L / 2, L / 2)
    cx = _cortes(nx, xs[0], xs[-1])
    pecas, total = [], nz * nx
    zipbuf = io.BytesIO()
    with zipfile.ZipFile(zipbuf, "w", zipfile.ZIP_DEFLATED) as zf:
        for a in range(nz):
            for b in range(nx):
                i0 = 0 if a == 0 else int(np.searchsorted(zs, cz[a]))
                i1 = len(zs) if a == nz - 1 else int(np.searchsorted(zs, cz[a + 1]))
                j0 = 0 if b == 0 else int(np.searchsorted(xs, cx[b]))
                j1 = len(xs) if b == nx - 1 else int(np.searchsorted(xs, cx[b + 1]))
                passo(0.15 + 0.8 * (a * nx + b) / total, f"Peça {a * nx + b + 1} de {total}")
                sub, soltos = _so_maior(phi[i0:i1, j0:j1, :])
                if not (sub < 0).any():
                    continue
                v, f = _malha(sub, h, (zs[i0], xs[j0], ys[0]))
                v, f, salpicos = _so_maior_malha(v, f)
                soltos += salpicos
                nome = f"nucleo_{a + 1}{'abcdefgh'[b]}" if total > 1 else "nucleo"
                stl = stl_binario(v, f, nome)
                zf.writestr(f"{nome}.stl", stl)
                vol = _volume(v, f) / 1000.0
                caixa = np.ptp(v, axis=0)
                pecas.append(dict(nome=nome, stl=stl, triangulos=len(f), volume_cm3=vol,
                                  massa_g=vol * dens, soltos_removidos=soltos,
                                  caixa_mm=(float(caixa[0]), float(caixa[1]), float(caixa[2]))))
    passo(1.0, "Pronto")
    return dict(pecas=pecas, zip=zipbuf.getvalue(), massa_total_g=sum(p["massa_g"] for p in pecas),
                corte=(nz, nx), avisos=avisos, resolucao=h, escala=escala,
                paredes=dict(opcoes.get("paredes", RIGIDEZ)), celula=opcoes["celula"])


def nucleo_para_fusion(P, caminho, alvo_triangulos=400_000, progresso=None):
    """STL do núcleo inteiro (sem cortes) para o add-in importar no Fusion.

    Eixos e unidades iguais aos do add-in: X = profundidade, Y = altura,
    Z = comprimento, em mm. É uma versão de VISUALIZAÇÃO: a malha é
    simplificada para o Fusion a conseguir abrir; o ficheiro para imprimir
    continua a ser o da secção "Núcleo imprimível". Devolve nº de triângulos."""
    passo = progresso or (lambda *_: None)
    try:
        import fast_simplification as fs
    except ImportError:
        fs = None
    passo(0.1, "A calcular o gyroid para o Fusion")
    phi, (xs, ys, zs), h, P = campo(P, dict(resolucao=1.5 if fs else 2.0))
    phi, _ = _so_maior(phi)
    passo(0.6, "A criar a malha")
    v, f = _malha(phi, h, (zs[0], xs[0], ys[0]))
    v, f, _ = _so_maior_malha(v, f)
    if fs is not None and len(f) > alvo_triangulos:
        passo(0.8, "A simplificar a malha")
        v, f = fs.simplify(v.astype(np.float32), f.astype(np.int32),
                           target_reduction=1 - alvo_triangulos / len(f))
    v = np.asarray(v)[:, [1, 2, 0]]                  # (z,x,y) -> (x,y,z) do Fusion
    with open(caminho, "wb") as fh:
        fh.write(stl_binario(v, np.asarray(f), "nucleo_fusion"))
    passo(1.0, "Pronto")
    return len(f)


def corte_central(P, opcoes=None, z=0.0, escala=1.0):
    """Secção 2D do núcleo num plano z (para mostrar as zonas na app/relatório).
    Devolve (img_material, img_t, extent)."""
    P, o = escalar(P, opcoes, escala)
    h = 0.5 * max(escala, 0.25) if escala < 1 else 0.5
    xs, ys, _ = _grelha(P, h)
    poly = _secao(z, P)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    dentro = _Path(poly + [poly[0]]).contains_points(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)
    k = 2 * math.pi / float(o["celula"])
    g = np.sin(k * X) * np.cos(k * Y) + np.sin(k * Y) * math.cos(k * z) + math.sin(k * z) * np.cos(k * X)
    gx = np.cos(k * X) * np.cos(k * Y) - math.sin(k * z) * np.sin(k * X)
    gy = np.cos(k * Y) * math.cos(k * z) - np.sin(k * X) * np.sin(k * Y)
    gz = math.cos(k * z) * np.cos(k * X) - np.sin(k * Y) * math.sin(k * z)
    grad = k * np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)
    t = mapa_rigidez(P, xs, np.array([z]), o["transicao"], o.get("paredes"))[0][:, None]
    mat = dentro & ((np.abs(g) / np.maximum(grad, 0.25 * k) < t / 2) | (Y < o["base"]))
    return mat.T, np.where(dentro, t, np.nan).T, (xs[0], xs[-1], ys[0], ys[-1])


if __name__ == "__main__":                       # teste rápido: python lattice_gyroid.py
    import sys
    import time
    t0 = time.time()
    r = gerar(geo.PRESETS["Standard"], progresso=lambda p, m: print(f"{p:4.0%} {m}"))
    for p in r["pecas"]:
        print(f"{p['nome']}: {p['triangulos']} triângulos, {p['massa_g']:.0f} g, "
              f"caixa {p['caixa_mm'][0]:.0f}×{p['caixa_mm'][1]:.0f}×{p['caixa_mm'][2]:.0f} mm")
    print(f"total {r['massa_total_g']:.0f} g em {time.time() - t0:.1f} s; avisos: {r['avisos']}")
    if len(sys.argv) > 1:
        open(sys.argv[1], "wb").write(r["zip"])
