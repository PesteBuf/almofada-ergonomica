"""Geometria partilhada da almofada ergonómica.

Usada pela app Streamlit (backend/app.py) e pelo add-in do Fusion
(fusion_addin/Almofada_Gen/Almofada_Gen.py). Python puro, sem dependências,
para correr dentro e fora do Fusion. Unidades: milímetros.

Qualquer alteração à forma faz-se AQUI: a pré-visualização e o CAD
ficam sempre iguais.
"""
import math

# Valores por defeito únicos (antes estavam diferentes na app e no add-in;
# ficaram os da app, que eram os que o Fusion recebia na prática).
DEFAULTS = {
    "comprimento": 600, "profundidade": 360, "altura_cabeca": 60,
    "altura_cervical": 90, "altura_aba": 115, "largura_cabeca": 180,
    "largura_pescoco": 140, # largura do canal do pescoço, por cima do rolo; alarga até largura_cabeca (mm)
    "onda_nuca": 10,        # quanto sobe o apoio da nuca depois da depressão (mm): fecha a cavidade atrás
    "raio_filete": 15, "espessura_tecido": 2, "celula": 30, "raio_barra": 1.6,
    "flare_lateral": 120,   # largura da transição meio -> extensão side sleep (mm); larga = curvas em S suaves
    "raio_nariz": 50,       # arredondamento da frente/topo das extensões (mm)
    "ombro_recuo": 65,      # quanto a base recua em relação ao topo para o ombro (mm)
    "raio_fundo": 50,       # raio vertical do arredondado do fim (mm)
    "abaulado_fundo": 30,   # quanto o fim recua nas pontas em relação ao centro (mm)
    "n_seccoes": 41,        # número de secções do loft (mais = mais suave, mais lento)
}

PRESETS = {
    "Standard":      dict(comprimento=600, profundidade=360, altura_cabeca=60, altura_cervical=90,  altura_aba=115, largura_cabeca=180, largura_pescoco=140),
    "Pescoço curto": dict(comprimento=580, profundidade=340, altura_cabeca=55, altura_cervical=75,  altura_aba=105, largura_cabeca=170, largura_pescoco=130),
    "Pescoço longo": dict(comprimento=620, profundidade=380, altura_cabeca=65, altura_cervical=110, altura_aba=130, largura_cabeca=190, largura_pescoco=150),
}

# Limites (mín, máx, passo) das medidas principais: usados pelos sliders
# da app e pela medição por fotos, para ficarem sempre coerentes.
LIMITES = {
    "comprimento":     (400, 700, 5),
    "profundidade":    (220, 400, 5),
    "altura_cabeca":   (40, 130, 1),
    "altura_cervical": (60, 160, 1),
    "altura_aba":      (50, 140, 1),
    "largura_cabeca":  (120, 260, 5),
    "largura_pescoco": (80, 260, 5),
    "onda_nuca":       (0, 30, 1),
}

LIMITE_BARRAS = 1500      # limite prático do lattice no Fusion
MARGEM_BARRAS = 0.97      # a app bloqueia um pouco antes do limite real


def completar(P):
    """Devolve uma cópia de P com todos os parâmetros (DEFAULTS + P)."""
    Q = dict(DEFAULTS)
    Q.update(P or {})
    return Q


# ------------------------------------------------------------------
# Curvas base do perfil (f = 0 cabeça ... 1 pescoço)
# ------------------------------------------------------------------
def _S(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def _centro(f, P):
    hc = P["altura_cabeca"]; hr = P["altura_cervical"]; nuca = P["onda_nuca"]
    h_final = hc + nuca
    t1 = min(1.0, max(0.0, f / 0.25))
    sub = t1 * (2.0 - t1)
    return (h_final * 0.55 + (hr - h_final * 0.55) * sub
            - (hr - hc) * _S((f - 0.27) / 0.20)
            + nuca * _S((f - 0.49) / 0.16))


# Canal do pescoço (funil): à frente, por cima do rolo, o meio tem a largura do
# pescoço; entre estas frações da profundidade alarga até à largura da cabeça.
FUNIL = (0.10, 0.55)
FLARE_PESCOCO = 60.0   # mm: rampa canal -> aba junto ao pescoço (na cabeça é flare_lateral)


def _funil(f, P):
    """(meia largura do meio, largura da rampa para a aba) à fração f da profundidade.
    As larguras (largura_pescoco, largura_cabeca) são medidas a MEIA ALTURA da
    parede: é aí que o pescoço/cabeça apoia e é a abertura que se vê."""
    hh = P["largura_cabeca"] / 2.0
    hp = min(hh, P.get("largura_pescoco", P["largura_cabeca"]) / 2.0)
    fl = max(1.0, P["flare_lateral"])
    flp = min(fl, FLARE_PESCOCO)
    t = _S((f - FUNIL[0]) / (FUNIL[1] - FUNIL[0]))
    return hp + (hh - hp) * t, flp + (fl - flp) * t


def _asa(f, P):
    ha = P["altura_aba"]; hc = P["altura_cabeca"]
    return ha - (ha - hc) * _S((f - 0.45) / 0.40)


def perfis(P, n=30):
    """Perfis 2D (x, y) do meio (piso) e da aba (topo), para o gráfico."""
    P = completar(P)
    D = P["profundidade"]
    fc = [i / float(n) for i in range(n + 1)]
    piso = [(D * f, _centro(f, P)) for f in fc]
    topo = [(D * f, max(_asa(f, P), _centro(f, P))) for f in fc]
    return topo, piso


def fundo_x(z, P):
    """Posição x do fim da almofada para um dado z (abaulado em planta)."""
    t = min(1.0, abs(z) / (P["comprimento"] / 2.0))
    return P["profundidade"] - P["abaulado_fundo"] * t * t


# ------------------------------------------------------------------
# SECÇÃO (x = profundidade, y = altura) para um dado z (ao longo do comprimento)
# Devolve os pontos de UMA spline que vai de (80,0) pela frente,
# sobe e percorre o topo até ao fim.
# ------------------------------------------------------------------
def secao(z, P):
    D = P["profundidade"]
    half = P["largura_cabeca"] / 2.0
    fl = max(1.0, P["flare_lateral"]); rn = P["raio_nariz"]
    R = max(20.0, P["ombro_recuo"])

    def fx(x):
        return min(1.0, max(0.0, x / D))

    def piso_y(x):
        return _centro(fx(x), P)

    def topo_y(x):
        f = fx(x)
        return max(_asa(f, P), _centro(f, P))

    az = abs(z)

    def wz_em(x):                                   # 0 no meio, 1 na extensão
        meia, rampa = _funil(fx(x), P)
        return _S((az - meia + rampa / 2.0) / rampa)   # largura a meia altura da parede

    wz = wz_em(0.0)                                 # frente: largura do pescoço
    Y = piso_y(0.0)
    yp = piso_y(24.0)
    # frente no meio: curva "C" suave até ao chão
    C = [(80, 0), (60, 0.2), (45, 0.4), (30, 1.5), (18, 3.3), (8, 6.5),
         (3, Y * 0.32), (1, Y * 0.62), (3.5, Y * 0.80), (8, Y * 0.95), (24, yp)]

    # nariz: arco de círculo tangente à diagonal da frente e ao topo
    yt = topo_y(rn)
    r = min(rn, 0.38 * yt)                    # raio do nariz (limitado para caber)
    th0 = math.atan2(yt, R)
    a = r - r / math.tan(th0 / 2.0)           # recua o vértice para o nariz ficar perto de x=0
    th = math.atan2(yt, R - a)                # ângulo da frente com o chão
    t = r / math.tan(th / 2.0)                # distância do vértice aos pontos de tangência
    cx, cy = a + t, yt - r                    # centro do arco (topo começa em x = cx)
    T2 = (cx - r * math.sin(th), cy - r * math.cos(th))   # tangência na diagonal
    phi2 = math.atan2(-math.cos(th), -math.sin(th)) % (2 * math.pi)

    diag = [(R + (T2[0] - R) * f, T2[1] * f) for f in (0.06, 0.28, 0.5, 0.72, 0.9)]
    arco = [(cx + r * math.cos(phi2 + (math.pi / 2 - phi2) * k / 4.0),
             cy + r * math.sin(phi2 + (math.pi / 2 - phi2) * k / 4.0)) for k in range(5)]
    Wn = [(R + 15, 0)] + diag + arco          # 11 pontos, como a lista C

    frente = [((1 - wz) * c[0] + wz * w[0], (1 - wz) * c[1] + wz * w[1])
              for c, w in zip(C, Wn)]

    xs, ys = frente[-1]
    De = fundo_x(z, P)

    def y_topo(x):
        return piso_y(x) + (topo_y(x) - piso_y(x)) * wz_em(x)

    rh = max(0.0, P["raio_fundo"])      # profundidade da curva do fim (mm)
    x0 = De - rh if rh >= 2 else De
    M = 26
    topo = []
    for k in range(1, M + 1):
        x = xs + (x0 - xs) * k / float(M)
        topo.append((x, y_topo(x)))
    if rh >= 2:
        yt = y_topo(x0)
        for j in range(1, 13):           # meia-elipse: topo -> meio -> chão
            ang = math.radians(15.0 * j)
            topo.append((x0 + rh * math.sin(ang), 0.5 * yt * (1 + math.cos(ang))))
        topo[-1] = (topo[-1][0], 0.0)    # fecha mesmo no chão
    else:
        topo.append((De, y_topo(De)))
    return frente + topo


def posicoes_z(P, n=None):
    """Posições z das secções do loft (iguais no CAD e na pré-visualização)."""
    L = P["comprimento"]
    n = max(9, int(n or P["n_seccoes"]))
    return [-L / 2.0 + L * i / float(n - 1) for i in range(n)]


def superficie(P, n=None):
    """Lista de secções [(x, y, z), ...] para desenhar a almofada em 3D."""
    P = completar(P)
    return [[(x, y, z) for x, y in secao(z, P)] for z in posicoes_z(P, n)]


# ------------------------------------------------------------------
# Lattice: estimativa do número de barras (mesma contagem do add-in)
# ------------------------------------------------------------------
def _n_passos(comprimento, s):
    n, x = 0, s / 2.0
    while x < comprimento:
        n += 1
        x += s
    return n


def estimar_barras(P):
    """Estima as barras do lattice a partir da caixa envolvente do núcleo."""
    P = completar(P)
    pts = [p for sec in superficie(P) for p in sec]
    esp = P["espessura_tecido"]; s = float(P["celula"])
    dx = max(p[0] for p in pts) - min(p[0] for p in pts) - 2 * esp
    dy = max(p[1] for p in pts) - min(p[1] for p in pts) - 2 * esp
    dz = P["comprimento"] - 2 * esp
    nx, ny, nz = _n_passos(dx, s), _n_passos(dy, s), _n_passos(dz, s)
    return ny * nz + nx * ny + nx * nz


# ------------------------------------------------------------------
# Validação (usada na app e repetida no add-in por segurança)
# ------------------------------------------------------------------
def validar(P):
    P = completar(P)
    erros = []
    if P["altura_cervical"] < P["altura_cabeca"] + 25:
        erros.append("O rolo cervical deve ser pelo menos 25 mm mais alto que o fundo do buraco.")
    if P["altura_aba"] < P["altura_cervical"] + 10:
        erros.append("A parte mais alta (aba) deve ser mais alta que o rolo cervical.")
    if (P["comprimento"] - P["largura_cabeca"]) / 2 < 90:
        erros.append("Buraco demasiado largo: ficam menos de 90 mm de parede de cada lado.")
    if P["largura_pescoco"] > P["largura_cabeca"]:
        erros.append("O canal do pescoço não pode ser mais largo que a cavidade da cabeça.")
    if P["onda_nuca"] > P["altura_cervical"] - P["altura_cabeca"] - 5:
        erros.append("O ombro da nuca é demasiado alto para a diferença cabeça–rolo.")
    # (o limite de barras deixou de existir: o núcleo agora é um gyroid,
    #  gerado em lattice_gyroid.py e importado no Fusion como malha)
    return erros
