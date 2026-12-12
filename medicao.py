"""Medição do corpo a partir de fotos (pontos detetados por deteccao.py ou marcados à mão).

Fluxo:  foto -> escala (mm/pixel) -> pontos do corpo -> medidas do corpo
        -> parâmetros da almofada (sugestão, que o utilizador ainda ajusta).

Este módulo não depende do Streamlit: as funções podem ser testadas à parte
e reaproveitadas na Fase 2 (deteção automática dos pontos com MediaPipe).
"""
import io
import math

import geometria as geo

try:
    import cv2
    import numpy as np
except ImportError:        # sem OpenCV só funciona a escala manual
    cv2 = None
    np = None

# ------------------------------------------------------------------
# Pontos a marcar em cada vista (ordem = ordem em que se clica)
# ------------------------------------------------------------------
VISTAS = {
    "frente": {
        "nome": "Frente",
        "pontos": [
            ("ombro_esq", "Ombro esquerdo: o ponto mais largo do contorno do ombro (não o topo do ombro)"),
            ("ombro_dir", "Ombro direito: o ponto mais largo do contorno do ombro (não o topo do ombro)"),
            ("cabeca_esq", "Cabeça, lado esquerdo: ponto mais largo, acima da orelha"),
            ("cabeca_dir", "Cabeça, lado direito: ponto mais largo, acima da orelha"),
            ("pescoco_esq", "Pescoço, lado esquerdo: ponto mais estreito, abaixo do queixo"),
            ("pescoco_dir", "Pescoço, lado direito: ponto mais estreito, abaixo do queixo"),
        ],
    },
    "perfil": {
        "nome": "Perfil",
        "pontos": [
            ("occipital", "Parte de trás da cabeça: ponto mais saliente"),
            ("nuca", "Pescoço: ponto mais fundo da curva (atrás)"),
            ("c7", "Base do pescoço: vértebra saliente (C7)"),
            ("costas", "Costas: ponto mais saliente entre as omoplatas"),
            ("testa", "Testa: ponto mais saliente da frente da cabeça, acima dos olhos"),
        ],
    },
}
PONTOS_REFERENCIA = [
    ("ref_a", "Referência: uma ponta do objeto de medida conhecida"),
    ("ref_b", "Referência: a outra ponta"),
]

# ------------------------------------------------------------------
# Conversão medidas -> almofada.
# ATENÇÃO: valores iniciais plausíveis, A CALIBRAR com testes em pessoas.
# Mudar só aqui.
# ------------------------------------------------------------------
AFUNDAMENTO_LADO = 30      # mm: ombro + colchão + espuma comprimem a dormir de lado
FOLGA_CABECA = 0           # mm: folga da cavidade (0: a corda já é só a parte da cabeça que lá entra)
FOLGA_PESCOCO = 0          # mm: folga do canal do pescoço (0: canal = largura do pescoço; a rampa em S dá a folga)
LARGURA_CABECA_PADRAO = 155  # mm: largura da cabeça quando não há foto de frente
MARGEM_COMPRIMENTO = 150   # mm: almofada mais comprida que os ombros
FATOR_ABA = 0.85           # parte plana de cada aba = esta fração da profundidade da cabeça (nuca -> testa);
                           # o resto da cabeça apoia na rampa para a cavidade
ABA_PLANA_PADRAO = 160     # mm: parte plana de cada aba quando não há foto de perfil com a testa
BASE_CABECA = 50           # mm: altura mínima da cavidade da cabeça
FATOR_AVANCO = 0.5         # fração do avanço da cabeça (em relação às costas) compensada
BASE_PROFUNDIDADE = 240    # mm: profundidade base + comprimento do pescoço
FATOR_LORDOSE = 0.7        # fração da curva do pescoço preenchida pelo rolo (os tecidos comprimem deitado)
FRACAO_NUCA_PADRAO = 0.6   # posição da nuca entre costas (0) e cabeça (1), se não vier da foto

ARUCO_DICT = "DICT_4X4_50"
ARUCO_ID = 0


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def pontos_necessarios(vista, com_aruco):
    """Lista (chave, descrição) dos pontos a clicar nesta foto, por ordem."""
    lista = [] if com_aruco else list(PONTOS_REFERENCIA)
    return lista + VISTAS[vista]["pontos"]


def proximo_ponto(vista, com_aruco, pontos):
    for chave, desc in pontos_necessarios(vista, com_aruco):
        if chave not in pontos:
            return chave, desc
    return None


# ------------------------------------------------------------------
# Escala
# ------------------------------------------------------------------
def _dicionario():
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICT))


def detetar_aruco(img_rgb, tamanho_mm):
    """Procura o marcador na foto. Devolve (mm_por_pixel, cantos) ou None.

    img_rgb: array numpy (altura, largura, 3). tamanho_mm: lado do quadrado
    preto do marcador, medido com régua depois de imprimir.
    """
    if cv2 is None:
        return None
    cinza = cv2.cvtColor(np.asarray(img_rgb), cv2.COLOR_RGB2GRAY)
    detetor = cv2.aruco.ArucoDetector(_dicionario(), cv2.aruco.DetectorParameters())
    cantos, ids, _ = detetor.detectMarkers(cinza)
    if ids is None:
        return None
    for c, i in zip(cantos, ids.flatten()):
        if i == ARUCO_ID:
            p = c.reshape(4, 2)
            lado_px = sum(_dist(p[k], p[(k + 1) % 4]) for k in range(4)) / 4.0
            return tamanho_mm / lado_px, [tuple(map(float, q)) for q in p]
    return None


def escala_manual(pa, pb, comprimento_mm):
    d = _dist(pa, pb)
    return comprimento_mm / d if d > 0 else None


def marcador_pdf(tamanho_mm=100):
    """PDF A4 com o marcador ArUco e uma régua de 100 mm para confirmar a impressão."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img = cv2.aruco.generateImageMarker(_dicionario(), ARUCO_ID, 600)
    A4 = (210.0, 297.0)
    fig = plt.figure(figsize=(A4[0] / 25.4, A4[1] / 25.4))
    x0 = (A4[0] - tamanho_mm) / 2.0
    y0 = 120.0
    ax = fig.add_axes([x0 / A4[0], y0 / A4[1], tamanho_mm / A4[0], tamanho_mm / A4[1]])
    ax.imshow(img, cmap="gray", interpolation="nearest", vmin=0, vmax=255)
    ax.axis("off")
    # régua de 100 mm
    fig.add_artist(plt.Line2D([30 / A4[0], 130 / A4[0]], [60 / A4[1], 60 / A4[1]], color="k", lw=1.5))
    for mm in range(0, 101, 10):
        x = (30 + mm) / A4[0]
        fig.add_artist(plt.Line2D([x, x], [60 / A4[1], (63 if mm % 50 else 66) / A4[1]], color="k", lw=1))
    fig.text(30 / A4[0], 52 / A4[1], "Esta linha deve medir 100 mm. Se não medir, imprime a 100% (sem 'ajustar à página').",
             fontsize=8)
    fig.text(0.5, 260 / A4[1], "Marcador de escala - almofada ergonómica", ha="center", fontsize=14)
    fig.text(0.5, 250 / A4[1],
             "Mede com uma régua o lado do quadrado preto e escreve esse valor na app.",
             ha="center", fontsize=9)
    fig.text(0.5, 243 / A4[1],
             "Frente: segura junto ao peito. Perfil: alguém segura-o encostado atrás da nuca, virado para a câmara.",
             ha="center", fontsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    return buf.getvalue()


# ------------------------------------------------------------------
# Medidas de uma foto
# ------------------------------------------------------------------
def medir_foto(vista, pontos, mm_px):
    """Medidas do corpo (mm) a partir dos pontos de UMA foto. Só devolve o
    que já for possível calcular com os pontos marcados."""
    m = {}
    p = pontos
    if not mm_px:
        return m
    if vista == "frente":
        if "ombro_esq" in p and "ombro_dir" in p:
            m["largura_ombros"] = _dist(p["ombro_esq"], p["ombro_dir"]) * mm_px
        if "cabeca_esq" in p and "cabeca_dir" in p:
            m["largura_cabeca"] = _dist(p["cabeca_esq"], p["cabeca_dir"]) * mm_px
        if "pescoco_esq" in p and "pescoco_dir" in p:
            m["largura_pescoco"] = _dist(p["pescoco_esq"], p["pescoco_dir"]) * mm_px
    elif vista == "perfil":
        if "occipital" in p and "c7" in p:
            m["comprimento_pescoco"] = _dist(p["occipital"], p["c7"]) * mm_px
        if "occipital" in p and "testa" in p:
            # na horizontal: é a medida que fica ao longo da aba quando se dorme de lado
            m["profundidade_cabeca"] = abs(p["testa"][0] - p["occipital"][0]) * mm_px
        if all(k in p for k in ("occipital", "nuca", "costas")):
            a, n, b = p["occipital"], p["nuca"], p["costas"]
            base = _dist(a, b)
            if base > 0:
                # distância do ponto mais fundo do pescoço à linha cabeça-costas
                cruz = abs((b[0] - a[0]) * (a[1] - n[1]) - (a[0] - n[0]) * (b[1] - a[1]))
                m["lordose_cervical"] = cruz / base * mm_px
                # posição da nuca ao longo da reta costas -> occipital (0 = costas, 1 = cabeça)
                t = ((n[0] - b[0]) * (a[0] - b[0]) + (n[1] - b[1]) * (a[1] - b[1])) / base ** 2
                m["_fracao_nuca"] = min(1.0, max(0.0, t))
                # quanto a cabeça está à frente das costas (lado da cara = lado da nuca)
                frente = 1.0 if n[0] >= b[0] else -1.0
                m["avanco_cabeca"] = max(0.0, (a[0] - b[0]) * frente * mm_px)
    return m


NOMES_MEDIDAS = {
    "largura_ombros": "Largura dos ombros",
    "largura_cabeca": "Largura da cabeça",
    "largura_pescoco": "Largura do pescoço",
    "comprimento_pescoco": "Comprimento do pescoço (nuca → C7)",
    "lordose_cervical": "Profundidade da curva do pescoço",
    "avanco_cabeca": "Avanço da cabeça em relação às costas",
    "profundidade_cabeca": "Profundidade da cabeça (nuca → testa)",
}


def combinar(lista):
    """Junta as medidas de várias fotos: {medida: (média, desvio, n)}."""
    valores = {}
    for m in lista:
        for k, v in m.items():
            valores.setdefault(k, []).append(v)
    out = {}
    for k, vs in valores.items():
        media = sum(vs) / len(vs)
        desvio = math.sqrt(sum((v - media) ** 2 for v in vs) / (len(vs) - 1)) if len(vs) > 1 else 0.0
        out[k] = (media, desvio, len(vs))
    return out


# ------------------------------------------------------------------
# Medidas do corpo -> parâmetros da almofada
# ------------------------------------------------------------------
def _ajustar(nome, v):
    lo, hi, passo = geo.LIMITES[nome]
    v = round(v / passo) * passo
    return int(min(hi, max(lo, v)))


def medidas_para_parametros(medidas):
    """medidas: {nome: valor_mm}. Devolve (P, notas). P tem só as medidas
    principais; o que faltar vem do preset Standard."""
    P = dict(geo.PRESETS["Standard"])
    P.setdefault("onda_nuca", geo.DEFAULTS["onda_nuca"])
    notas = []
    m = medidas

    cab_real = m.get("largura_cabeca", LARGURA_CABECA_PADRAO)   # largura da cabeça (orelha a orelha)

    # ---- alturas (não dependem das larguras) ----
    if "largura_ombros" in m:
        P["comprimento"] = m["largura_ombros"] + MARGEM_COMPRIMENTO
        P["altura_aba"] = (m["largura_ombros"] - cab_real) / 2.0 - AFUNDAMENTO_LADO
    if "avanco_cabeca" in m:
        P["altura_cabeca"] = BASE_CABECA + FATOR_AVANCO * m["avanco_cabeca"]
    if "lordose_cervical" in m:
        # Deitado de costas: as costas assentam no colchão (altura 0) e a nuca na
        # cavidade (altura_cabeca). À altura do pescoço, a reta costas->nuca está a
        # t * altura_cabeca; o rolo enche, por cima disso, a curva do pescoço.
        t = m.get("_fracao_nuca", FRACAO_NUCA_PADRAO)
        P["altura_cervical"] = t * P["altura_cabeca"] + FATOR_LORDOSE * m["lordose_cervical"]
    if "comprimento_pescoco" in m:
        P["profundidade"] = BASE_PROFUNDIDADE + m["comprimento_pescoco"]
    P = {k: _ajustar(k, v) for k, v in P.items()}

    # garantir as regras do geometria.validar (com nota quando corrigimos)
    aba_max = geo.LIMITES["altura_aba"][1]
    teto = aba_max - 10            # a aba tem de ficar 10 mm acima do rolo
    if P["altura_cervical"] > teto:
        P["altura_cervical"] = _ajustar("altura_cervical", teto)
        notas.append(f"Rolo cervical limitado a {teto} mm: a aba (máx. {aba_max} mm) tem de ficar 10 mm acima dele.")
    if P["altura_cervical"] < P["altura_cabeca"] + 25:
        novo = _ajustar("altura_cervical", min(teto, P["altura_cabeca"] + 25))
        if novo > P["altura_cervical"]:
            P["altura_cervical"] = novo
            notas.append("Rolo cervical subido para ficar 25 mm acima da cavidade da cabeça (mínimo da app).")
    if P["altura_cervical"] < P["altura_cabeca"] + 25:     # bateu no teto
        P["altura_cabeca"] = _ajustar("altura_cabeca", P["altura_cervical"] - 25)
        notas.append("Cavidade da cabeça baixada para ficar 25 mm abaixo do rolo cervical.")
    if P["altura_aba"] < P["altura_cervical"] + 10:
        P["altura_aba"] = _ajustar("altura_aba", P["altura_cervical"] + 10)
        notas.append("Aba subida para ficar 10 mm acima do rolo cervical.")
    P["onda_nuca"] = min(P["onda_nuca"], P["altura_cervical"] - P["altura_cabeca"] - 5)

    # ---- larguras ----
    # Deitado de costas só a parte de trás da cabeça entra na cavidade. A largura
    # da cavidade é medida a meia altura da parede (d = metade de aba - cavidade):
    # aí a cabeça ocupa a corda de um círculo com a sua largura, 2 * sqrt(d * (L - d)).
    d = (P["altura_aba"] - P["altura_cabeca"]) / 2.0
    corda = 2.0 * math.sqrt(d * (cab_real - d)) if d < cab_real / 2.0 else cab_real
    P["largura_cabeca"] = corda + FOLGA_CABECA
    if "largura_pescoco" in m:
        P["largura_pescoco"] = m["largura_pescoco"] + FOLGA_PESCOCO
    if P["largura_pescoco"] > P["largura_cabeca"]:
        P["largura_cabeca"] = P["largura_pescoco"]
        notas.append("Cavidade da cabeça alargada até à largura do canal do pescoço.")
    for k in ("largura_cabeca", "largura_pescoco"):
        P[k] = _ajustar(k, P[k])
    P["largura_pescoco"] = min(P["largura_pescoco"], P["largura_cabeca"])

    # Abas para dormir de lado: deitado de lado, a cabeça fica com a medida
    # nuca -> testa ao longo do comprimento da almofada.
    prof = m.get("profundidade_cabeca")
    aba_plana = FATOR_ABA * prof if prof else ABA_PLANA_PADRAO
    # a largura da cavidade é a meia altura da parede: a metade de cima da rampa
    # fica para fora dela (e já está quase à altura da aba)
    rampa = geo.DEFAULTS["flare_lateral"] / 2 + geo.DEFAULTS["raio_filete"]   # + arredondamento da ponta
    comp_abas = P["largura_cabeca"] + 2 * (rampa + aba_plana)
    if comp_abas > P["comprimento"]:
        P["comprimento"] = comp_abas
        notas.append(f"Comprimento aumentado para cada aba ter ~{aba_plana:.0f} mm planos para dormir de lado.")
    P["comprimento"] = _ajustar("comprimento", P["comprimento"])
    if (P["comprimento"] - P["largura_cabeca"]) / 2 < 90:
        P["comprimento"] = _ajustar("comprimento", P["largura_cabeca"] + 180 + 4)
        notas.append("Comprimento aumentado para deixar 90 mm de parede de cada lado da cabeça.")
    plana = (P["comprimento"] - P["largura_cabeca"]) / 2 - rampa
    if plana < aba_plana - 5:
        notas.append(f"Comprimento no máximo da app: cada aba fica só com ~{plana:.0f} mm planos "
                     f"(o ideal seriam {aba_plana:.0f} mm).")

    erros = geo.validar(P)
    if erros:
        notas += ["Ainda por resolver à mão: " + e for e in erros]
    return P, notas
