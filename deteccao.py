"""Medição por fotos, Fase 2: deteção automática dos pontos.

Fluxo:  foto -> MediaPipe Pose Landmarker (pontos do esqueleto + máscara da
        pessoa) -> silhueta -> pontos de medida -> os mesmos pontos que se
        marcavam à mão em medicao.VISTAS.

O modelo dá orelhas, nariz e ombros, mas não a nuca, a C7 nem os pontos
mais largos do contorno. Esses saem da silhueta, com geometria simples:
  frente  - ombros: ponto mais largo do contorno logo abaixo da articulação
            cabeça : ponto mais largo da cabeça, acima das orelhas
  perfil  - occipital: ponto mais recuado da cabeça
            testa    : ponto mais à frente da cabeça, acima dos olhos
            costas   : ponto mais recuado das costas, abaixo dos ombros
            nuca     : ponto mais fundo do contorno entre os dois anteriores
            c7       : bossa (ponto mais saliente) entre a nuca e as costas

Os pontos são uma sugestão: a página deixa corrigir cada um com um clique.
Este módulo não depende do Streamlit.
"""
import math
import urllib.request
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

try:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
except ImportError:
    mp = None

MODELO_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
              "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task")
MODELO = Path(__file__).resolve().parent / "modelos" / "pose_landmarker_heavy.task"

LADO_MAX = 1280            # px: as fotos grandes são reduzidas antes do modelo
LIMIAR_MASCARA = 0.5       # probabilidade mínima para um pixel ser "pessoa"
VISIBILIDADE_MIN = 0.5     # abaixo disto o ponto do modelo é pouco fiável

# índices do MediaPipe Pose (33 pontos)
NARIZ, OLHO_E, OLHO_D, ORELHA_E, ORELHA_D, OMBRO_E, OMBRO_D = 0, 2, 5, 7, 8, 11, 12

# ------------------------------------------------------------------
# Ajustes da geometria (frações de distâncias do próprio corpo).
# Mudar só aqui.
# ------------------------------------------------------------------
OMBRO_FAIXA = (-0.05, 0.22)   # frente: linhas onde procurar o ombro, em larguras de ombros abaixo da articulação
CABECA_FAIXA = (-0.70, 0.0)   # frente: linhas onde procurar a largura da cabeça, em distâncias entre orelhas
PESCOCO_FAIXA = (0.50, 0.90)  # frente: linhas onde procurar o pescoço, em frações (orelhas -> ombros)
OCCIPITAL_ATE = 0.35          # perfil: occipital até esta fração (orelha -> ombro) abaixo da orelha
COSTAS_FAIXA = (-0.10, 1.00)  # perfil: costas entre estas frações (orelha -> ombro) abaixo do ombro
C7_FRACAO = 0.40              # perfil: posição da C7 entre nuca e costas quando não há bossa clara
FOLHA_MARGEM = 0.08           # perfil: margem à volta da folha do marcador (fração do lado do marcador)
ABRIR_PERFIL = 0.20           # perfil: apaga saliências mais finas que esta fração (orelha -> ombro): mãos, dedos


class ErroDetecao(Exception):
    """A foto não deu para detetar os pontos (mensagem para o utilizador)."""


def disponivel():
    """(True, "") se a deteção pode correr; senão (False, motivo)."""
    if cv2 is None:
        return False, "Falta o OpenCV: `python -m pip install opencv-python`"
    if mp is None:
        return False, "Falta o MediaPipe: `python -m pip install mediapipe`"
    return True, ""


def garantir_modelo():
    """Descarrega o modelo (~30 MB) na primeira utilização. Devolve o caminho."""
    if MODELO.exists() and MODELO.stat().st_size > 1_000_000:
        return MODELO
    MODELO.parent.mkdir(parents=True, exist_ok=True)
    tmp = MODELO.with_suffix(".parcial")
    try:
        urllib.request.urlretrieve(MODELO_URL, tmp)
    except Exception as e:
        tmp.unlink(missing_ok=True)
        raise ErroDetecao(
            f"Não consegui descarregar o modelo de IA ({e}). Descarrega-o à mão de\n{MODELO_URL}\n"
            f"e guarda-o em {MODELO}") from e
    tmp.replace(MODELO)
    return MODELO


_detetor = None


def _modelo():
    global _detetor
    if _detetor is None:
        opcoes = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(garantir_modelo())),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            output_segmentation_masks=True,
        )
        _detetor = vision.PoseLandmarker.create_from_options(opcoes)
    return _detetor


def correr_modelo(img_rgb):
    """Corre o Pose Landmarker. Devolve (pontos, mascara):
    pontos  - array (33, 3) com x, y em pixels da foto original e a visibilidade
    mascara - array float (altura, largura) com a probabilidade de ser pessoa
    """
    ok, motivo = disponivel()
    if not ok:
        raise ErroDetecao(motivo)
    img = np.ascontiguousarray(np.asarray(img_rgb, dtype=np.uint8))
    alt, larg = img.shape[:2]
    s = min(1.0, LADO_MAX / float(max(alt, larg)))
    peq = cv2.resize(img, (round(larg * s), round(alt * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    res = _modelo().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(peq)))
    if not res.pose_landmarks:
        raise ErroDetecao("Não encontrei nenhuma pessoa na foto.")
    pts = np.array([[p.x * larg, p.y * alt, p.visibility if p.visibility is not None else 1.0]
                     for p in res.pose_landmarks[0]], dtype=float)
    if not res.segmentation_masks:
        raise ErroDetecao("O modelo não devolveu a silhueta.")
    masc = np.asarray(res.segmentation_masks[0].numpy_view(), dtype=np.float32)
    if masc.ndim == 3:
        masc = masc[..., 0]
    if masc.shape != (alt, larg):
        masc = cv2.resize(masc, (larg, alt), interpolation=cv2.INTER_LINEAR)
    return pts, masc


# ------------------------------------------------------------------
# Silhueta
# ------------------------------------------------------------------
def folha_do_marcador(cantos, margem=FOLHA_MARGEM):
    """Polígono (4 pontos, px) da folha A4 à volta do marcador, a partir dos
    4 cantos devolvidos pelo OpenCV (sup-esq, sup-dir, inf-dir, inf-esq).
    Usa a posição do marcador no PDF de medicao.marcador_pdf."""
    src = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    H = cv2.getPerspectiveTransform(src, np.float32(cantos))
    x0, x1, y0, y1 = -0.55 - margem, 1.55 + margem, -0.77 - margem, 2.20 + margem
    folha = np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]])
    return cv2.perspectiveTransform(folha, H)[0]


def silhueta(masc, sementes, excluir=None, abrir=3):
    """Máscara binária só com a pessoa: limiar, tira a zona `excluir`
    (polígono), apaga saliências mais finas que `abrir` px (mãos, dedos,
    madeixas), fica com a parte ligada às `sementes` e tapa buracos."""
    b = (masc >= LIMIAR_MASCARA).astype(np.uint8)
    if excluir is not None:
        cv2.fillPoly(b, [np.round(excluir).astype(np.int32)], 0)
    k = max(3, int(abrir) | 1)
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, rot = cv2.connectedComponents(b, connectivity=4)
    if n <= 1:
        raise ErroDetecao("A silhueta da pessoa ficou vazia.")
    alt, larg = b.shape
    escolha = None
    for x, y in sementes:
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < larg and 0 <= yi < alt and rot[yi, xi] > 0:
            escolha = rot[yi, xi]
            break
    if escolha is None:   # nenhuma semente dentro: a maior parte
        escolha = 1 + int(np.argmax(np.bincount(rot.ravel())[1:]))
    s = (rot == escolha).astype(np.uint8)
    # tapar buracos: tudo o que não é fundo ligado à borda passa a pessoa
    fundo = np.zeros((alt + 2, larg + 2), np.uint8)
    inv = (1 - s).copy()
    cv2.floodFill(inv, fundo, (0, 0), 2)
    s[inv == 1] = 1
    return s.astype(bool)


def _troco(linha, xc):
    """(esq, dir) do troço contínuo de `linha` (bool) que contém a coluna xc."""
    xc = int(round(xc))
    if not (0 <= xc < linha.size) or not linha[xc]:
        return None
    fora = np.flatnonzero(~linha)
    esq = fora[fora < xc]
    dir_ = fora[fora > xc]
    return (int(esq[-1]) + 1 if esq.size else 0,
            int(dir_[0]) - 1 if dir_.size else linha.size - 1)


def _faixa(sil, y0, y1):
    alt = sil.shape[0]
    return range(max(0, int(math.floor(y0))), min(alt, int(math.ceil(y1)) + 1))


def _mais_largo(sil, y0, y1, xc, lado):
    """Ponto do contorno mais afastado para `lado` (-1 esquerda, +1 direita)
    nas linhas y0..y1, no troço que contém a coluna xc."""
    melhor = None
    for y in _faixa(sil, y0, y1):
        t = _troco(sil[y], xc)
        if t is None:
            continue
        x = t[0] if lado < 0 else t[1]
        if melhor is None or x * lado > melhor[0] * lado:
            melhor = (float(x), float(y))
    return melhor


# ------------------------------------------------------------------
# Vista e pontos
# ------------------------------------------------------------------
def adivinhar_vista(pts):
    """'frente' se os ombros aparecem afastados na horizontal, senão 'perfil'."""
    dx = abs(pts[OMBRO_E, 0] - pts[OMBRO_D, 0])
    yo = (pts[OMBRO_E, 1] + pts[OMBRO_D, 1]) / 2.0
    dy = abs(yo - pts[NARIZ, 1])
    return "frente" if dy > 0 and dx / dy > 1.0 else "perfil"


def pontos_frente(sil, pts):
    p, avisos = {}, []
    if min(pts[OMBRO_E, 2], pts[OMBRO_D, 2]) < VISIBILIDADE_MIN:
        avisos.append("Ombros pouco visíveis: confirma os pontos dos ombros.")
    oy = (pts[OMBRO_E, 1] + pts[OMBRO_D, 1]) / 2.0
    ox = (pts[OMBRO_E, 0] + pts[OMBRO_D, 0]) / 2.0
    lo = abs(pts[OMBRO_E, 0] - pts[OMBRO_D, 0])
    lado_e = 1 if pts[OMBRO_E, 0] > pts[OMBRO_D, 0] else -1   # ombro esquerdo da pessoa na foto
    for chave, lado in (("ombro_esq", lado_e), ("ombro_dir", -lado_e)):
        q = _mais_largo(sil, oy + OMBRO_FAIXA[0] * lo, oy + OMBRO_FAIXA[1] * lo, ox, lado)
        if q:
            p[chave] = q

    if min(pts[ORELHA_E, 2], pts[ORELHA_D, 2]) < VISIBILIDADE_MIN:
        avisos.append("Orelhas pouco visíveis: confirma os pontos da cabeça.")
    ey = (pts[ORELHA_E, 1] + pts[ORELHA_D, 1]) / 2.0
    ex = (pts[ORELHA_E, 0] + pts[ORELHA_D, 0]) / 2.0
    le = abs(pts[ORELHA_E, 0] - pts[ORELHA_D, 0])
    if le > 0:
        lado_e = 1 if pts[ORELHA_E, 0] > pts[ORELHA_D, 0] else -1
        for chave, lado in (("cabeca_esq", lado_e), ("cabeca_dir", -lado_e)):
            q = _mais_largo(sil, ey + CABECA_FAIXA[0] * le, ey + CABECA_FAIXA[1] * le, ex, lado)
            if q:
                p[chave] = q

    # pescoço: a linha mais estreita entre o queixo e os ombros
    melhor = None
    for y in _faixa(sil, ey + PESCOCO_FAIXA[0] * (oy - ey), ey + PESCOCO_FAIXA[1] * (oy - ey)):
        t = _troco(sil[y], ox)
        if t and (melhor is None or t[1] - t[0] < melhor[1] - melhor[0]):
            melhor = (t[0], t[1], y)
    if melhor:
        lado_e = 1 if pts[OMBRO_E, 0] > pts[OMBRO_D, 0] else -1
        esq, dir_, y = melhor
        p["pescoco_esq"] = (float(dir_ if lado_e > 0 else esq), float(y))
        p["pescoco_dir"] = (float(esq if lado_e > 0 else dir_), float(y))
    else:
        avisos.append("Não encontrei o pescoço: marca-o à mão.")
    return p, avisos


def _contorno_costas(sil, pts):
    """Contorno de trás no perfil: para cada linha y, o x mais recuado do troço
    que contém o eixo do corpo. Devolve (ys, xs, sentido, orelha, ombro)."""
    orelha = pts[ORELHA_E] if pts[ORELHA_E, 2] >= pts[ORELHA_D, 2] else pts[ORELHA_D]
    ombro = pts[OMBRO_E] if pts[OMBRO_E, 2] >= pts[OMBRO_D, 2] else pts[OMBRO_D]
    frente = 1.0 if pts[NARIZ, 0] >= orelha[0] else -1.0    # para onde olha
    tras = -frente
    L = ombro[1] - orelha[1]
    if L <= 0:
        raise ErroDetecao("Pontos da cabeça e do ombro trocados: a pessoa está de pé e de lado?")
    linhas = np.flatnonzero(sil.any(axis=1))
    y_topo = linhas[0]
    y_fim = min(sil.shape[0] - 1, ombro[1] + COSTAS_FAIXA[1] * L)
    ys, xs = [], []
    for y in range(int(y_topo), int(y_fim) + 1):
        if y < orelha[1]:
            xc = orelha[0]
        elif y < ombro[1]:
            t = (y - orelha[1]) / L
            xc = orelha[0] + t * (ombro[0] - orelha[0])
        else:
            xc = ombro[0]
        tr = _troco(sil[y], xc)
        if tr is None:
            continue
        ys.append(y)
        xs.append(tr[0] if tras < 0 else tr[1])
    if len(ys) < 10:
        raise ErroDetecao("Não consegui seguir o contorno da cabeça e das costas.")
    ys, xs = np.array(ys, float), np.array(xs, float)
    k = max(1, int(0.03 * L))   # suavizar o contorno (cabelo, roupa)
    if k > 1:
        xs = np.convolve(np.pad(xs, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="same")[k:-k]
    return ys, xs, tras, orelha, ombro


def pontos_perfil(sil, pts):
    p, avisos = {}, []
    ys, xs, tras, orelha, ombro = _contorno_costas(sil, pts)
    if min(orelha[2], ombro[2]) < VISIBILIDADE_MIN:
        avisos.append("Orelha ou ombro pouco visíveis: confirma os pontos.")
    L = ombro[1] - orelha[1]
    u = xs * tras            # quanto maior, mais para trás

    sel = ys <= orelha[1] + OCCIPITAL_ATE * L
    if not sel.any():
        raise ErroDetecao("Não encontrei a parte de trás da cabeça.")
    io = int(np.flatnonzero(sel)[np.argmax(u[sel])])

    sel = (ys >= ombro[1] + COSTAS_FAIXA[0] * L) & (ys > ys[io])
    if not sel.any():
        raise ErroDetecao("As costas não aparecem na foto: enquadra até meio das costas.")
    ic = int(np.flatnonzero(sel)[np.argmax(u[sel])])
    if ys[-1] < ombro[1] + 0.5 * L:
        avisos.append("A foto corta as costas cedo: o ponto das costas pode estar alto demais.")

    # nuca: o ponto do contorno mais afastado (para dentro) da reta occipital-costas
    seg = np.arange(io, ic + 1)
    corda = u[io] + (u[ic] - u[io]) * (ys[seg] - ys[io]) / max(1e-9, ys[ic] - ys[io])
    fundo = corda - u[seg]
    inn = int(seg[np.argmax(fundo)])
    if fundo.max() <= 0:
        avisos.append("Não se vê curva no pescoço: confirma o ponto da nuca.")

    # C7: bossa entre a nuca e as costas (mais saliente que a reta nuca-costas)
    seg2 = np.arange(inn, ic + 1)
    corda2 = u[inn] + (u[ic] - u[inn]) * (ys[seg2] - ys[inn]) / max(1e-9, ys[ic] - ys[inn])
    bossa = u[seg2] - corda2
    if seg2.size > 2 and bossa.max() > 0.02 * L:
        i7 = int(seg2[np.argmax(bossa)])
    else:
        y7 = ys[inn] + C7_FRACAO * (ys[ic] - ys[inn])
        i7 = int(np.argmin(np.abs(ys - y7)))
        avisos.append("Base do pescoço (C7) estimada: confirma esse ponto.")

    for chave, i in (("occipital", io), ("nuca", inn), ("c7", i7), ("costas", ic)):
        p[chave] = (float(xs[i]), float(ys[i]))

    # testa: ponto mais à frente da cabeça, entre o topo e os olhos (o nariz fica abaixo)
    olhos = [i for i in (OLHO_E, OLHO_D) if pts[i, 2] >= VISIBILIDADE_MIN] or [OLHO_E, OLHO_D]
    y_olho = float(np.mean(pts[olhos, 1]))
    frente = -tras
    melhor = None
    for y in _faixa(sil, ys[0], y_olho):
        tr = _troco(sil[y], orelha[0])
        if tr is None:
            continue
        x = tr[1] if frente > 0 else tr[0]
        if melhor is None or x * frente > melhor[0] * frente:
            melhor = (float(x), float(y))
    if melhor:
        p["testa"] = melhor
    else:
        avisos.append("Não encontrei a testa: marca-a à mão.")
    return p, avisos


def pontos_de_mascara(masc, pts, vista=None, cantos_marcador=None):
    """Parte geométrica, separada do modelo para poder ser testada sozinha."""
    vista = vista or adivinhar_vista(pts)
    excluir = None
    if vista == "perfil" and cantos_marcador is not None:
        excluir = folha_do_marcador(cantos_marcador)   # tira a mão de quem segura a folha
    sementes = [pts[i, :2] for i in (OMBRO_E, OMBRO_D, ORELHA_E, ORELHA_D, NARIZ)]
    abrir = 3
    if vista == "perfil":
        L = abs(pts[[OMBRO_E, OMBRO_D], 1].mean() - pts[[ORELHA_E, ORELHA_D], 1].mean())
        abrir = ABRIR_PERFIL * L
    sil = silhueta(masc, sementes, excluir, abrir)
    if vista == "frente":
        p, avisos = pontos_frente(sil, pts)
    else:
        p, avisos = pontos_perfil(sil, pts)
    return {"vista": vista, "pontos": p, "avisos": avisos}


def detetar(img_rgb, vista=None, cantos_marcador=None):
    """Deteta os pontos de medida numa foto.

    vista: 'frente', 'perfil' ou None (adivinha).
    cantos_marcador: os 4 cantos do ArUco (de medicao.detetar_aruco), se houver.
    Devolve {"vista", "pontos": {chave: (x, y)}, "avisos": [texto]}.
    Lança ErroDetecao quando a foto não serve.
    """
    pts, masc = correr_modelo(img_rgb)
    return pontos_de_mascara(masc, pts, vista, cantos_marcador)
