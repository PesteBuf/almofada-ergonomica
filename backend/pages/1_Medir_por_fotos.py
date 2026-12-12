import io, sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

BASE = Path(__file__).resolve().parent.parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
import geometria as geo
import medicao as med
import deteccao as det

st.set_page_config(page_title="Medir por fotos", layout="wide")
st.title("Medir por fotos")
st.caption("Duas fotografias (frente e perfil) com um marcador de escala dão as medidas do corpo; "
           "a app converte-as numa sugestão de medidas para a almofada.")

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
except ImportError:
    st.error("Falta um componente. No terminal, corre:\n\n"
             "`python -m pip install streamlit-image-coordinates opencv-python`\n\n"
             "e reinicia a app.")
    st.stop()

LARG_MAX = 720          # largura máxima da foto no ecrã (px)
CORES = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4"]

estado_fotos = st.session_state.setdefault("fotos", {})

# ------------------------------------------------------------------
# Instruções e marcador
# ------------------------------------------------------------------
st.subheader("1. Preparar as fotos")
c_frente, c_perfil, c_escala = st.columns(3)
with c_frente.container(border=True):
    st.markdown("**Foto de frente**")
    st.markdown("- De pé, braços caídos, a olhar em frente.\n"
                "- Câmara à altura do pescoço, a 1,5–2 m.\n"
                "- Marcador seguro junto ao peito.")
with c_perfil.container(border=True):
    st.markdown("**Foto de perfil**")
    st.markdown("- De lado para a câmara, postura natural.\n"
                "- Não é preciso encostar à parede.\n"
                "- Alguém segura o marcador atrás da nuca e das costas, virado para a câmara.")
with c_escala.container(border=True):
    st.markdown("**Marcador de escala**")
    tam = st.number_input("Lado do quadrado preto, medido depois de imprimir (mm)", 20.0, 300.0,
                          float(st.session_state.get("aruco_mm", 100.0)), 0.5,
                          help="Mede com uma régua: se a impressora reduziu a folha, as medidas acertam na mesma.")
    st.session_state["aruco_mm"] = tam
    if med.cv2 is not None:
        st.download_button("Descarregar marcador (PDF A4)", med.marcador_pdf(100),
                           file_name="marcador_escala_100mm.pdf", mime="application/pdf",
                           width="stretch")
    else:
        st.warning("Sem OpenCV não há deteção automática do marcador: "
                   "`python -m pip install opencv-python`")
st.caption("O marcador tem de estar à mesma distância da câmara que o corpo: colado na parede do fundo "
           "fica mais longe e as medidas saem erradas. Sem marcador, marca-se um objeto de medida conhecida "
           "(folha A4 = 210 mm). Cabelo apanhado e roupa justa nos ombros ajudam; várias fotos de cada vista "
           "dão uma média. As fotos ficam só na memória desta sessão e não são gravadas no disco.")

tam_aruco = st.session_state.get("aruco_mm", 100.0)

st.subheader("2. Carregar as fotos")
ficheiros = st.file_uploader("Fotos de frente e de perfil (JPG ou PNG)", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True)
if not ficheiros:
    st.info("Carrega pelo menos uma foto de frente e uma de perfil para continuar.")
    st.stop()


@st.cache_data(show_spinner=False, max_entries=20)
def carregar(dados):
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(dados))).convert("RGB")
    return np.asarray(im)


@st.cache_data(show_spinner="A procurar o marcador…", max_entries=40)
def procurar_aruco(dados, tamanho):
    return med.detetar_aruco(carregar(dados), tamanho)


DET_OK, DET_MOTIVO = det.disponivel()


@st.cache_resource(show_spinner="A preparar o modelo de IA (≈30 MB, só da primeira vez)…")
def preparar_modelo():
    det.garantir_modelo()
    return True


@st.cache_data(show_spinner="A detetar os pontos…", max_entries=40)
def detetar_auto(dados, vista, cantos):
    try:
        return det.detetar(carregar(dados), vista, cantos)
    except det.ErroDetecao as e:
        return {"erro": str(e)}


def aplicar_auto(f, est, vista=None):
    """Põe na foto os pontos detetados (mantém os pontos de referência)."""
    aruco = procurar_aruco(f.getvalue(), tam_aruco)
    res = detetar_auto(f.getvalue(), vista, aruco[1] if aruco else None)
    est["auto"] = res
    if "erro" in res:
        return
    est["vista"] = res["vista"]
    est["pontos"] = {k: v for k, v in est["pontos"].items() if k.startswith("ref_")}
    est["pontos"].update(res["pontos"])


def fid_de(f):
    return f"{f.name}-{f.size}"


def escala_da_foto(est, aruco):
    if aruco:
        return aruco[0]
    p = est["pontos"]
    if "ref_a" in p and "ref_b" in p:
        return med.escala_manual(p["ref_a"], p["ref_b"], est["ref_mm"])
    return None


def medidas_da_foto(f):
    est = estado_fotos.get(fid_de(f))
    if not est:
        return {}
    aruco = procurar_aruco(f.getvalue(), tam_aruco)
    return med.medir_foto(est["vista"], est["pontos"], escala_da_foto(est, aruco))


# ------------------------------------------------------------------
# Escolher foto
# ------------------------------------------------------------------
auto = st.toggle("Detetar os pontos automaticamente (IA)", value=DET_OK, disabled=not DET_OK,
                 help="O MediaPipe encontra a pessoa na foto; a nuca, a C7 e os pontos mais largos "
                      "saem do contorno da silhueta. Depois podes corrigir qualquer ponto com um clique.")
if not DET_OK:
    st.caption(f"{DET_MOTIVO} e reinicia a app. Até lá, marca os pontos à mão.")
if auto:
    try:
        preparar_modelo()
    except det.ErroDetecao as e:
        st.error(str(e))
        auto = False

for f in ficheiros:
    est_f = estado_fotos.setdefault(fid_de(f), {"vista": "frente", "pontos": {}, "ultimo": None,
                                                "ref_mm": 210.0, "auto": None})
    sem_pontos = not any(not k.startswith("ref_") for k in est_f["pontos"])
    if auto and est_f.get("auto") is None and sem_pontos:
        aplicar_auto(f, est_f)


def rotulo(i):
    f = ficheiros[i]; est = estado_fotos[fid_de(f)]
    aruco = procurar_aruco(f.getvalue(), tam_aruco)
    feita = med.proximo_ponto(est["vista"], bool(aruco), est["pontos"]) is None
    return f"{f.name} · {med.VISTAS[est['vista']]['nome']} · {'concluída' if feita else 'por marcar'}"


st.subheader("3. Confirmar os pontos" if auto else "3. Marcar os pontos")
i = st.selectbox("Foto", range(len(ficheiros)), format_func=rotulo)
f = ficheiros[i]
fid = fid_de(f)
est = estado_fotos[fid]
img = carregar(f.getvalue())
aruco = procurar_aruco(f.getvalue(), tam_aruco)
alt, larg = img.shape[:2]

col_img, col_ctrl = st.columns([3, 2])

with col_ctrl:
    vistas = list(med.VISTAS)
    nova = st.radio("Vista", vistas, index=vistas.index(est["vista"]), horizontal=True,
                    format_func=lambda v: med.VISTAS[v]["nome"], key=f"vista_{fid}")
    if nova != est["vista"]:
        est["vista"] = nova
        est["pontos"] = {k: v for k, v in est["pontos"].items() if k.startswith("ref_")}
        if auto:
            aplicar_auto(f, est, nova)
        st.rerun()

    res_auto = est.get("auto") if auto else None
    if res_auto and "erro" in res_auto:
        st.warning(f"Deteção automática falhou: {res_auto['erro']} Marca os pontos à mão.")
    elif res_auto:
        st.caption("Pontos detetados automaticamente. Confirma-os na foto; se algum estiver fora, "
                   "escolhe-o em *Corrigir um ponto* e clica no sítio certo.")
        for aviso in res_auto["avisos"]:
            st.warning(aviso)

    if aruco:
        st.success(f"Marcador detetado: {aruco[0]:.3f} mm por pixel")
    else:
        st.info("Marcador não encontrado: marca as duas pontas de um objeto de medida conhecida.")
        est["ref_mm"] = st.number_input("Comprimento real do objeto (mm)", 10.0, 2000.0,
                                        float(est["ref_mm"]), 1.0, key=f"ref_{fid}",
                                        help="Folha A4: 210 mm (lado curto) ou 297 mm (lado comprido).")

    necessarios = med.pontos_necessarios(est["vista"], bool(aruco))
    prox = med.proximo_ponto(est["vista"], bool(aruco), est["pontos"])
    feitos = sum(1 for k, _ in necessarios if k in est["pontos"])
    st.progress(feitos / max(1, len(necessarios)),
                text=f"{feitos} de {len(necessarios)} pontos marcados")
    if prox:
        n = [k for k, _ in necessarios].index(prox[0]) + 1
        with st.container(border=True):
            st.markdown(f"**Ponto {n}:** clica na foto em")
            st.markdown(prox[1])
    else:
        st.success("Todos os pontos marcados nesta foto.")

    corrigir = None
    if not prox:
        nomes = {k: f"{n}. {d.split(':')[0]}" for n, (k, d) in enumerate(necessarios, 1)}
        corrigir = st.selectbox("Corrigir um ponto", [None] + list(nomes), key=f"corr_{fid}",
                                format_func=lambda k: "— nenhum —" if k is None else nomes[k],
                                help="Escolhe o ponto e clica na foto onde ele devia estar.")

    b1, b2, b3 = st.columns(3)
    if b1.button("Desfazer último", width="stretch", disabled=not est["pontos"]):
        for k, _ in reversed(necessarios):
            if k in est["pontos"]:
                del est["pontos"][k]
                break
        st.rerun()
    if b2.button("Recomeçar foto", width="stretch", disabled=not est["pontos"]):
        est["pontos"] = {}
        st.rerun()
    if b3.button("Detetar de novo", width="stretch", disabled=not auto):
        aplicar_auto(f, est, est["vista"])
        st.rerun()

    m = med.medir_foto(est["vista"], est["pontos"], escala_da_foto(est, aruco))
    m = {k: v for k, v in m.items() if k in med.NOMES_MEDIDAS}   # sem valores internos (_...)
    if m:
        st.markdown("**Medidas desta foto**")
        st.dataframe({"Medida": [med.NOMES_MEDIDAS[k] for k in m],
                      "mm": [round(v) for v in m.values()]}, hide_index=True, width="stretch")

with col_img:
    # desenha os pontos já marcados numa cópia reduzida da foto
    larg_ecra = min(LARG_MAX, larg)
    s = larg_ecra / float(larg)
    vis = Image.fromarray(img).resize((larg_ecra, int(alt * s)))
    d = ImageDraw.Draw(vis)
    if aruco:
        d.polygon([(x * s, y * s) for x, y in aruco[1]], outline="#00ff00", width=3)
    ordem = [k for k, _ in necessarios]
    pares = [("ref_a", "ref_b"), ("ombro_esq", "ombro_dir"), ("cabeca_esq", "cabeca_dir"), ("pescoco_esq", "pescoco_dir"),
             ("occipital", "costas"), ("occipital", "c7"), ("occipital", "testa")]
    for a, b in pares:
        if a in est["pontos"] and b in est["pontos"]:
            (xa, ya), (xb, yb) = est["pontos"][a], est["pontos"][b]
            d.line([(xa * s, ya * s), (xb * s, yb * s)], fill="#ffffff", width=2)
    for k, (x, y) in est["pontos"].items():
        n = ordem.index(k) if k in ordem else 0
        cor = CORES[n % len(CORES)]
        r = 6
        d.ellipse([x * s - r, y * s - r, x * s + r, y * s + r], fill=cor, outline="white", width=2)
        d.text((x * s + 9, y * s - 8), str(n + 1), fill=cor, stroke_width=2, stroke_fill="white")

    clique = streamlit_image_coordinates(vis, key=f"img_{fid}", width=larg_ecra, cursor="crosshair")
    alvo = prox[0] if prox else corrigir
    if clique and alvo:
        marca = (clique.get("unix_time"), clique["x"], clique["y"])
        if marca != est["ultimo"]:
            est["ultimo"] = marca
            esc_x = larg / float(clique.get("width") or larg_ecra)
            esc_y = alt / float(clique.get("height") or int(alt * s))
            est["pontos"][alvo] = (clique["x"] * esc_x, clique["y"] * esc_y)
            st.rerun()
    elif clique:
        est["ultimo"] = (clique.get("unix_time"), clique["x"], clique["y"])

# ------------------------------------------------------------------
# Resumo de todas as fotos -> parâmetros da almofada
# ------------------------------------------------------------------
st.divider()
st.subheader("4. Resultado")
todas = [medidas_da_foto(f) for f in ficheiros]
comb_todas = med.combinar([m for m in todas if m])
comb = {k: v for k, v in comb_todas.items() if k in med.NOMES_MEDIDAS}   # só para mostrar
if not comb:
    st.info("Marca os pontos em pelo menos uma foto para ver as medidas.")
    st.stop()

col_corpo, col_almofada = st.columns(2)
col_corpo.markdown("**Medidas do corpo** (média de todas as fotos)")
col_corpo.dataframe({
    "Medida": [med.NOMES_MEDIDAS[k] for k in comb],
    "Média (mm)": [round(v[0]) for v in comb.values()],
    "Variação (± mm)": [f"{v[1]:.0f}" if v[2] > 1 else "–" for v in comb.values()],
    "Fotos": [v[2] for v in comb.values()],
}, hide_index=True, width="stretch")
for k, (media, desvio, n) in comb.items():
    if n > 1 and desvio > 10:
        st.warning(f"{med.NOMES_MEDIDAS[k]}: as fotos diferem ±{desvio:.0f} mm. "
                   "Confirma os pontos ou tira outra foto.")
faltam = [med.NOMES_MEDIDAS[k] for k in med.NOMES_MEDIDAS if k not in comb]
if faltam:
    st.caption("Ainda sem medida (fica o valor do preset Standard): " + ", ".join(faltam))

P, notas = med.medidas_para_parametros({k: v[0] for k, v in comb_todas.items()})
std = geo.PRESETS["Standard"]
NOMES_P = {"comprimento": "Comprimento", "profundidade": "Profundidade",
           "altura_cabeca": "Altura da cavidade da cabeça", "altura_cervical": "Altura do rolo cervical",
           "altura_aba": "Altura da aba", "largura_cabeca": "Largura do apoio da cabeça",
           "largura_pescoco": "Largura do canal do pescoço",
           "onda_nuca": "Ombro da nuca"}
col_almofada.markdown("**Almofada sugerida**")
col_almofada.dataframe({
    "Parâmetro": [NOMES_P.get(k, k) for k in P],
    "Sugerido (mm)": list(P.values()),
    "Standard (mm)": [std.get(k, geo.DEFAULTS[k]) for k in P],
}, hide_index=True, width="stretch")
for nota in notas:
    st.info(nota)
st.caption("A conversão medidas → almofada usa valores iniciais a calibrar com testes "
           "(constantes no início do medicao.py).")

if st.button("Usar estas medidas na almofada", type="primary"):
    st.session_state["P_fotos"] = P
    st.session_state["P_fotos_versao"] = st.session_state.get("P_fotos_versao", 0) + 1
    st.switch_page("app.py")
