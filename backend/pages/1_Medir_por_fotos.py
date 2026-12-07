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

st.set_page_config(page_title="Medir por fotos", layout="wide")
st.title("📷 Medir por fotos")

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
with st.expander("Como tirar as fotos", expanded=not estado_fotos):
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(
            "- **Frente**: de pé, braços caídos, olhar em frente. Câmara à altura do pescoço, a 1,5–2 m.\n"
            "- **Perfil**: de pé, postura natural, olhar em frente, de lado para a câmara. Não é preciso encostar à parede.\n"
            "- Cabelo apanhado e roupa justa nos ombros. Podes usar **várias fotos** de cada vista: a app faz a média.\n"
            "- **Escala**: o marcador tem de estar **à mesma distância da câmara que o corpo** "
            "(frente: seguro junto ao peito; perfil: **alguém segura-o encostado atrás da nuca e das costas, virado para a câmara**, "
            "para ficar no plano do meio do corpo. Colado na parede do fundo fica mais longe e as medidas saem erradas). "
            "Sem marcador, podes marcar as duas pontas de um objeto de medida conhecida (ex.: folha A4 = 210 mm).\n"
            "- 🔒 As fotos ficam só na memória desta sessão: não são gravadas no disco."
        )
    with c2:
        tam = st.number_input("Lado do quadrado preto do marcador impresso (mm)", 20.0, 300.0,
                              float(st.session_state.get("aruco_mm", 100.0)), 0.5,
                              help="Mede com uma régua depois de imprimir.")
        st.session_state["aruco_mm"] = tam
        if med.cv2 is not None:
            st.download_button("Descarregar marcador (PDF A4)", med.marcador_pdf(100),
                               file_name="marcador_escala_100mm.pdf", mime="application/pdf")
        else:
            st.warning("Sem OpenCV não há deteção automática do marcador: "
                       "`python -m pip install opencv-python`")

tam_aruco = st.session_state.get("aruco_mm", 100.0)

ficheiros = st.file_uploader("Fotos (frente e/ou perfil)", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True)
if not ficheiros:
    st.info("Carrega pelo menos uma foto de frente e uma de perfil.")
    st.stop()


@st.cache_data(show_spinner=False, max_entries=20)
def carregar(dados):
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(dados))).convert("RGB")
    return np.asarray(im)


@st.cache_data(show_spinner="A procurar o marcador…", max_entries=40)
def procurar_aruco(dados, tamanho):
    return med.detetar_aruco(carregar(dados), tamanho)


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
for f in ficheiros:
    estado_fotos.setdefault(fid_de(f), {"vista": "frente", "pontos": {}, "ultimo": None, "ref_mm": 210.0})


def rotulo(i):
    f = ficheiros[i]; est = estado_fotos[fid_de(f)]
    aruco = procurar_aruco(f.getvalue(), tam_aruco)
    feita = med.proximo_ponto(est["vista"], bool(aruco), est["pontos"]) is None
    return f"{'✅' if feita else '✏️'} {f.name} ({med.VISTAS[est['vista']]['nome']})"


i = st.selectbox("Foto a marcar", range(len(ficheiros)), format_func=rotulo)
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
        st.rerun()

    if aruco:
        st.success(f"Marcador detetado: {aruco[0]:.3f} mm por pixel")
    else:
        st.info("Marcador não encontrado: marca as duas pontas de um objeto de medida conhecida.")
        est["ref_mm"] = st.number_input("Comprimento real do objeto (mm)", 10.0, 2000.0,
                                        float(est["ref_mm"]), 1.0, key=f"ref_{fid}",
                                        help="Folha A4: 210 mm (lado curto) ou 297 mm (lado comprido).")

    necessarios = med.pontos_necessarios(est["vista"], bool(aruco))
    prox = med.proximo_ponto(est["vista"], bool(aruco), est["pontos"])
    if prox:
        n = [k for k, _ in necessarios].index(prox[0]) + 1
        st.markdown(f"#### 👉 Ponto {n} de {len(necessarios)}\n**Clica na foto:** {prox[1]}")
    else:
        st.success("Todos os pontos marcados nesta foto.")

    b1, b2 = st.columns(2)
    if b1.button("↩️ Desfazer último", use_container_width=True, disabled=not est["pontos"]):
        for k, _ in reversed(necessarios):
            if k in est["pontos"]:
                del est["pontos"][k]
                break
        st.rerun()
    if b2.button("🗑️ Recomeçar foto", use_container_width=True, disabled=not est["pontos"]):
        est["pontos"] = {}
        st.rerun()

    m = med.medir_foto(est["vista"], est["pontos"], escala_da_foto(est, aruco))
    if m:
        st.markdown("**Medidas desta foto**")
        st.table({"Medida": [med.NOMES_MEDIDAS[k] for k in m],
                  "mm": [f"{v:.0f}" for v in m.values()]})

with col_img:
    # desenha os pontos já marcados numa cópia reduzida da foto
    larg_ecra = min(LARG_MAX, larg)
    s = larg_ecra / float(larg)
    vis = Image.fromarray(img).resize((larg_ecra, int(alt * s)))
    d = ImageDraw.Draw(vis)
    if aruco:
        d.polygon([(x * s, y * s) for x, y in aruco[1]], outline="#00ff00", width=3)
    ordem = [k for k, _ in necessarios]
    pares = [("ref_a", "ref_b"), ("ombro_esq", "ombro_dir"), ("cabeca_esq", "cabeca_dir"),
             ("occipital", "costas"), ("occipital", "c7")]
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
    if clique and prox:
        marca = (clique.get("unix_time"), clique["x"], clique["y"])
        if marca != est["ultimo"]:
            est["ultimo"] = marca
            esc_x = larg / float(clique.get("width") or larg_ecra)
            esc_y = alt / float(clique.get("height") or int(alt * s))
            est["pontos"][prox[0]] = (clique["x"] * esc_x, clique["y"] * esc_y)
            st.rerun()
    elif clique:
        est["ultimo"] = (clique.get("unix_time"), clique["x"], clique["y"])

# ------------------------------------------------------------------
# Resumo de todas as fotos -> parâmetros da almofada
# ------------------------------------------------------------------
st.divider()
st.subheader("Resumo de todas as fotos")
todas = [medidas_da_foto(f) for f in ficheiros]
comb = med.combinar([m for m in todas if m])
if not comb:
    st.info("Marca os pontos em pelo menos uma foto para ver as medidas.")
    st.stop()

st.table({
    "Medida": [med.NOMES_MEDIDAS[k] for k in comb],
    "Média (mm)": [f"{v[0]:.0f}" for v in comb.values()],
    "Variação entre fotos (± mm)": [f"{v[1]:.0f}" if v[2] > 1 else "–" for v in comb.values()],
    "Nº de fotos": [v[2] for v in comb.values()],
})
for k, (media, desvio, n) in comb.items():
    if n > 1 and desvio > 10:
        st.warning(f"{med.NOMES_MEDIDAS[k]}: as fotos diferem ±{desvio:.0f} mm. "
                   "Confirma os pontos ou tira outra foto.")
faltam = [med.NOMES_MEDIDAS[k] for k in med.NOMES_MEDIDAS if k not in comb]
if faltam:
    st.caption("Ainda sem medida (fica o valor do preset Standard): " + ", ".join(faltam))

P, notas = med.medidas_para_parametros({k: v[0] for k, v in comb.items()})
std = geo.PRESETS["Standard"]
st.markdown("**Almofada sugerida**")
st.table({
    "Parâmetro": list(P),
    "Sugerido (mm)": list(P.values()),
    "Standard (mm)": [std.get(k, geo.DEFAULTS[k]) for k in P],
})
for nota in notas:
    st.info(nota)
st.caption("A conversão medidas → almofada usa valores iniciais a calibrar com testes "
           "(constantes no início do medicao.py).")

if st.button("✅ Usar estas medidas na almofada", type="primary"):
    st.session_state["P_fotos"] = P
    st.session_state["P_fotos_versao"] = st.session_state.get("P_fotos_versao", 0) + 1
    st.switch_page("app.py")
