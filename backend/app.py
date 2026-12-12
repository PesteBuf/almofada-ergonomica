import json, sys, time, uuid
from pathlib import Path
import streamlit as st
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
import geometria as geo   # mesma geometria que o add-in do Fusion usa

try:                       # 3D interativo se o plotly estiver instalado
    import plotly.graph_objects as go
except ImportError:
    go = None

JOBS, OUTS = BASE / "jobs", BASE / "outputs"
JOBS.mkdir(exist_ok=True); OUTS.mkdir(exist_ok=True)
TIMEOUT_FILA = 900         # s à espera na fila antes de desistir
FINAIS = ("done", "error", "cancelled")
D0 = geo.DEFAULTS


def ler_status(job_id):
    try:
        return json.loads((JOBS / f"{job_id}.status.json").read_text(encoding="utf-8"))
    except Exception:
        return None


def escrever_status(job_id, **dados):
    caminho = JOBS / f"{job_id}.status.json"
    tmp = caminho.with_name(caminho.name + ".tmp")
    tmp.write_text(json.dumps(dict(dados, t=time.time()), ensure_ascii=False), encoding="utf-8")
    tmp.replace(caminho)   # escrita atómica, como no add-in


# ------------------------------------------------------------------
# Interface: parâmetros
# ------------------------------------------------------------------
st.set_page_config(page_title="Almofada ergonómica", layout="wide")
st.title("Almofada ergonómica personalizável")

FOTOS = "Das fotos (Medir por fotos)"
presets = dict(geo.PRESETS)
if "P_fotos" in st.session_state:          # vem da página "Medir por fotos"
    presets = {FOTOS: st.session_state["P_fotos"], **presets}
preset = st.sidebar.selectbox("Ponto de partida", list(presets))
base = presets[preset]
# muda as keys quando muda o preset (ou novas medidas) -> sliders repõem valores
k = preset + (str(st.session_state.get("P_fotos_versao", 0)) if preset == FOTOS else "")
if "P_fotos" not in st.session_state:
    st.sidebar.caption("Dica: usa a página **Medir por fotos** para preencher as medidas.")


def medida(nome, rotulo, sufixo):
    lo, hi, passo = geo.LIMITES[nome]
    return st.sidebar.slider(rotulo, lo, hi, base.get(nome, D0[nome]), passo, key=k + sufixo)


st.sidebar.header("Medidas (mm)")
P = {
    "comprimento":     medida("comprimento", "Comprimento (ombros)", "a"),
    "profundidade":    medida("profundidade", "Profundidade (cabeça→pescoço)", "b"),
    "altura_cabeca":   medida("altura_cabeca", "Altura cavidade da cabeça", "c"),
    "altura_cervical": medida("altura_cervical", "Altura rolo cervical", "d"),
    "altura_aba":      medida("altura_aba", "Altura da aba (lado da cabeça)", "e"),
    "largura_cabeca":  medida("largura_cabeca", "Largura da cavidade da cabeça", "f"),
    "largura_pescoco": medida("largura_pescoco", "Largura do canal do pescoço", "g"),
    "onda_nuca":       medida("onda_nuca", "Ombro da nuca", "h"),
}
with st.sidebar.expander("Avançado"):
    P["raio_filete"]      = st.slider("Raio de arredondamento", 0, 25, D0["raio_filete"])
    P["espessura_tecido"] = st.slider("Espessura da capa", 1, 5, D0["espessura_tecido"])
    P["flare_lateral"]    = st.slider("Transição meio → side sleep (largura)", 20, 200, D0["flare_lateral"], 5)
    P["raio_nariz"]       = st.slider("Arredondamento da frente das extensões", 10, 80, D0["raio_nariz"], 1)
    P["ombro_recuo"]      = st.slider("Espaço do ombro: recuo da base", 20, 160, D0["ombro_recuo"], 5)
    P["raio_fundo"]       = st.slider("Arredondado do fim (profundidade da curva)", 0, 120, D0["raio_fundo"], 1)
    P["abaulado_fundo"]   = st.slider("Abaulado do fim (centro mais saliente)", 0, 60, D0["abaulado_fundo"], 1)

erros = geo.validar(P)

# ------------------------------------------------------------------
# Pré-visualização (calculada com a MESMA geometria do CAD)
# ------------------------------------------------------------------
col1, col2 = st.columns([3, 2])
with col1:
    tab3d, tabperfil = st.tabs(["3D", "Perfil (cabeça → pescoço)"])
    secs = geo.superficie(P, n=31)
    X = [[p[2] for p in s] for s in secs]   # comprimento
    Y = [[p[0] for p in s] for s in secs]   # profundidade
    Z = [[p[1] for p in s] for s in secs]   # altura
    with tab3d:
        if go is not None:
            fig3 = go.Figure(go.Surface(x=X, y=Y, z=Z, colorscale="teal", showscale=False,
                                        contours_z=dict(show=True, usecolormap=True, project_z=False)))
            fig3.update_layout(scene=dict(aspectmode="data", xaxis_title="comprimento (mm)",
                                          yaxis_title="profundidade (mm)", zaxis_title="altura (mm)"),
                               margin=dict(l=0, r=0, t=0, b=0), height=480)
            st.plotly_chart(fig3, width="stretch")
        else:
            import numpy as np
            azim = st.slider("Rodar vista", -180, 180, -60, 5)
            fig = plt.figure(figsize=(8, 5))
            ax = fig.add_subplot(projection="3d")
            ax.plot_surface(np.array(X), np.array(Y), np.array(Z), cmap="viridis",
                            rstride=1, cstride=1, linewidth=0, antialiased=True)
            ax.view_init(elev=28, azim=azim)
            ax.set_box_aspect((np.ptp(X), np.ptp(Y), np.ptp(Z)))
            ax.set_xlabel("comprimento"); ax.set_ylabel("profundidade"); ax.set_zlabel("altura")
            st.pyplot(fig); plt.close(fig)
            st.caption("Para 3D interativo (rodar com o rato): `pip install plotly`")
        st.caption("Forma exterior aproximada: os filetes, a capa e o núcleo gyroid só aparecem no CAD.")
    with tabperfil:
        topo, piso = geo.perfis(P)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(*zip(*topo), marker="o", label="aba (lado)")
        ax.plot(*zip(*piso), "--", marker="o", label="meio")
        ax.fill_between(*zip(*topo), 0, alpha=.15)
        ax.set_aspect("equal"); ax.set_xlabel("mm"); ax.set_ylabel("mm"); ax.legend()
        st.pyplot(fig); plt.close(fig)
with col2:
    st.subheader("Resumo")
    st.json(P)
    corpo = st.session_state.get("medidas_fotos")
    if preset == FOTOS and corpo:
        st.subheader("Medidas do corpo (das fotos)")
        st.dataframe({"Medida": list(corpo), "mm": list(corpo.values())},
                     hide_index=True, width="stretch")

for e in erros:
    st.error(e)

# ------------------------------------------------------------------
# Pedido ao Fusion. O job fica em st.session_state, por isso mexer nos
# sliders durante a espera já não faz perder o pedido.
# ------------------------------------------------------------------
job = st.session_state.get("job")
resultado = st.session_state.get("resultado")
a_espera = job is not None and resultado is None

if st.button("Gerar CAD", type="primary", disabled=bool(erros) or a_espera):
    job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    # o núcleo gyroid é gerado aqui (o Python do Fusion não tem scipy/scikit-image)
    # e o add-in importa-o como malha para dentro da Capa_tecido
    try:
        import lattice_gyroid as lg
        pasta = OUTS / job_id
        pasta.mkdir(parents=True, exist_ok=True)
        barra = st.progress(0.0, text="A gerar o núcleo gyroid para o Fusion")
        lg.nucleo_para_fusion(P, pasta / "nucleo_gyroid_fusion.stl",
                              progresso=lambda p, m: barra.progress(min(float(p), 1.0), text=m))
        barra.empty()
    except ImportError:
        st.warning("Sem scipy/scikit-image: o CAD vai sair sem núcleo. Corre `pip install -r requirements.txt`.")
    (JOBS / f"{job_id}.job.json").write_text(json.dumps(P), encoding="utf-8")
    escrever_status(job_id, state="queued")
    st.session_state["job"] = {"id": job_id, "t0": time.time()}
    st.session_state["resultado"] = None
    st.rerun()


def _terminar(s):
    st.session_state["resultado"] = s
    st.rerun()


def acompanhar():
    job = st.session_state["job"]
    s = ler_status(job["id"]) or {"state": "queued"}
    estado = s.get("state")
    espera = int(time.time() - job["t0"])

    if estado == "queued" and espera > TIMEOUT_FILA:
        # marca como cancelado para o Fusion não o processar mais tarde
        s = {"state": "cancelled",
             "mensagem": "Ninguém pegou no pedido. O Fusion está aberto com o add-in ativo?"}
        escrever_status(job["id"], **s)
    if s.get("state") in FINAIS:
        _terminar(s)
        return

    if estado == "running":
        st.info(f"O Fusion está a gerar a almofada… ({espera} s)")
    else:
        st.warning(f"Na fila há {espera} s. O Fusion está aberto com o add-in ativo?")
    if st.button("Deixar de esperar"):
        if ler_status(job["id"]) and ler_status(job["id"]).get("state") == "queued":
            escrever_status(job["id"], state="cancelled", mensagem="Cancelado pelo utilizador.")
        _terminar({"state": "cancelled", "mensagem": "Cancelado pelo utilizador."})


_fragment = getattr(st, "fragment", None) or getattr(st, "experimental_fragment", None)

if a_espera:
    st.caption(f"Pedido {job['id']}")
    if _fragment is not None:
        _fragment(run_every=2)(acompanhar)()   # só esta parte atualiza de 2 em 2 s
    else:                                     # Streamlit antigo
        acompanhar()
        time.sleep(2)
        st.rerun()

if resultado:
    estado = resultado.get("state")
    if estado == "done":
        st.success(f"Pronto! Pedido {job['id']}: capa + núcleo gyroid "
                   f"({resultado.get('triangulos', 0):,} triângulos)".replace(",", " "))
        st.caption("O F3D tem a almofada completa (capa + núcleo). O STEP só tem a capa e a forma, "
                   "porque o formato STEP não guarda malhas: o núcleo para imprimir sai em STL, "
                   "na secção abaixo.")
        for aviso in resultado.get("avisos", []):
            st.warning(aviso)
        for nota in resultado.get("notas", []):
            st.info(nota)
        for nome, mime in (("almofada.step", "application/step"), ("almofada.f3d", "application/octet-stream")):
            f = OUTS / job["id"] / nome
            if f.exists():
                st.download_button(f"Descarregar {nome}", f.read_bytes(),
                                   file_name=f"almofada_{job['id']}_{nome}", mime=mime)
    elif estado == "error":
        st.error("Erro no Fusion:")
        st.code(resultado.get("mensagem", "Sem detalhes disponíveis."))
    else:
        st.warning(resultado.get("mensagem", "Pedido cancelado."))


# ------------------------------------------------------------------
# Núcleo imprimível em gyroid (STL): alternativa imprimível ao lattice
# de barras do Fusion (sem pontes nem peças soltas, células abertas).
# ------------------------------------------------------------------
st.divider()
st.subheader("Núcleo imprimível (gyroid)")
try:
    import lattice_gyroid as lg
except ImportError as e:
    lg = None
    st.info(f"Para gerar o núcleo instala as dependências: `pip install -r requirements.txt` ({e})")

if lg is not None:
    ESCALAS = {"1:1 (produto)": 1.0, "1:3 (protótipo)": 1 / 3, "1:4 (protótipo)": 0.25, "1:5 (protótipo)": 0.2}
    c0, c1, c2, c3 = st.columns(4)
    escala = ESCALAS[c0.selectbox("Escala", list(ESCALAS),
                                  help="Protótipo: a forma encolhe, mas as paredes ficam com pelo menos "
                                       f"{lg.PAREDE_MIN} mm para serem imprimíveis em FDM.")]
    prototipo = escala < 1
    lista_imp = list(lg.IMPRESSORAS)
    impressora = c1.selectbox("Impressora", lista_imp,
                              index=lista_imp.index("FDM comum (256×256×256)") if prototipo else 0)
    lista_mat = list(lg.MATERIAIS)
    material = c2.selectbox("Material", lista_mat,
                            index=lista_mat.index("TPU 95A filamento (FDM)") if prototipo else 0)
    resolucao = c3.select_slider("Detalhe da malha", options=[2.0, 1.5, 1.25, 1.0], value=1.25,
                                 format_func=lambda h: f"{h} mm", disabled=prototipo,
                                 help="Menor = superfície mais lisa, mas mais lento e ficheiros maiores. "
                                      "No protótipo é escolhido automaticamente.")
    Pe, oe = lg.escalar(P, dict(resolucao=resolucao), escala)
    n_l, n_p = lg.plano_de_corte(Pe, lg.IMPRESSORAS[impressora])
    R = oe.get("paredes", lg.RIGIDEZ)
    st.caption(f"{'Uma peça só' if n_l * n_p == 1 else f'Dividido em {n_l * n_p} peças'} "
               f"({Pe['comprimento']:.0f} × {Pe['profundidade']:.0f} mm). Paredes do gyroid: "
               f"{R['macio']:.1f} mm na cabeça, {R['medio']:.1f} mm nas abas, {R['firme']:.1f} mm no rolo "
               f"cervical; célula de {oe['celula']:.0f} mm. Valores iniciais, a calibrar com provetes.")

    with st.expander("Ver as zonas de rigidez (corte ao meio da almofada)"):
        img, esp, ext = lg.corte_central(P, escala=escala)
        fig, ax = plt.subplots(figsize=(8, 3))
        im = ax.imshow(esp, origin="lower", extent=ext, cmap="YlOrRd", alpha=0.45)
        ax.imshow(img.astype(float), origin="lower", extent=ext, cmap="Greys", alpha=img.astype(float) * 0.85)
        fig.colorbar(im, ax=ax, label="parede (mm)")
        ax.set_xlabel("profundidade (mm): rolo cervical → cabeça → fundo"); ax.set_ylabel("altura (mm)")
        ax.set_aspect("equal")
        st.pyplot(fig); plt.close(fig)

    if st.button("Gerar STL do núcleo", disabled=bool(erros)):
        barra = st.progress(0.0, text="A começar")
        r = lg.gerar(P, impressora, material, dict(resolucao=resolucao), escala=escala,
                     progresso=lambda p, m: barra.progress(min(float(p), 1.0), text=m))
        for p in r["pecas"]:
            p.pop("stl", None)                 # o zip já tem tudo; poupa memória
        st.session_state["gyroid"] = dict(r, P=dict(P), material=material)
        st.session_state["gyroid"]["escala_txt"] = next(k for k, v in ESCALAS.items() if v == escala)

    g = st.session_state.get("gyroid")
    if g:
        if g["P"] != P or g.get("escala") != escala:
            st.warning("As medidas mudaram depois de gerar este núcleo: volta a gerar.")
        for aviso in g["avisos"]:
            st.warning(aviso)
        st.table([{"peça": p["nome"],
                   "caixa (mm)": "×".join(f"{c:.0f}" for c in p["caixa_mm"]),
                   "massa (g)": round(p["massa_g"]),
                   "triângulos": f"{p['triangulos']:,}".replace(",", " ")} for p in g["pecas"]])
        st.caption(f"Total ≈ {g['massa_total_g']:.0f} g em {g['material']}, escala {g['escala_txt']}.")
        if g.get("escala", 1) < 1 and g["massa_total_g"] > 100:
            st.warning("Passa os 100 g de filamento permitidos por grupo: escolhe uma escala menor.")
        st.download_button("Descarregar STL do núcleo (.zip)", g["zip"],
                           file_name=f"nucleo_gyroid_{g['escala_txt'].split()[0].replace(':', '-')}.zip",
                           mime="application/zip")
