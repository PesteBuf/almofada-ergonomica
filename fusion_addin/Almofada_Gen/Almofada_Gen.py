import adsk.core, adsk.fusion, traceback, json, os, sys, threading, time, importlib

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", ".."))
JOBS = os.path.join(BASE, "jobs")
OUTS = os.path.join(BASE, "outputs")
NUCLEO_STL = "nucleo_gyroid_fusion.stl"   # escrito pela app em outputs/<job>/
EVENT_ID = "AlmofadaJobEvent"

# geometria.py (na raiz do projeto) é partilhado com a app Streamlit
if BASE not in sys.path:
    sys.path.insert(0, BASE)
import geometria

_handlers = []
_stop_evt = threading.Event()
_ocupado = threading.Event()     # True enquanto o Fusion está a gerar
_thread = None
_app = None
_event = None


def cm(v):
    return v / 10.0


# ------------------------------------------------------------------
# GERACAO
# ------------------------------------------------------------------
def gerar(P, pasta_saida):
    """Gera a almofada e exporta. Devolve (n_triangulos_do_nucleo, avisos, notas)."""
    avisos = []
    notas = []

    # validação rápida ANTES do trabalho pesado no Fusion
    erros = geometria.validar(P)
    if erros:
        raise ValueError("Parâmetros inválidos:\n- " + "\n- ".join(erros))

    app = adsk.core.Application.get()
    doc = app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
    try:
        design = adsk.fusion.Design.cast(app.activeProduct)
        design.designType = adsk.fusion.DesignTypes.DirectDesignType
        root = design.rootComponent
        tbm = adsk.fusion.TemporaryBRepManager.get()

        # 1) corpo por LOFT: uma secção (x,y) a cada z
        planos = root.constructionPlanes
        lofts = root.features.loftFeatures
        li = lofts.createInput(adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
        for z in geometria.posicoes_z(P):
            pin = planos.createInput()
            pin.setByOffset(root.xYConstructionPlane, adsk.core.ValueInput.createByReal(cm(z)))
            pl = planos.add(pin)
            sk = root.sketches.add(pl)

            def sp(x, y, z=z, sk=sk):
                return sk.modelToSketchSpace(adsk.core.Point3D.create(cm(x), cm(y), cm(z)))

            pts = geometria.secao(z, P)
            col = adsk.core.ObjectCollection.create()
            for x, y in pts:
                col.add(sp(x, y))
            spl = sk.sketchCurves.sketchFittedSplines.add(col)
            linhas = sk.sketchCurves.sketchLines
            if pts[-1][1] < 0.01:
                linhas.addByTwoPoints(spl.endSketchPoint, spl.startSketchPoint)
            else:
                l1 = linhas.addByTwoPoints(spl.endSketchPoint, sp(pts[-1][0], 0))
                linhas.addByTwoPoints(l1.endSketchPoint, spl.startSketchPoint)
            li.loftSections.add(sk.profiles.item(0))
        li.isSolid = True
        corpo = lofts.add(li).bodies.item(0)

        # 2) filetes; tenta raios menores se falhar e REGISTA o que aconteceu
        def filetar(raios):
            for r in raios:
                if r <= 0:
                    return None
                try:
                    # só as arestas visíveis: as costuras do fundo (assentes no chão,
                    # onde a superfície chega quase tangente à base) não admitem
                    # filete e faziam falhar o pedido inteiro
                    arestas = adsk.core.ObjectCollection.create()
                    for ed in corpo.edges:
                        if ed.boundingBox.maxPoint.y > cm(1.0):
                            arestas.add(ed)
                    if arestas.count == 0:
                        return None
                    fi = root.features.filletFeatures.createInput()
                    fi.addConstantRadiusEdgeSet(
                        arestas, adsk.core.ValueInput.createByReal(cm(r)), True)
                    root.features.filletFeatures.add(fi)
                    return r
                except:
                    continue
            return None

        # a curva da frente das pontas tem zonas mais apertadas do que o raio
        # pedido: procura-se o MAIOR raio que o Fusion consegue aplicar
        pedido = P["raio_filete"]
        if pedido > 0:
            usado = filetar([pedido * f for f in (1.0, 0.85, 0.7, 0.6, 0.5, 0.4)] + [4])
            if usado is None:
                avisos.append("O arredondamento das pontas falhou: a almofada ficou com arestas vivas.")
            elif usado != pedido:
                notas.append("Arredondamento das pontas: %.1f mm (o maior que esta forma permite; "
                             "pedido %.1f mm)." % (usado, pedido))

        # 3) capa + núcleo
        exterior_tmp = tbm.copy(corpo)
        esp_pedida = P["espessura_tecido"]
        esp_usada = None
        for esp in (esp_pedida, esp_pedida * 0.5, 0.8):
            try:
                ents = adsk.core.ObjectCollection.create()
                ents.add(corpo)
                sh = root.features.shellFeatures.createInput(ents, False)
                sh.insideThickness = adsk.core.ValueInput.createByReal(cm(esp))
                root.features.shellFeatures.add(sh)
                esp_usada = esp
                break
            except:
                continue

        if esp_usada is not None:
            if esp_usada != esp_pedida:
                avisos.append("Capa de %.1f mm falhou; usada %.1f mm." % (esp_pedida, esp_usada))
            capa = root.bRepBodies.item(0)
            capa.name = "Capa_tecido"
            nucleo = exterior_tmp
            tbm.booleanOperation(nucleo, tbm.copy(capa), adsk.fusion.BooleanTypes.DifferenceBooleanType)
        else:
            avisos.append("O shell da capa falhou: usada uma capa aproximada por escala, "
                          "com espessura NÃO uniforme. Verifica o modelo.")
            nucleo = tbm.copy(exterior_tmp)
            bb_ext = nucleo.boundingBox
            cx = (bb_ext.minPoint.x + bb_ext.maxPoint.x) / 2.0
            cy = (bb_ext.minPoint.y + bb_ext.maxPoint.y) / 2.0
            cz = (bb_ext.minPoint.z + bb_ext.maxPoint.z) / 2.0
            mat = adsk.core.Matrix3D.create()
            mat.setToIdentity()
            sx = max(0.9, 1.0 - 2 * cm(esp_pedida) / (bb_ext.maxPoint.x - bb_ext.minPoint.x))
            sy = max(0.9, 1.0 - 2 * cm(esp_pedida) / (bb_ext.maxPoint.y - bb_ext.minPoint.y))
            sz = max(0.9, 1.0 - 2 * cm(esp_pedida) / (bb_ext.maxPoint.z - bb_ext.minPoint.z))
            mat.setCell(0, 0, sx); mat.setCell(1, 1, sy); mat.setCell(2, 2, sz)
            mat.setCell(0, 3, cx * (1 - sx)); mat.setCell(1, 3, cy * (1 - sy)); mat.setCell(2, 3, cz * (1 - sz))
            tbm.transform(nucleo, mat)
            capa_tmp = tbm.copy(exterior_tmp)
            tbm.booleanOperation(capa_tmp, tbm.copy(nucleo), adsk.fusion.BooleanTypes.DifferenceBooleanType)
            corpo.deleteMe()
            capa = root.bRepBodies.add(capa_tmp)
            capa.name = "Capa_tecido"

        # 4) núcleo gyroid: gerado em Python pela app (lattice_gyroid.py) e
        #    importado como malha. O lattice de barras foi retirado porque não
        #    era imprimível (pontes horizontais de 30 mm e barras soltas).
        stl_nucleo = os.path.join(pasta_saida, NUCLEO_STL)
        n_tri = 0
        if os.path.exists(stl_nucleo):
            malhas = root.meshBodies.add(stl_nucleo, adsk.fusion.MeshUnits.MillimeterMeshUnit)
            for i in range(malhas.count):
                malhas.item(i).name = "Nucleo_gyroid"
                try:
                    n_tri += malhas.item(i).mesh.triangleCount
                except:
                    pass
        else:
            avisos.append("Sem núcleo gyroid: o pedido não trouxe o ficheiro %s. "
                          "Gera o CAD a partir da app (é ela que cria o núcleo)." % NUCLEO_STL)

        # 5) exportar
        os.makedirs(pasta_saida, exist_ok=True)
        em = design.exportManager
        em.execute(em.createSTEPExportOptions(os.path.join(pasta_saida, "almofada.step"), root))
        em.execute(em.createFusionArchiveExportOptions(os.path.join(pasta_saida, "almofada.f3d")))
        return n_tri, avisos, notas
    finally:
        try:
            doc.close(False)
        except:
            pass


# ------------------------------------------------------------------
# FILA DE JOBS
# ------------------------------------------------------------------
def _write_status(job_id, state, **extra):
    caminho = os.path.join(JOBS, job_id + ".status.json")
    tmp = caminho + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(dict(state=state, t=time.time(), **extra), f, ensure_ascii=False)
    os.replace(tmp, caminho)


def _read_status(job_id):
    try:
        with open(os.path.join(JOBS, job_id + ".status.json"), encoding="utf-8") as f:
            return json.load(f).get("state")
    except:
        return None


def _jobs_com_estado(estado):
    if not os.path.isdir(JOBS):
        return []
    ids = [n[:-9] for n in os.listdir(JOBS) if n.endswith(".job.json")]
    return sorted(i for i in ids if _read_status(i) == estado)


def _recuperar_jobs_interrompidos():
    """Jobs em 'running' ao arrancar ficaram a meio (Fusion fechou/crashou)."""
    for job_id in _jobs_com_estado("running"):
        _write_status(job_id, "error",
                      mensagem="O Fusion foi fechado ou reiniciado a meio deste pedido. Gera de novo.")


class JobHandler(adsk.core.CustomEventHandler):
    def notify(self, args):
        if _ocupado.is_set():
            return
        for job_id in _jobs_com_estado("queued")[:1]:
            _ocupado.set()
            try:
                _write_status(job_id, "running")
                with open(os.path.join(JOBS, job_id + ".job.json"), encoding="utf-8") as f:
                    params = json.load(f)
                P = geometria.completar(params)
                n, avisos, notas = gerar(P, os.path.join(OUTS, job_id))
                _write_status(job_id, "done", triangulos=n, avisos=avisos, notas=notas)
            except:
                _write_status(job_id, "error", mensagem=traceback.format_exc())
            finally:
                _ocupado.clear()


class Watcher(threading.Thread):
    def run(self):
        while not _stop_evt.wait(2.0):
            try:
                # não acumula eventos enquanto o Fusion está ocupado a gerar
                if not _ocupado.is_set() and _jobs_com_estado("queued"):
                    _app.fireCustomEvent(EVENT_ID)
            except:
                pass


def run(context):
    global _app, _thread, _event
    _app = adsk.core.Application.get()
    ui = _app.userInterface
    try:
        importlib.reload(geometria)   # apanha alterações ao geometria.py num Stop/Run
        os.makedirs(JOBS, exist_ok=True); os.makedirs(OUTS, exist_ok=True)
        _recuperar_jobs_interrompidos()
        try:
            _app.unregisterCustomEvent(EVENT_ID)
        except:
            pass
        _event = _app.registerCustomEvent(EVENT_ID)
        h = JobHandler(); _event.add(h); _handlers.append(h)
        _stop_evt.clear(); _ocupado.clear()
        _thread = Watcher(); _thread.daemon = True; _thread.start()
        ui.messageBox("Almofada add-in ativo.\nA vigiar: " + JOBS)
    except:
        ui.messageBox(traceback.format_exc())


def stop(context):
    global _thread, _event
    _stop_evt.set()
    if _thread is not None:
        _thread.join(timeout=3.0)
        _thread = None
    try:
        if _event is not None:
            for h in _handlers:
                _event.remove(h)
        _app.unregisterCustomEvent(EVENT_ID)
    except:
        pass
    _handlers.clear()
    _event = None