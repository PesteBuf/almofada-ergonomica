# Almofada ergonómica personalizável

Configurador web (Streamlit) que gera o CAD de uma almofada ergonómica
com medidas personalizadas, usando um add-in do Fusion 360.

## Estrutura

| Pasta / ficheiro | Função |
|---|---|
| `geometria.py` | Geometria partilhada (secções, validação, estimativa do lattice) |
| `backend/app.py` | App Streamlit: parâmetros, pré-visualização 3D e envio de pedidos |
| `fusion_addin/Almofada_Gen/` | Add-in do Fusion 360 que gera o modelo e exporta STEP/F3D |
| `jobs/` | Fila de pedidos (criada automaticamente, não vai para o Git) |
| `outputs/` | Ficheiros CAD gerados (criada automaticamente, não vai para o Git) |

## Como correr

1. `pip install -r requirements.txt`
2. No Fusion 360: Shift+S → Add-Ins → `Almofada_Gen` → Run
3. Na raiz do projeto: `streamlit run backend/app.py`

## Núcleo imprimível (gyroid)

O lattice de barras do Fusion não é imprimível (barras horizontais com pontes
de 30 mm e barras soltas na fronteira). Por isso o núcleo é gerado em
`lattice_gyroid.py` como um **gyroid** (superfície TPMS contínua, sem pontes,
células abertas), a partir da mesma `geometria.py`:

- rigidez por zonas: parede mais fina na cavidade da cabeça, mais grossa no
  rolo cervical (valores em `RIGIDEZ`, a calibrar com provetes);
- remove automaticamente pedaços soltos e divide a almofada em peças que cabem
  na impressora escolhida (`IMPRESSORAS`);
- exporta um STL fechado (watertight) por peça.

Na app: secção **Núcleo imprimível (gyroid)** → *Gerar STL do núcleo*.

**No Fusion:** ao carregar em *Gerar CAD*, a app gera primeiro o núcleo
(`outputs/<pedido>/nucleo_gyroid_fusion.stl`, malha simplificada para
visualização) e o add-in importa-o como corpo de malha `Nucleo_gyroid`,
dentro da `Capa_tecido` (o núcleo fica recuado a espessura da capa e com as
arestas arredondadas pelo `raio_filete`). O lattice de barras foi retirado.
O F3D tem a almofada completa; o STEP só tem a capa/forma (STEP não guarda
malhas) e o ficheiro para imprimir é o STL da secção do núcleo.

**Protótipo à escala** (1:3, 1:4, 1:5): a forma encolhe numa peça só, mas as
paredes não descem de `PAREDE_MIN` (1 mm, imprimível em FDM com bico de 0,4 mm)
e mantêm a proporção entre zonas. A forma é a almofada real em miniatura
(secção em tamanho real reduzida). Na Standard: 1:5 ≈ 51 g, 1:4 ≈ 87 g em TPU
(limite de 100 g por grupo).
Teste em linha de comandos: `python lattice_gyroid.py nucleo.zip`
