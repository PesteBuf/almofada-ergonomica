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
