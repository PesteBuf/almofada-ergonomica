"""Componentes próprios da app (HTML + JS, sem instalar nada).

O Streamlit só aceita declarar componentes a partir de um módulo importado,
por isso a declaração fica aqui e não no script da página.
"""
from pathlib import Path

import streamlit.components.v1 as components

# Foto com pontos arrastáveis: arrastar move um ponto; clicar marca o próximo.
# Devolve {"tipo": "mover"|"novo", "k": chave, "x", "y" (px do ecrã), "t": instante}.
pontos_arrastaveis = components.declare_component(
    "pontos_arrastaveis", path=str(Path(__file__).resolve().parent / "pontos"))
