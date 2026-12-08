#!/usr/bin/env python3
"""Gera a figura da curva de granularidade a partir dos registros de execução.

A figura é **gerada**, não desenhada: lê `tabelas/varredura/depth*-*.json` e
produz `figuras/fig-resultados-curva.pdf`. Se um número mudar, a figura muda.

Decisões de forma, na ordem em que importam:

1. **Forma antes de cor.** A figura precisa mostrar a relação monótona nos três
   níveis **e** quanto as sementes de níveis vizinhos se sobrepõem --- é a
   dispersão que diz o quanto a ordenação é firme, e uma tabela de médias a
   esconde. Daí pontos por semente mais o marcador da média: barra comunica
   magnitude, não dispersão.
2. **Um eixo**, em pontos percentuais de inflação.
3. **Linha de referência em zero**, que marca a ausência de efeito.
4. **Codificação secundária.** As duas vias se distinguem por cor, forma do
   marcador e estilo de linha, redundância que mantém a figura legível impressa
   em preto e branco.

Uso:
    python figura_curva.py
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

# Azul e âmbar: ΔE 32,3 (protanopia) e 38,3 (visão normal) contra a superfície
# clara, ambos dentro da banda de luminosidade e acima do piso de croma.
COR = {"artista": "#2563eb", "album": "#d97706"}
MARCADOR = {"artista": "o", "album": "s"}
TRACO = {"artista": "-", "album": "--"}
ROTULO = {"artista": "Agrupamento por artista", "album": "Agrupamento por álbum"}

NIVEIS = (1, 2, 3)
TINTA = "#1f2933"
TINTA_FRACA = "#6b7280"


def inflacoes(diretorio: Path, nivel: int, via: str) -> list[float]:
    """Inflação do MCC, uma por semente, para um nível e uma via."""
    saida = []
    for semente in (1, 2, 3, 4, 5):
        base = json.loads(
            (diretorio / f"depth{nivel}-nenhum-s{semente}.json").read_text(
                encoding="utf-8"
            )
        )
        alvo = json.loads(
            (diretorio / f"depth{nivel}-{via}-s{semente}.json").read_text(
                encoding="utf-8"
            )
        )
        m_base = base["teste"]["metricas_confusao"]["MCC_multiclasse"]
        m_alvo = alvo["teste"]["metricas_confusao"]["MCC_multiclasse"]
        saida.append((m_base / m_alvo - 1) * 100)
    return saida


def exposicao(diretorio: Path, nivel: int) -> float:
    """Fração de faixas em grupos de artista com duas ou mais, em %. É do
    recorte, e não da semente: lê-se do registro da semente 1."""
    registro = json.loads(
        (diretorio / f"depth{nivel}-nenhum-s1.json").read_text(encoding="utf-8")
    )
    grupos = registro["dados"]["parametros"]["grupos"]
    return grupos["artista"]["fracao_de_faixas_que_pode_vazar"] * 100


def desenhar(dados: dict, expostas: dict, destino: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            # Mesma família do documento: a norma pede uma só no trabalho
            # inteiro, e isso inclui o texto dentro das figuras.
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.edgecolor": TINTA_FRACA,
            "axes.labelcolor": TINTA,
            "text.color": TINTA,
            "xtick.color": TINTA_FRACA,
            "ytick.color": TINTA_FRACA,
            "pdf.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(5.9, 3.6))

    # Grade recessiva, só horizontal: a comparação é de altura.
    ax.yaxis.grid(True, color="#e5e7eb", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)

    # Zero tem significado: é a ausência de efeito.
    ax.axhline(0, color=TINTA_FRACA, linewidth=0.9, linestyle=":", zorder=1)
    # Sem anotação na figura: ela colidiria com o rótulo do nível 1, que fica
    # justamente sobre a linha.

    deslocamento = {"artista": -0.055, "album": 0.055}
    for via in ("artista", "album"):
        medias = []
        for nivel in NIVEIS:
            valores = dados[(nivel, via)]
            x = nivel + deslocamento[via]
            # Pontos por semente: é a dispersão que sustenta o argumento.
            ax.plot(
                [x] * len(valores),
                valores,
                marker=MARCADOR[via],
                markersize=3.4,
                linestyle="none",
                color=COR[via],
                alpha=0.45,
                markeredgewidth=0,
                zorder=2,
            )
            medias.append(statistics.fmean(valores))
        ax.plot(
            [n + deslocamento[via] for n in NIVEIS],
            medias,
            marker=MARCADOR[via],
            markersize=7,
            linestyle=TRACO[via],
            linewidth=1.6,
            color=COR[via],
            markerfacecolor="white",
            markeredgewidth=1.6,
            label=ROTULO[via],
            zorder=3,
        )
        # Rótulo direto só nas médias, nunca em cada ponto.
        for nivel, media in zip(NIVEIS, medias):
            ax.annotate(
                # O matplotlib já usa o menos tipográfico (U+2212) nos tiques
                # do eixo; sem esta troca o rótulo sai com hífen e a figura
                # mistura dois glifos para o mesmo sinal.
                f"{media:+.1f}%".replace(".", ",").replace("-", "\N{MINUS SIGN}"),
                xy=(nivel + deslocamento[via], media),
                # Deslocamento HORIZONTAL, não vertical. Os pontos por semente
                # ficam na mesma coluna x da média, e a nuvem de um nível chega
                # a cobrir dezenas de pontos percentuais: qualquer rótulo acima
                # ou abaixo cai dentro dela (na primeira versão da figura,
                # cinco dos seis rótulos colidiam). As linhas sobem para a
                # direita, então a via artista rotula à ESQUERDA e acima, a
                # álbum à direita e abaixo: é o par de quadrantes que evita ao
                # mesmo tempo as nuvens, as duas linhas e o rótulo da outra via
                # no nível 1, onde as duas médias ficam próximas.
                xytext=(-22, 7) if via == "artista" else (22, -7),
                textcoords="offset points",
                ha="right" if via == "artista" else "left",
                fontsize=8,
                color=TINTA,
            )

    ax.set_xticks(list(NIVEIS))
    nomes = {1: "gênero de topo", 2: "subgênero", 3: "subgênero"}
    ax.set_xticklabels(
        [
            f"Nível {n}\n{nomes[n]}\nexposição {expostas[n]:.1f}%".replace(".", ",")
            for n in NIVEIS
        ]
    )
    ax.set_xlim(0.45, 3.60)
    ax.set_xlabel("Profundidade do rótulo na taxonomia", labelpad=8)
    ax.set_ylabel("Inflação do MCC (%)")
    ax.legend(frameon=False, loc="upper left", handlelength=2.6)

    fig.tight_layout()
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, bbox_inches="tight")
    print(f"figura gravada em {destino}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--varredura", type=Path, default=Path("tabelas/varredura"))
    parser.add_argument(
        "--saida", type=Path, default=Path("figuras/fig-resultados-curva.pdf")
    )
    args = parser.parse_args(argv)

    dados = {
        (nivel, via): inflacoes(args.varredura, nivel, via)
        for nivel in NIVEIS
        for via in ("artista", "album")
    }
    for (nivel, via), valores in sorted(dados.items()):
        print(
            f"  n{nivel} {via:8s} média {statistics.fmean(valores):+6.1f}%  "
            f"faixa {min(valores):+.1f}% a {max(valores):+.1f}%"
        )
    expostas = {nivel: exposicao(args.varredura, nivel) for nivel in NIVEIS}
    desenhar(dados, expostas, args.saida)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
