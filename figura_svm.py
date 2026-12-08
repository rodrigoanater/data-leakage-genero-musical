#!/usr/bin/env python3
"""Gera as três figuras da seção de máquinas de vetores de suporte.

As figuras são **ajustadas**, não desenhadas: cada fronteira sai de uma `SVC` do
mesmo `scikit-learn` que o experimento usa, treinada sobre dados sintéticos de
semente fixa. Nenhuma linha é traçada à mão. Trocar um hiperparâmetro no código
muda a figura, e é essa a razão de gerá-las em vez de reaproveitar ilustração
publicada: o que a figura mostra é o que o solver produziu.

Produz, em `figuras/`:

    fig-fundamentacao-margem.pdf        margem máxima e vetores de suporte
    fig-fundamentacao-margem-suave.pdf  efeito do parâmetro C
    fig-fundamentacao-kernel.pdf        kernel linear contra RBF, e o papel de gama

Decisões de forma, na ordem em que importam:

1. **Cada figura responde a uma pergunta do texto.** A primeira mostra por que o
   hiperplano de margem máxima é escolhido entre infinitos separadores e quais
   amostras o determinam; a segunda, o compromisso que C governa; a terceira, por
   que o truque de kernel existe e o que gama controla. Nada de ornamento.
2. **Duas classes, duas codificações redundantes.** Cor, forma de marcador e, nos
   vetores de suporte, um anel. A figura precisa sobreviver à impressão em preto e
   branco, como a da curva de granularidade.
3. **A mesma dupla azul/âmbar do restante do trabalho**, já verificada: ΔE 32,3 sob
   protanopia e 38,3 em visão normal contra a superfície clara, ambas dentro da
   banda de luminosidade e acima do piso de croma.
4. **Eixos sem tique numérico.** A escala dos dados sintéticos não significa nada;
   marcá-la convidaria a leitura errada. Ficam os nomes dos atributos, que são os
   do texto.
5. **Painel só quando a comparação é o argumento.** A primeira figura é um painel;
   a segunda são dois, porque o ponto é C baixo contra C alto; a terceira são três,
   porque o ponto é linear contra RBF e, dentro do RBF, gama moderado contra alto.
6. **Amostra pequena, por legibilidade.** 40, 30 e 60 pontos. A segunda e a terceira
   figuras foram reduzidas à metade depois de lidas no composto: com o dobro disso, os
   anéis de vetor de suporte se encavalavam e a fronteira sinuosa do gama alto sumia sob
   os marcadores. O que cada figura precisa mostrar é a GEOMETRIA, e nenhuma delas é
   medida do experimento --- reduzir n não custa evidência.

Uso:
    python figura_svm.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import make_blobs, make_circles
from sklearn.svm import SVC

# Mesma dupla da figura da curva de granularidade (`figura_curva.py`).
COR = {"neg": "#2563eb", "pos": "#d97706"}
MARCADOR = {"neg": "o", "pos": "s"}
ROTULO = {"neg": "Classe $-1$", "pos": "Classe $+1$"}

TINTA = "#1f2933"
TINTA_FRACA = "#6b7280"
TINTA_TENUE = "#b8bfc7"

LARGURA = 5.9  # polegadas; a mesma da figura da curva, que ocupa a largura do texto


def estilo() -> None:
    """Fixa a tipografia e as cores do documento nas figuras."""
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
            # Fonte embutida como TrueType: sem isto o PDF/A-3B do documento
            # deixa de conformar, porque o `pdffonts` acusa fonte não embutida.
            "pdf.fonttype": 42,
        }
    )


def nuvem(ax, X, y) -> None:
    """Desenha as duas classes com cor e forma de marcador redundantes."""
    for valor, chave in ((-1, "neg"), (1, "pos")):
        m = y == valor
        ax.plot(
            X[m, 0],
            X[m, 1],
            linestyle="none",
            marker=MARCADOR[chave],
            markersize=5,
            color=COR[chave],
            markeredgecolor="white",
            markeredgewidth=0.6,
            label=ROTULO[chave],
            zorder=3,
        )


def eixos(ax) -> None:
    """Remove o tique numérico e deixa só os nomes dos atributos."""
    ax.set_xticks([])
    ax.set_yticks([])
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")


def contorno(ax, modelo, limites, niveis=(-1, 0, 1), estilos=("--", "-", "--")):
    """Traça a fronteira do modelo e, quando pedidas, as duas margens.

    O hiperplano e as margens são identificados pela LEGENDA, e não por rótulo
    girado sobre a linha: em painel de proporção fixa o rótulo girado sai de
    cabeça para baixo quando o coeficiente angular muda de sinal.
    """
    x0, x1, y0, y1 = limites
    gx, gy = np.meshgrid(np.linspace(x0, x1, 400), np.linspace(y0, y1, 400))
    z = modelo.decision_function(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    for nivel, traco in zip(niveis, estilos):
        ax.contour(
            gx,
            gy,
            z,
            levels=[nivel],
            colors=[TINTA],
            linestyles=[traco],
            linewidths=1.5 if nivel == 0 else 1.0,
            zorder=2,
        )
    return z


def marcar_suporte(ax, modelo) -> None:
    """Circula os vetores de suporte: são eles que determinam o hiperplano."""
    sv = modelo.support_vectors_
    ax.plot(
        sv[:, 0],
        sv[:, 1],
        linestyle="none",
        marker="o",
        markersize=11,
        markerfacecolor="none",
        markeredgecolor=TINTA,
        markeredgewidth=0.9,
        label="Vetores de suporte",
        zorder=4,
    )


# --------------------------------------------------------------------------- #
#  Figura 1 --- margem máxima
# --------------------------------------------------------------------------- #


def figura_margem(destino: Path) -> dict:
    import matplotlib.pyplot as plt

    X, y = make_blobs(
        n_samples=40, centers=2, cluster_std=0.9, center_box=(-4, 4), random_state=9
    )
    y = np.where(y == 0, -1, 1)

    # C alto aproxima a margem rígida da equação do primal: com os dados
    # separáveis, nenhuma folga é comprada.
    modelo = SVC(kernel="linear", C=1e6).fit(X, y)
    assert (modelo.predict(X) == y).all(), "os dados precisam ser separáveis"

    w = modelo.coef_[0]
    b = modelo.intercept_[0]
    margem = 1.0 / np.linalg.norm(w)  # meia largura: a margem cheia é o dobro

    lim = (X[:, 0].min() - 0.7, X[:, 0].max() + 0.7,
           X[:, 1].min() - 0.7, X[:, 1].max() + 0.7)
    # Proporção igual nos dois eixos: a margem é uma DISTÂNCIA, e escala
    # desigual a distorce. A altura da figura sai da caixa dos dados.
    razao = (lim[3] - lim[2]) / (lim[1] - lim[0])
    fig, ax = plt.subplots(figsize=(LARGURA, min(4.6, LARGURA * razao + 0.9)))
    ax.set_xlim(lim[0], lim[1])
    ax.set_ylim(lim[2], lim[3])
    ax.set_aspect("equal", adjustable="box")

    # Um segundo separador válido, de margem menor: é o que torna visível o
    # "existindo um hiperplano separador, existem infinitos". Obtido girando o
    # hiperplano da SVM em torno do ponto médio entre as classes, e a separação
    # é CONFERIDA, não suposta.
    centro = -b * w / (w @ w)
    candidatos = []
    for graus in np.arange(-40, 41, 0.5):
        if abs(graus) < 4:
            continue
        t = np.radians(graus)
        r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        wc = r @ w
        bc = -wc @ centro
        if np.all(np.sign(X @ wc + bc) == y):
            candidatos.append((abs(graus), wc, bc))
    if not candidatos:  # pragma: no cover - só dispara se a semente mudar
        raise RuntimeError("nenhuma rotação testada separa as classes")
    # A mais inclinada entre as que ainda separam: é a que deixa visível que a
    # margem encolheu sem que a separação se perca.
    _, w2, b2 = max(candidatos, key=lambda c: c[0])
    xs = np.linspace(lim[0], lim[1], 2)
    ax.plot(
        xs,
        -(w2[0] * xs + b2) / w2[1],
        linestyle=":",
        linewidth=1.2,
        color=TINTA_TENUE,
        zorder=1,
        label="Outro separador possível",
    )

    contorno(ax, modelo, lim)
    nuvem(ax, X, y)
    marcar_suporte(ax, modelo)

    # A largura da margem, anotada no trecho do hiperplano mais afastado dos
    # pontos: a posição é PROCURADA, não escolhida no olho.
    n = w / np.linalg.norm(w)
    direcao = np.array([-n[1], n[0]])
    passos = np.linspace(-0.45, 0.45, 60) * (lim[1] - lim[0])
    sobre = centro + np.outer(passos, direcao)
    dentro = (
        (sobre[:, 0] > lim[0] + 0.6) & (sobre[:, 0] < lim[1] - 0.6)
        & (sobre[:, 1] > lim[2] + margem + 0.4) & (sobre[:, 1] < lim[3] - margem - 0.4)
    )
    distancia = np.linalg.norm(sobre[:, None, :] - X[None, :, :], axis=2).min(axis=1)
    distancia[~dentro] = -np.inf
    indice = int(np.argmax(distancia))
    ancora = sobre[indice]

    ax.annotate(
        "",
        xy=ancora + n * margem,
        xytext=ancora - n * margem,
        arrowprops=dict(
            arrowstyle="<->", color=TINTA, linewidth=1.0, shrinkA=0, shrinkB=0
        ),
        zorder=5,
    )
    # O significado da seta vai para a legenda da figura, no LaTeX. Tentou-se
    # rotulá-la aqui, e a faixa entre as margens é estreita e diagonal: rótulo
    # horizontal cruza o hiperplano em qualquer posição testada.

    eixos(ax)
    linha_h = plt.Line2D([], [], color=TINTA, linewidth=1.5, linestyle="-")
    linha_m = plt.Line2D([], [], color=TINTA, linewidth=1.0, linestyle="--")
    manejos, rotulos = ax.get_legend_handles_labels()
    manejos = [linha_h, linha_m] + manejos
    rotulos = [
        r"Hiperplano: $\mathbf{w}\cdot\mathbf{x}+b=0$",
        r"Margens: $\mathbf{w}\cdot\mathbf{x}+b=\pm 1$",
    ] + rotulos
    fig.legend(
        manejos,
        rotulos,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8,
        handletextpad=0.5,
        columnspacing=1.6,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(pad=0.4, rect=(0, 0.13, 1, 1))
    fig.savefig(destino)
    plt.close(fig)
    return {"vetores_de_suporte": int(modelo.n_support_.sum()), "margem": float(2 * margem)}


# --------------------------------------------------------------------------- #
#  Figura 2 --- margem suave: o que C governa
# --------------------------------------------------------------------------- #


def figura_margem_suave(destino: Path) -> dict:
    import matplotlib.pyplot as plt

    X, y = make_blobs(
        n_samples=30, centers=2, cluster_std=1.65, center_box=(-3, 3), random_state=11
    )
    y = np.where(y == 0, -1, 1)
    assert not _separavel(X, y), "os dados precisam NÃO ser separáveis"

    valores_c = (0.05, 100.0)
    fig, eixo = plt.subplots(1, 2, figsize=(LARGURA, 3.1), sharex=True, sharey=True)
    lim = (X[:, 0].min() - 0.8, X[:, 0].max() + 0.8,
           X[:, 1].min() - 0.8, X[:, 1].max() + 0.8)

    medido = {}
    for ax, c in zip(eixo, valores_c):
        modelo = SVC(kernel="linear", C=c).fit(X, y)
        ax.set_xlim(lim[0], lim[1])
        ax.set_ylim(lim[2], lim[3])
        ax.set_aspect("equal", adjustable="box")
        contorno(ax, modelo, lim)
        nuvem(ax, X, y)
        marcar_suporte(ax, modelo)

        # As folgas: segmento do ponto violador até a margem da sua classe. É a
        # grandeza que a equação do primal suave penaliza.
        w = modelo.coef_[0]
        b = modelo.intercept_[0]
        f = X @ w + b
        xi = np.maximum(0, 1 - y * f)
        n = w / (w @ w)
        for i in np.nonzero(xi > 1e-9)[0]:
            alvo = X[i] + n * (y[i] - f[i])
            ax.plot(
                [X[i, 0], alvo[0]],
                [X[i, 1], alvo[1]],
                linestyle="-",
                linewidth=0.8,
                color=TINTA_FRACA,
                zorder=2.5,
            )
        eixos(ax)
        ax.set_title(
            f"$C = {('%g' % c).replace('.', '{,}')}$", fontsize=9, color=TINTA, pad=6
        )
        medido[c] = {
            "vetores_de_suporte": int(modelo.n_support_.sum()),
            "violacoes": int((xi > 1e-9).sum()),
            "margem": float(2 / np.linalg.norm(w)),
        }

    eixo[1].set_ylabel("")
    manejos, rotulos = eixo[0].get_legend_handles_labels()
    manejos.append(
        plt.Line2D([], [], color=TINTA_FRACA, linewidth=0.8, label=r"Folga $\xi_i$")
    )
    rotulos.append(r"Folga $\xi_i$")
    fig.legend(
        manejos,
        rotulos,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(pad=0.4, rect=(0, 0.08, 1, 1))
    fig.savefig(destino)
    plt.close(fig)
    return medido


# --------------------------------------------------------------------------- #
#  Figura 3 --- truque de kernel e o papel de gama
# --------------------------------------------------------------------------- #


def figura_kernel(destino: Path) -> dict:
    import matplotlib.pyplot as plt

    X, y = make_circles(n_samples=60, factor=0.42, noise=0.10, random_state=3)
    y = np.where(y == 0, -1, 1)

    painel = (
        ("linear", None, "Kernel linear"),
        ("rbf", 1.0, r"RBF, $\gamma = 1$"),
        ("rbf", 60.0, r"RBF, $\gamma = 60$"),
    )
    fig, eixo = plt.subplots(1, 3, figsize=(LARGURA, 2.7), sharex=True, sharey=True)
    lim = (-1.45, 1.45, -1.45, 1.45)

    medido = {}
    for ax, (nucleo, gama, titulo) in zip(eixo, painel):
        kwargs = {"kernel": nucleo, "C": 10.0}
        if gama is not None:
            kwargs["gamma"] = gama
        modelo = SVC(**kwargs).fit(X, y)
        ax.set_xlim(lim[0], lim[1])
        ax.set_ylim(lim[2], lim[3])
        ax.set_aspect("equal")
        # Só a fronteira: as margens de um RBG em duas dimensões viram curvas
        # concêntricas que competem com os pontos pela atenção.
        contorno(ax, modelo, lim, niveis=(0,), estilos=("-",))
        nuvem(ax, X, y)
        eixos(ax)
        # O nome do eixo horizontal sai: a anotação do acerto ocupa o mesmo
        # lugar, e o par de atributos já está nomeado nas duas figuras acima.
        ax.set_xlabel("")
        ax.set_ylabel("$x_2$" if ax is eixo[0] else "")
        acerto = (modelo.predict(X) == y).mean()
        ax.set_title(titulo, fontsize=9, color=TINTA, pad=5)
        ax.annotate(
            f"acerto no treino: {acerto * 100:.0f} %".replace(".", ","),
            xy=(0.5, -0.03),
            xycoords="axes fraction",
            ha="center",
            va="top",
            fontsize=8,
            color=TINTA_FRACA,
        )
        medido[titulo] = {
            "acerto_treino": float(acerto),
            "vetores_de_suporte": int(modelo.n_support_.sum()),
        }

    manejos, rotulos = eixo[0].get_legend_handles_labels()
    fig.legend(
        manejos,
        rotulos,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, -0.03),
    )
    fig.tight_layout(pad=0.4, rect=(0, 0.12, 1, 0.99))
    fig.savefig(destino)
    plt.close(fig)
    return medido


def _separavel(X, y) -> bool:
    """Verdadeiro se uma SVM linear de margem quase rígida acerta tudo."""
    return bool((SVC(kernel="linear", C=1e6).fit(X, y).predict(X) == y).all())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--diretorio", type=Path, default=Path("figuras"))
    args = p.parse_args()

    estilo()
    args.diretorio.mkdir(parents=True, exist_ok=True)
    medidas = {
        "margem": figura_margem(args.diretorio / "fig-fundamentacao-margem.pdf"),
        "margem_suave": figura_margem_suave(
            args.diretorio / "fig-fundamentacao-margem-suave.pdf"
        ),
        "kernel": figura_kernel(args.diretorio / "fig-fundamentacao-kernel.pdf"),
    }
    # O que cada figura mostra, impresso para que a legenda no texto possa citar
    # número medido em vez de número lembrado.
    for nome, valores in medidas.items():
        print(f"{nome}: {valores}")


if __name__ == "__main__":
    main()
