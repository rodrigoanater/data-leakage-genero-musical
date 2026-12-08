"""FMA `small` — catálogo, atributos publicados e cache.

Lê a base e **não** decide nada sobre método: a política (caminhos padrão, o que
é citável, o que é fumaça) fica em :func:`dataset.load_fma_small`.

O recorte parte do subconjunto `small` do FMA (Defferrard et al., ISMIR 2017):
8 000 faixas, 8 gêneros de topo, 4 sem artista utilizável. ``track.genre_top`` é
*single-label* e está preenchido nas 8 000 — na base completa, só em 49 598 das
106 574, o que é uma das razões de o `small` existir. Os 518 atributos vêm
extraídos de ``features.csv`` (74 coeficientes × 7 agregadores em 11 famílias),
a custo zero, e é isso que motivou a troca de base. Agrupamento por artista e
por álbum, os dois disponíveis aqui.

Os arquivos têm cabeçalho de 2 níveis (``tracks.csv``) e de 3 (``features.csv``:
família, agregador, coeficiente), ambos indexados por ``track_id``. Os 951 MB do
segundo são lidos em blocos sempre que falta faixa, e as faixas já lidas ficam em
cache Parquet: a matriz completa nunca precisa caber na memória.

"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np

# Reaproveita a normalização de artista e a leitura de listas de gênero da
# triagem
from triagem_fma import (  # noqa: F401
    ARTISTAS_SUSPEITOS,
    _lista_de_ids as lista_de_ids,
    normalizar_artista,
)

SUBCONJUNTO = "small"

# Os subconjuntos do FMA são encaixados: small ⊂ medium ⊂ large.
ORDEM_DOS_SUBCONJUNTOS = {"small": 0, "medium": 1, "large": 2}

# Alvo do recorte. Divergência é defeito, não arredondamento: ou o
# arquivo não é o que a triagem mediu, ou o recorte mudou sem registro.
ALVO_TOP8 = {
    "amostras": 7996,
    "classes": 8,
    "artistas": 2302,
    "albuns": 2463,
    "colunas": 518,
    "descartadas": 4,
}

# Alvo do recorte de subgênero — subgêneros do `medium`, rótulo único, pisos 100/25.
ALVO_SUB24 = {
    "amostras": 6121,
    "classes": 24,
    "artistas": 1438,
    "albuns": 1399,
    "colunas": 518,
    "descartadas": 18879,
}

# Alvos do par de controle. Os dois têm 8 classes, 1 992 amostras e
# balanceamento 1,00x — só a granularidade do rótulo difere entre eles.
ALVO_CTRL_TOP = {
    "amostras": 1992,
    "classes": 8,
    "artistas": 1040,
    "albuns": 1220,
    "colunas": 518,
    "descartadas": 6008,
}
ALVO_CTRL_SUB = {
    "amostras": 1992,
    "classes": 8,
    "artistas": 621,
    "albuns": 650,
    "colunas": 518,
    "descartadas": 23008,
}

# Alvos da curva de granularidade. Os três saem do MESMO subconjunto
# (`large`), com 8 classes e 1 992 amostras cada — só o nível da taxonomia muda.
ALVO_DEPTH = {
    1: {"amostras": 1992, "classes": 8, "artistas": 1271, "albuns": 1392,
        "colunas": 518, "descartadas": 104582},
    2: {"amostras": 1992, "classes": 8, "artistas": 935, "albuns": 1153,
        "colunas": 518, "descartadas": 104582},
    3: {"amostras": 1992, "classes": 8, "artistas": 708, "albuns": 806,
        "colunas": 518, "descartadas": 104582},
}


@dataclass(frozen=True)
class Recorte:
    """Um recorte nomeado da base, com o alvo que a execução tem de reproduzir."""

    nome: str
    subconjunto: str
    # "topo"       → track.genre_top (16 gêneros de topo);
    # "subgenero"  → qualquer subgênero da taxonomia, pelo campo `genres`;
    # "profundidade" → o gênero que estiver EXATAMENTE no nível `profundidade` da
    #   taxonomia, lido de `genres_all`, que traz os ancestrais. É o que permite
    #   uma curva de granularidade: a mesma faixa tem um rótulo em cada nível.
    nivel: str
    # "unico" → só faixas com exatamente um rótulo naquele nível. Multirrótulo
    # não é resolvido por escolha arbitrária; a faixa sai.
    politica: str
    min_faixas: int
    min_artistas: int
    alvo: dict
    descricao: str
    # Controle experimental. Aplicados DEPOIS dos pisos, nesta ordem:
    # primeiro corta o número de classes, depois equaliza o tamanho delas.
    #
    # `max_classes`: mantém apenas as N classes com mais faixas. Serve para
    # comparar granularidades **com o mesmo número de classes** — sem isso, a
    # comparação topo × subgênero confunde granularidade com número de classes.
    #
    # `por_classe`: equaliza em exatamente N faixas por classe, por amostra
    # aleatória semeada — regra escolhida por preservar a estrutura de grupo
    # proporcionalmente.
    #
    # Diferença essencial para o `--por-classe` da linha de comando: aquele é
    # amostra de fumaça e derruba `citable`; este é **parte da definição do
    # recorte**, declarado e conferido contra alvo, e segue citável.
    max_classes: int | None = None
    por_classe: int | None = None
    # Nível da taxonomia, só para nivel="profundidade". 1 = gênero de topo.
    profundidade: int | None = None
    # Semente da equalização. Faz parte da definição do recorte, e é independente
    # da semente do experimento: trocar a partição não muda quais faixas entram.
    semente_equalizacao: int = 20260820


RECORTES: dict[str, Recorte] = {
    "top8": Recorte(
        nome="top8",
        subconjunto="small",
        nivel="topo",
        politica="unico",
        min_faixas=0,
        min_artistas=0,
        alvo=ALVO_TOP8,
        descricao=(
            "FMA `small`, 8 gêneros de topo por track.genre_top, balanceado. "
            "Sem piso: nenhuma classe do `small` falha em k=5"
        ),
    ),
    "sub24": Recorte(
        nome="sub24",
        subconjunto="medium",
        nivel="subgenero",
        politica="unico",
        min_faixas=100,
        min_artistas=25,
        alvo=ALVO_SUB24,
        descricao=(
            "FMA `medium`, subgêneros da taxonomia com rótulo único, pisos de "
            "100 faixas e 25 artistas por classe. Granularidade fina para medir "
            "se o efeito do data leakage cresce com ela"
        ),
    ),
    "ctrl-top": Recorte(
        nome="ctrl-top",
        subconjunto="small",
        nivel="topo",
        politica="unico",
        min_faixas=0,
        min_artistas=0,
        alvo=ALVO_CTRL_TOP,
        max_classes=8,
        por_classe=249,
        descricao=(
            "Controle de granularidade, lado grosso: 8 gêneros de topo, 249 "
            "faixas por classe. Existe para ser comparado com ctrl-sub, que tem "
            "o mesmo número de classes e o mesmo tamanho"
        ),
    ),
    "ctrl-sub": Recorte(
        nome="ctrl-sub",
        subconjunto="medium",
        nivel="subgenero",
        politica="unico",
        min_faixas=100,
        min_artistas=25,
        alvo=ALVO_CTRL_SUB,
        max_classes=8,
        por_classe=249,
        descricao=(
            "Controle de granularidade, lado fino: os 8 maiores subgêneros, 249 "
            "faixas por classe. Mesmo número de classes, mesmo tamanho e mesmo "
            "balanceamento do ctrl-top — só o rótulo é mais fino"
        ),
    ),
    "depth1": Recorte(
        nome="depth1",
        subconjunto="large",
        nivel="profundidade",
        profundidade=1,
        politica="unico",
        min_faixas=249,
        min_artistas=25,
        alvo=ALVO_DEPTH[1],
        max_classes=8,
        por_classe=249,
        descricao=(
            "Curva de granularidade, nível 1: os 8 maiores gêneros de topo "
            "do `large`, 249 faixas por classe. Comparável aos níveis 1 a 3 "
            "entre si, porque os três saem do mesmo subconjunto com o mesmo "
            "número de classes e o mesmo tamanho"
        ),
    ),
    "depth2": Recorte(
        nome="depth2",
        subconjunto="large",
        nivel="profundidade",
        profundidade=2,
        politica="unico",
        min_faixas=249,
        min_artistas=25,
        alvo=ALVO_DEPTH[2],
        max_classes=8,
        por_classe=249,
        descricao=(
            "Curva de granularidade, nível 2: os 8 maiores subgêneros de segundo nível "
            "do `large`, 249 faixas por classe. Comparável aos níveis 1 a 3 "
            "entre si, porque os três saem do mesmo subconjunto com o mesmo "
            "número de classes e o mesmo tamanho"
        ),
    ),
    "depth3": Recorte(
        nome="depth3",
        subconjunto="large",
        nivel="profundidade",
        profundidade=3,
        politica="unico",
        min_faixas=249,
        min_artistas=25,
        alvo=ALVO_DEPTH[3],
        max_classes=8,
        por_classe=249,
        descricao=(
            "Curva de granularidade, nível 3: os 8 maiores subgêneros de terceiro nível "
            "do `large`, 249 faixas por classe. Comparável aos níveis 1 a 3 "
            "entre si, porque os três saem do mesmo subconjunto com o mesmo "
            "número de classes e o mesmo tamanho"
        ),
    ),
}

RECORTE_PADRAO = "top8"

# Famílias do primeiro nível do cabeçalho, separadas assim:
# 224 colunas de um lado, 294 do outro, sem sobra.
#
# `rmse` é energia e `zcr` é taxa de cruzamento por zero — descritores
# espectrais de baixo nível. O conjunto é timbre + espectral.
FAMILIAS_TIMBRE = (
    "mfcc",
    "rmse",
    "spectral_bandwidth",
    "spectral_centroid",
    "spectral_contrast",
    "spectral_rolloff",
    "zcr",
)
FAMILIAS_TONAL = ("chroma_cens", "chroma_cqt", "chroma_stft", "tonnetz")

CONJUNTOS_DE_FAMILIA = {
    "todas": None,
    "timbre": FAMILIAS_TIMBRE,
    "tonal": FAMILIAS_TONAL,
}

ARQUIVOS = ("tracks.csv", "features.csv", "genres.csv")


@dataclass(frozen=True)
class Amostra:
    """Uma faixa do recorte, com rótulo e as duas chaves de agrupamento.

    ``ramo`` é o gênero de topo a que o rótulo pertence na taxonomia. No recorte
    de nível ``topo`` coincide com o rótulo; no de subgênero é a raiz (``Punk`` →
    ``Rock``), e serve para ler a matriz de confusão por ramo: confusão entre
    irmãos do mesmo ramo é erro de granularidade, não de gênero.
    """

    track_id: int
    rotulo: str
    artista: str
    album: str
    ramo: str = ""


# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------


def resolver_metadata(diretorio: str) -> dict[str, str]:
    """Caminhos dos CSV do ``fma_metadata``, ou erro dizendo o que falta.

    Não baixa nada: a obtenção do zip é passo manual, e os quatro arquivos
    conferem com os SHA-1 publicados pelos autores.
    """
    caminhos = {nome: os.path.join(diretorio, nome) for nome in ARQUIVOS}
    ausentes = [nome for nome, caminho in caminhos.items() if not os.path.exists(caminho)]
    if ausentes:
        raise FileNotFoundError(
            f"metadado do FMA incompleto em {diretorio!r}: falta "
            + ", ".join(ausentes)
            + ". Baixe fma_metadata.zip (~358 MiB) de "
            "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip e descompacte "
            "ali, conferindo os SHA-1 do arquivo 'checksums' que vem no zip."
        )
    return caminhos


# ---------------------------------------------------------------------------
# Taxonomia
# ---------------------------------------------------------------------------


class Taxonomia:
    """Os 163 gêneros de ``genres.csv``: título, pai e raiz de topo.

    16 são de topo (``parent == 0``) e 147 são subgêneros, alguns em segundo
    nível (``Rock`` → ``Metal`` → ``Death-Metal``).
    """

    def __init__(self, titulo: dict[int, str], pai: dict[int, int]) -> None:
        self.titulo = titulo
        self.pai = pai
        self.topo = {gid for gid, p in pai.items() if p == 0}

    def raiz(self, gid: int) -> int:
        """Gênero de topo de que ``gid`` descende, com guarda contra ciclo."""
        visto: set[int] = set()
        while self.pai.get(gid, 0) != 0 and gid not in visto:
            visto.add(gid)
            gid = self.pai[gid]
        return gid

    def subgeneros_de(self, ids: Sequence[int]) -> list[int]:
        return [gid for gid in ids if gid not in self.topo and gid in self.titulo]

    def profundidade(self, gid: int) -> int:
        """1 para gênero de topo, 2 para filho dele, e assim por diante."""
        nivel = 1
        visto: set[int] = set()
        while self.pai.get(gid, 0) != 0 and gid not in visto:
            visto.add(gid)
            gid = self.pai[gid]
            nivel += 1
        return nivel

    def no_nivel(self, ids: Sequence[int], nivel: int) -> list[int]:
        """Os gêneros da lista que estão exatamente no nível pedido."""
        return [
            gid for gid in ids if gid in self.titulo and self.profundidade(gid) == nivel
        ]


def carregar_taxonomia(caminho_genres: str) -> Taxonomia:
    import pandas as pd

    genres = pd.read_csv(caminho_genres, index_col=0)
    titulo = {int(gid): str(t) for gid, t in zip(genres.index, genres["title"])}
    pai = {int(gid): int(p) for gid, p in zip(genres.index, genres["parent"])}
    return Taxonomia(titulo, pai)


# ---------------------------------------------------------------------------
# Catálogo
# ---------------------------------------------------------------------------


def construir_catalogo(
    caminho_tracks: str,
    recorte: Recorte | None = None,
    caminho_genres: str | None = None,
) -> tuple[list[Amostra], dict]:
    """Lê ``tracks.csv`` e devolve o recorte pedido mais o diagnóstico.

    Sem ``recorte``, vale o padrão (`small`, nível de topo). Nível de subgênero
    exige ``caminho_genres``, porque o ramo de cada rótulo vem da taxonomia.

    Grupo de artista é o **nome normalizado**, não o ``artist.id``: no `top8` são
    2 302 nomes contra 2 305 ids, e nomes iguais com ids distintos são, na
    prática, o mesmo artista, devendo ser agrupados para evitar o data leakage.

    Grupo de álbum é o ``album.id``.

    A ordem das operações importa e é esta: subconjunto → rótulo pela política →
    artista e álbum utilizáveis → pisos por classe. O piso deve ser aplicado após
    descartar o multirrótulo.
    """
    import pandas as pd

    recorte = recorte or RECORTES[RECORTE_PADRAO]
    if recorte.nivel not in ("topo", "subgenero", "profundidade"):
        raise ValueError(f"nível de rótulo desconhecido: {recorte.nivel!r}")
    if recorte.nivel == "profundidade" and not recorte.profundidade:
        raise ValueError("recorte de nivel='profundidade' precisa de profundidade >= 1")
    if recorte.politica != "unico":
        raise ValueError(
            f"política {recorte.politica!r} não implementada — só 'unico', que "
            "descarta a faixa multirrótulo em vez de escolher um rótulo por ela"
        )

    tracks = pd.read_csv(caminho_tracks, index_col=0, header=[0, 1], low_memory=False)

    limite = ORDEM_DOS_SUBCONJUNTOS[recorte.subconjunto]
    subconjunto = tracks[("set", "subset")].astype(str)
    dentro = subconjunto.map(lambda v: ORDEM_DOS_SUBCONJUNTOS.get(v, 99) <= limite)
    fatia = tracks[dentro]

    artistas = fatia[("artist", "name")].map(normalizar_artista)
    albuns = fatia[("album", "id")]
    album_zero = int((albuns.fillna(-1) == 0).sum())
    # O FMA codifica "faixa sem álbum" como album.id = -1, e não como célula
    # vazia: só `notna()` deixaria o sentinela passar como álbum legítimo e
    # fundiria num único grupo faixas de artistas sem relação. Fica fora antes
    # da equalização, para que os recortes equalizados mantenham o tamanho.
    album_negativo = int((albuns.fillna(0) < 0).sum())
    # Máscaras vetorizadas, não `is not None` dentro do laço: `normalizar_artista`
    # devolve None, mas o pandas pode guardar isso como NaN, e aí `is not None`
    # deixa passar a faixa e o grupo vira a string "nan".
    artista_valido = artistas.notna().tolist()
    album_valido = (albuns.notna() & ~(albuns < 0)).tolist()

    sem_rotulo = 0
    multirrotulo = 0

    if recorte.nivel == "topo":
        rotulos = fatia[("track", "genre_top")]
        sem_rotulo = int(rotulos.isna().sum())
        pares = [
            (None if r != r else (str(r), str(r)))  # (rótulo, ramo); NaN → None
            for r in rotulos
        ]
        nome_do_campo = "track.genre_top"
    else:
        if caminho_genres is None:
            raise ValueError(
                f"recorte {recorte.nome!r} é de subgênero e precisa de genres.csv "
                "para resolver o ramo de topo de cada rótulo"
            )
        taxonomia = carregar_taxonomia(caminho_genres)
        pares = []
        for valor in fatia[("track", "genres")]:
            subs = taxonomia.subgeneros_de(lista_de_ids(valor))
            if not subs:
                sem_rotulo += 1
                pares.append(None)
            elif len(subs) > 1:
                multirrotulo += 1
                pares.append(None)
            else:
                pares.append(
                    (
                        taxonomia.titulo[subs[0]],
                        taxonomia.titulo[taxonomia.raiz(subs[0])],
                    )
                )
        nome_do_campo = "track.genres (subgênero único)"

    if recorte.nivel == "profundidade":
        if caminho_genres is None:
            raise ValueError(
                f"recorte {recorte.nome!r} é por profundidade e precisa de genres.csv"
            )
        taxonomia = carregar_taxonomia(caminho_genres)
        nivel = recorte.profundidade
        sem_rotulo = 0
        multirrotulo = 0
        pares = []
        # `genres_all` e não `genres`: só ele traz os ancestrais, e sem eles uma
        # faixa rotulada apenas com um gênero profundo não teria rótulo nos
        # níveis acima — o que quebraria a comparação entre níveis.
        for valor in fatia[("track", "genres_all")]:
            no_nivel = taxonomia.no_nivel(lista_de_ids(valor), nivel)
            if not no_nivel:
                sem_rotulo += 1
                pares.append(None)
            elif len(no_nivel) > 1:
                multirrotulo += 1
                pares.append(None)
            else:
                pares.append(
                    (
                        taxonomia.titulo[no_nivel[0]],
                        taxonomia.titulo[taxonomia.raiz(no_nivel[0])],
                    )
                )
        nome_do_campo = f"track.genres_all, nível {nivel} da taxonomia (rótulo único)"

    # Contadores do funil, EXCLUSIVOS e na ordem de aplicação: uma faixa é
    # contada uma vez só, pelo primeiro motivo que a derruba. Contá-los de forma
    # independente inflaria a soma — a faixa sem artista utilizável costuma
    # também estar sem rótulo — e o funil deixaria de fechar com o total.
    sem_artista = 0
    sem_album = 0
    for par, tem_artista, tem_album in zip(pares, artista_valido, album_valido):
        if par is None:
            continue
        if not tem_artista:
            sem_artista += 1
        elif not tem_album:
            sem_album += 1

    candidatos = [
        Amostra(
            track_id=int(track_id),
            rotulo=par[0],
            artista=str(artista),
            album=f"ALB{int(album)}",
            ramo=par[1],
        )
        for track_id, par, artista, album, tem_artista, tem_album in zip(
            fatia.index, pares, artistas, albuns, artista_valido, album_valido
        )
        if par is not None and tem_artista and tem_album
    ]

    # Pisos por classe: a classe precisa de artistas suficientes para a
    # validação cruzada agrupada, não só de amostras.
    faixas_por_classe = Counter(a.rotulo for a in candidatos)
    artistas_por_classe: defaultdict[str, set[str]] = defaultdict(set)
    for amostra in candidatos:
        artistas_por_classe[amostra.rotulo].add(amostra.artista)
    aprovadas = {
        classe
        for classe, n in faixas_por_classe.items()
        if n >= recorte.min_faixas
        and len(artistas_por_classe[classe]) >= recorte.min_artistas
    }
    reprovadas = sorted(set(faixas_por_classe) - aprovadas)
    catalogo = [a for a in candidatos if a.rotulo in aprovadas]

    # Controle experimental: corta o número de classes e depois equaliza.
    cortadas_por_max: list[str] = []
    if recorte.max_classes is not None:
        # Maiores primeiro; empate desfeito pelo nome, para ser determinístico.
        ordem = sorted(
            aprovadas, key=lambda c: (-faixas_por_classe[c], c)
        )
        mantidas = set(ordem[: recorte.max_classes])
        cortadas_por_max = sorted(aprovadas - mantidas)
        catalogo = [a for a in catalogo if a.rotulo in mantidas]

    removidas_por_equalizacao = 0
    if recorte.por_classe is not None:
        antes = len(catalogo)
        catalogo = _equalizar(
            catalogo, recorte.por_classe, recorte.semente_equalizacao
        )
        removidas_por_equalizacao = antes - len(catalogo)

    diagnostico = {
        "recorte": recorte.nome,
        "subconjunto": recorte.subconjunto,
        "nivel": recorte.nivel,
        "profundidade": recorte.profundidade,
        "politica": recorte.politica,
        "pisos": {
            "min_faixas": recorte.min_faixas,
            "min_artistas": recorte.min_artistas,
        },
        "controle": {
            "max_classes": recorte.max_classes,
            "por_classe": recorte.por_classe,
            "semente_equalizacao": recorte.semente_equalizacao,
            "classes_cortadas_por_max": cortadas_por_max,
            "faixas_removidas_na_equalizacao": removidas_por_equalizacao,
        },
        "faixas_no_subconjunto": int(len(fatia)),
        "faixas_sem_rotulo": sem_rotulo,
        "faixas_com_mais_de_um_rotulo": multirrotulo,
        "faixas_sem_artista_utilizavel": sem_artista,
        # Cesta do funil: sem id de álbum ou com o sentinela negativo, contada
        # só entre as faixas que passaram pelo rótulo e pelo artista.
        "faixas_sem_album_utilizavel": sem_album,
        # Informativos, sobre o subconjunto inteiro e fora do funil.
        "faixas_com_id_de_album_negativo": album_negativo,
        "faixas_com_id_de_album_zero": album_zero,
        "faixas_abaixo_do_piso": len(candidatos) - len(catalogo),
        "classes_reprovadas_pelo_piso": reprovadas,
        "amostras": len(catalogo),
        "rotulo": nome_do_campo,
        "classes": sorted({a.rotulo for a in catalogo}),
        "artistas": len({a.artista for a in catalogo}),
        "artistas_por_id": int(fatia[("artist", "id")].nunique()),
        "albuns": len({a.album for a in catalogo}),
        "amostras_por_classe": dict(
            sorted(Counter(a.rotulo for a in catalogo).items())
        ),
        # Quantas classes do recorte caem em cada ramo de topo. No nível de
        # subgênero é a leitura que mostra onde a granularidade se concentra:
        # oito das 24 classes de subgênero são do ramo Electronic.
        "classes_por_ramo": dict(
            sorted(
                Counter(
                    ramo for _, ramo in {(a.rotulo, a.ramo) for a in catalogo}
                ).items()
            )
        ),
        "ramo_por_classe": {
            rotulo: ramo for rotulo, ramo in sorted({(a.rotulo, a.ramo) for a in catalogo})
        },
        "grupos": {
            "artista": _estatisticas_de_grupo(
                [a.artista for a in catalogo], [a.rotulo for a in catalogo]
            ),
            "album": _estatisticas_de_grupo(
                [a.album for a in catalogo], [a.rotulo for a in catalogo]
            ),
        },
        "albuns_com_mais_de_um_artista": _grupos_que_cruzam(
            [a.album for a in catalogo], [a.artista for a in catalogo]
        ),
        "assinatura": _assinatura_do_catalogo(catalogo),
    }
    return catalogo, diagnostico


def _equalizar(
    catalogo: list[Amostra], por_classe: int, semente: int
) -> list[Amostra]:
    """Reduz cada classe a exatamente ``por_classe`` faixas, por amostra aleatória.

    A amostra é determinística dada a semente, que integra a definição do recorte e
    é independente da semente da partição. Classe com menos de ``por_classe`` faixas
    entra inteira: cortar classe por falta de faixa é papel do piso, não daqui.
    """
    if por_classe < 1:
        raise ValueError("por_classe do recorte precisa ser >= 1")

    rng = np.random.default_rng(semente)
    por_rotulo: defaultdict[str, list[Amostra]] = defaultdict(list)
    for amostra in catalogo:
        por_rotulo[amostra.rotulo].append(amostra)

    escolhidas: list[Amostra] = []
    for rotulo in sorted(por_rotulo):
        da_classe = sorted(por_rotulo[rotulo], key=lambda a: a.track_id)
        if len(da_classe) <= por_classe:
            escolhidas.extend(da_classe)
            continue
        indices = rng.choice(len(da_classe), size=por_classe, replace=False)
        escolhidas.extend(da_classe[i] for i in sorted(indices))

    # Ordem final estável e independente da ordem de classe.
    return sorted(escolhidas, key=lambda a: a.track_id)


def _estatisticas_de_grupo(grupos: list[str], rotulos: list[str]) -> dict:
    """Caracteriza a estrutura de grupo de um recorte.

    Recebe os vetores de grupo e de rótulo alinhados por faixa e devolve, num
    dicionário, a distribuição dos tamanhos de grupo, quantos grupos atravessam
    mais de uma classe e quantos grupos cada classe tem.

    A grandeza que caracteriza o recorte é a **exposição ao data leakage** ---
    ``fracao_de_faixas_que_pode_vazar``, a fração de faixas em grupos de duas ou
    mais. Não confundir com a mediana de amostras por grupo: a mediana é sobre
    grupos, e no `small` vale 1 por artista enquanto 85% das faixas estão expostas.
    """
    contagem = Counter(grupos)
    tamanhos = list(contagem.values())
    faixas_em_ge2 = sum(t for t in tamanhos if t >= 2)
    total = len(grupos)
    classes_por_grupo: defaultdict[str, set[str]] = defaultdict(set)
    grupos_de_classe: defaultdict[str, set[str]] = defaultdict(set)
    for grupo, rotulo in zip(grupos, rotulos):
        classes_por_grupo[grupo].add(rotulo)
        grupos_de_classe[rotulo].add(grupo)
    grupos_por_classe = {c: len(g) for c, g in sorted(grupos_de_classe.items())}
    return {
        "grupos": len(contagem),
        "grupos_com_2_ou_mais": sum(1 for t in tamanhos if t >= 2),
        "faixas_em_grupos_com_2_ou_mais": faixas_em_ge2,
        "fracao_de_faixas_que_pode_vazar": round(faixas_em_ge2 / total, 4),
        "grupos_com_1_amostra": sum(1 for t in tamanhos if t == 1),
        "tamanho_min": min(tamanhos),
        "tamanho_mediana": statistics.median(tamanhos),
        "tamanho_media": round(sum(tamanhos) / len(tamanhos), 3),
        "tamanho_max": max(tamanhos),
        "fracao_no_maior_grupo": round(max(tamanhos) / total, 4),
        # Grupo que atravessa classes impede estratificação perfeita: o
        # StratifiedGroupKFold aloca o grupo inteiro a uma partição, e o
        # desequilíbrio resultante é medido, não corrigido.
        "grupos_em_mais_de_uma_classe": sum(
            1 for classes in classes_por_grupo.values() if len(classes) > 1
        ),
        # Critério: a classe precisa de mais grupos que partições da
        # validação cruzada, e com folga. É o número que faz uma classe colapsar.
        "grupos_por_classe": grupos_por_classe,
        "grupos_por_classe_min": min(grupos_por_classe.values()),
    }


def _grupos_que_cruzam(grupos: list[str], outro: list[str]) -> int:
    """Quantos grupos reúnem mais de um valor do outro campo.

    Álbum com mais de um artista existe (coletâneas, *splits*): agrupar por álbum
    **não** contém o agrupamento por artista. Os dois modos são instrumentos
    distintos — álbum responde a Mandel & Ellis (ISMIR 2005), artista responde ao
    filtro de Flexer (ISMIR 2007) —, e não um mais estrito que o outro.
    """
    mapa: defaultdict[str, set[str]] = defaultdict(set)
    for grupo, valor in zip(grupos, outro):
        mapa[grupo].add(valor)
    return sum(1 for valores in mapa.values() if len(valores) > 1)


def _assinatura_do_catalogo(catalogo: list[Amostra]) -> str:
    digest = hashlib.sha256()
    for amostra in catalogo:
        digest.update(
            f"{amostra.track_id}:{amostra.rotulo}:{amostra.artista}:{amostra.album};".encode()
        )
    return f"fma-{SUBCONJUNTO}-{len(catalogo)}-{digest.hexdigest()[:12]}"


def conferir(diagnostico: dict, alvo: dict | None = None) -> list[str]:
    """Compara o catálogo com o alvo do recorte. Lista vazia = confere.

    ``descartadas`` é ``faixas_no_subconjunto - amostras``: como ``amostras`` já
    é conferido, declará-lo **fixa o tamanho da entrada**, não a composição da
    saída. Trocar quais faixas caem, na mesma quantidade, passa.
    """
    alvo = alvo if alvo is not None else ALVO_TOP8
    problemas = []
    medido = {
        "amostras": diagnostico["amostras"],
        "classes": len(diagnostico["classes"]),
        "artistas": diagnostico["artistas"],
        "albuns": diagnostico["albuns"],
        "descartadas": diagnostico["faixas_no_subconjunto"] - diagnostico["amostras"],
    }
    for chave, esperado in alvo.items():
        if chave == "colunas":
            continue
        if medido[chave] != esperado:
            problemas.append(
                f"{chave}: medido {medido[chave]:,}, alvo {esperado:,}"
            )
    return problemas


# ---------------------------------------------------------------------------
# Atributos
# ---------------------------------------------------------------------------


def nome_de_coluna(familia: str, agregador: str, numero: str) -> str:
    """``("mfcc", "mean", "01")`` → ``"mfcc.mean.01"``."""
    return f"{familia}.{agregador}.{numero}"


def familia_de(nome: str) -> str:
    return nome.split(".", 1)[0]


def cabecalho(caminho_features: str) -> list[str]:
    """Nomes das 518 colunas, lendo **só** as três linhas de cabeçalho."""
    import csv

    with open(caminho_features, newline="", encoding="utf-8") as fh:
        leitor = csv.reader(fh)
        familia = next(leitor)
        agregador = next(leitor)
        numero = next(leitor)
    # A primeira coluna é o índice (track_id) e não é atributo.
    return [
        nome_de_coluna(f, a, n)
        for f, a, n in zip(familia[1:], agregador[1:], numero[1:])
    ]


def assinatura_das_colunas(nomes: list[str]) -> str:
    digest = hashlib.sha256()
    for nome in nomes:
        digest.update(f"{nome};".encode())
    return f"fma-features-{len(nomes)}col-{digest.hexdigest()[:12]}"
# PUBLICACAO_CORTE_INICIO

class Cache:
    """Recorte de ``features.csv`` persistido em Parquet, indexado por ``track_id``.

    O manifesto guarda a assinatura das colunas. Cache com assinatura diferente é
    **recusado**, não migrado: o `features.csv` do FMA é publicado, e uma
    assinatura nova significa arquivo diferente do que a triagem mediu.
    """

    def __init__(self, caminho: str, nomes: list[str]) -> None:
        self.caminho = caminho
        self.manifesto_caminho = caminho + ".manifesto.json"
        self.nomes = nomes
        self.assinatura = assinatura_das_colunas(nomes)
        self.linhas: dict[int, np.ndarray] = {}
        self._carregar()

    def _carregar(self) -> None:
        if not (
            os.path.exists(self.caminho) and os.path.exists(self.manifesto_caminho)
        ):
            return
        with open(self.manifesto_caminho, encoding="utf-8") as fh:
            manifesto = json.load(fh)
        if manifesto.get("assinatura_colunas") != self.assinatura:
            raise SystemExit(
                "cache de atributos do FMA incompatível:\n"
                f"  arquivo ..: {manifesto.get('assinatura_colunas')}\n"
                f"  features .: {self.assinatura}\n"
                "As colunas do features.csv não são as mesmas que geraram o cache. "
                f"Apague {self.caminho} para reconstruir, em vez de misturar "
                "matrizes de arquivos diferentes."
            )
        import pandas as pd

        tabela = pd.read_parquet(self.caminho)
        faltando = [nome for nome in self.nomes if nome not in tabela.columns]
        if faltando:
            raise SystemExit(
                f"cache {self.caminho} não tem {len(faltando)} coluna(s) do "
                f"features.csv (ex.: {faltando[:3]}). Apague o cache: selecionar "
                "'as colunas que existem' produziria matriz mais estreita em "
                "silêncio."
            )
        valores = tabela[self.nomes].to_numpy(dtype=np.float64)
        for posicao, track_id in enumerate(tabela.index):
            self.linhas[int(track_id)] = valores[posicao]

    def faltando(self, track_ids: list[int]) -> list[int]:
        return [tid for tid in track_ids if tid not in self.linhas]

    def gravar(self) -> None:
        import pandas as pd

        ids = sorted(self.linhas)
        quadro = pd.DataFrame(
            np.vstack([self.linhas[tid] for tid in ids]),
            index=pd.Index(ids, name="track_id"),
            columns=self.nomes,
        )
        os.makedirs(os.path.dirname(self.caminho) or ".", exist_ok=True)
        quadro.to_parquet(self.caminho)
        with open(self.manifesto_caminho, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "fonte": "FMA fma_metadata/features.csv",
                    # O cache guarda as faixas que já foram pedidas, de qualquer
                    # recorte, e cresce conforme aparecem novas. Não é o recorte:
                    # o recorte é o catálogo, e é ele que define a matriz.
                    "conteudo": "faixas já lidas, indexadas por track_id",
                    "assinatura_colunas": self.assinatura,
                    "n_colunas": len(self.nomes),
                    "n_amostras": len(ids),
                    "licenca": (
                        "ambígua para features.csv — não redistribuir "
                        "este arquivo nem o cache"
                    ),
                    "colunas": self.nomes,
                },
                fh,
                ensure_ascii=False,
                indent=1,
            )

    def matriz(self, track_ids: list[int]) -> np.ndarray:
        return np.vstack([self.linhas[tid] for tid in track_ids])
# PUBLICACAO_CORTE_FIM

def carregar_atributos(
    caminho_features: str,
    track_ids: list[int],
    cache_caminho: str,
    *,
    blocos: int = 20000,
    verbose: bool = True,
) -> tuple[np.ndarray, list[str], dict]:
    """Matriz ``(len(track_ids), 518)`` na ordem pedida, do cache ou do CSV.

    A leitura do CSV é em blocos de ``blocos`` linhas e guarda só as faixas
    pedidas: as 106 574 linhas do arquivo nunca ficam todas na memória.
    """
    nomes = cabecalho(caminho_features)
    cache = Cache(cache_caminho, nomes)
    faltando = cache.faltando(track_ids)
    lidas_do_csv = 0

    if faltando:
        import pandas as pd

        if verbose:
            print(
                f"[fma] {len(faltando):,} faixa(s) fora do cache — lendo "
                f"{os.path.basename(caminho_features)} em blocos de {blocos:,}"
            )
        procurados = set(faltando)
        for bloco in pd.read_csv(
            caminho_features, index_col=0, header=[0, 1, 2], chunksize=blocos
        ):
            presentes = [tid for tid in bloco.index if int(tid) in procurados]
            if not presentes:
                continue
            recorte = bloco.loc[presentes]
            valores = recorte.to_numpy(dtype=np.float64)
            for posicao, track_id in enumerate(recorte.index):
                cache.linhas[int(track_id)] = valores[posicao]
                lidas_do_csv += 1
        ainda_faltando = cache.faltando(track_ids)
        if ainda_faltando:
            raise AssertionError(
                f"{len(ainda_faltando)} faixa(s) do catálogo não existem em "
                f"features.csv (ex.: {ainda_faltando[:5]}). tracks.csv e "
                "features.csv têm de cobrir as mesmas 106 574 faixas."
            )
        cache.gravar()
        if verbose:
            print(f"[fma] cache gravado em {cache.caminho}")

    matriz = cache.matriz(track_ids)
    nan_por_coluna = np.isnan(matriz).sum(axis=0)
    diagnostico = {
        "fonte": "FMA fma_metadata/features.csv (descritores publicados)",
        "n_colunas": len(nomes),
        "assinatura_colunas": cache.assinatura,
        "colunas_por_familia": dict(
            sorted(Counter(familia_de(nome) for nome in nomes).items())
        ),
        "agregadores": sorted({nome.split(".")[1] for nome in nomes}),
        "cache": cache.caminho,
        "faixas_lidas_do_csv": lidas_do_csv,
        "faixas_do_cache": len(track_ids) - lidas_do_csv,
        "colunas_com_nan": int((nan_por_coluna > 0).sum()),
        "celulas_nan": int(nan_por_coluna.sum()),
        "colunas_constantes": int(
            sum(1 for coluna in matriz.T if len(np.unique(coluna[~np.isnan(coluna)])) <= 1)
        ),
    }
    return matriz, nomes, diagnostico


def selecionar_familias(
    nomes: list[str], conjunto: str
) -> tuple[np.ndarray, list[str]]:
    """Índices e nomes das colunas do conjunto de famílias pedido.

    ``"todas"`` (518), ``"timbre"`` (224) ou ``"tonal"`` (294).
    """
    if conjunto not in CONJUNTOS_DE_FAMILIA:
        disponiveis = ", ".join(sorted(CONJUNTOS_DE_FAMILIA))
        raise ValueError(
            f"conjunto de famílias {conjunto!r} desconhecido. Disponíveis: "
            f"{disponiveis}"
        )
    familias = CONJUNTOS_DE_FAMILIA[conjunto]
    if familias is None:
        return np.arange(len(nomes)), list(nomes)
    indices = np.array(
        [i for i, nome in enumerate(nomes) if familia_de(nome) in familias], dtype=int
    )
    if len(indices) == 0:
        raise AssertionError(
            f"conjunto {conjunto!r} não casou com nenhuma coluna — as famílias "
            f"esperadas {familias} não estão no cabeçalho do features.csv"
        )
    return indices, [nomes[i] for i in indices]
