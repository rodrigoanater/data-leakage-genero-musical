"""Fonte de dados do experimento — interface explícita entre dado e método.

Todo o restante do código fala com uma única interface: :func:`load_dataset`, que
devolve um :class:`Dataset`. Nenhum outro módulo sabe de onde o dado veio.

O carregador do trabalho é o ``fma-small``: FMA `small`, 7 996 faixas, 8 gêneros,
com os 518 descritores já publicados pelos autores. É o único que devolve
``citable=True`` no recorte completo, e o único de que provém qualquer número
deste trabalho. Os demais não são publicados no apêndice — ver o bloco de corte
adiante.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Callable, Sequence

import numpy as np
from sklearn.datasets import make_classification

# ---------------------------------------------------------------------------
# Contrato de dados
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Dataset:
    """Conjunto rotulado pronto para o pipeline.

    Atributos:
        X: matriz ``(n_amostras, n_atributos)``, **sem** padronização — ela é
            passo do ``Pipeline``, nunca daqui, para não vazar o teste no treino.
        y: códigos inteiros de classe, onde ``i`` corresponde a ``class_names[i]``.
        class_names: nome de cada classe, na ordem dos códigos.
        feature_names: nome de cada coluna de ``X``.
        source: identificador do carregador que produziu o conjunto.
        citable: ``True`` só com dado real e procedência definida. Com dado
            sintético é ``False``, e todo resultado derivado é NÃO CITÁVEL.
        groups: um vetor por modo (``"artista"``, ``"album"``), alinhado a ``X``.
            Mantêm as faixas de um mesmo artista ou álbum inteiras de um lado da
            partição: nos dois lados elas inflam o resultado, porque o
            classificador passa a reconhecer assinatura de produção em vez de
            gênero (efeito álbum / filtro de artista).
        notes: procedência em texto livre, transcrita no log da execução.
    """

    X: np.ndarray
    y: np.ndarray
    class_names: list[str]
    feature_names: list[str]
    source: str
    citable: bool
    groups: dict[str, np.ndarray] = field(default_factory=dict)
    notes: str = ""
    params: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.X.ndim != 2:
            raise ValueError(f"X deve ser bidimensional; recebido {self.X.shape}")
        if self.y.ndim != 1:
            raise ValueError(f"y deve ser unidimensional; recebido {self.y.shape}")
        if len(self.X) != len(self.y):
            raise ValueError(
                f"X e y com tamanhos distintos: {len(self.X)} != {len(self.y)}"
            )
        if self.X.shape[1] != len(self.feature_names):
            raise ValueError(
                "feature_names não descreve todas as colunas de X: "
                f"{self.X.shape[1]} colunas, {len(self.feature_names)} nomes"
            )
        codes = np.unique(self.y)
        if codes.min() < 0 or codes.max() >= len(self.class_names):
            raise ValueError(
                "códigos em y fora da faixa de class_names: "
                f"códigos {codes.tolist()}, {len(self.class_names)} classes"
            )
        if len(codes) < 2:
            raise ValueError("classificação exige ao menos duas classes presentes")
        for mode, vector in self.groups.items():
            if len(vector) != len(self.y):
                raise ValueError(
                    f"vetor de grupos {mode!r} desalinhado com y: "
                    f"{len(vector)} != {len(self.y)}"
                )

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    def class_distribution(self, indices: np.ndarray | None = None) -> dict[str, int]:
        """Contagem de amostras por classe, na ordem dos códigos."""
        y = self.y if indices is None else self.y[indices]
        codes, counts = np.unique(y, return_counts=True)
        distribution = {name: 0 for name in self.class_names}
        for code, count in zip(codes, counts):
            distribution[self.class_names[int(code)]] = int(count)
        return distribution

    def group_vector(self, mode: str) -> np.ndarray | None:
        """Vetor de grupos do modo pedido, ou ``None`` para ``"nenhum"``.

        ``"nenhum"`` desliga o agrupamento: serve apenas para demonstrar, por
        contraste, o quanto a partição agrupada muda o resultado. Não é modo de
        produção.
        """
        if mode == "nenhum":
            return None
        if mode not in self.groups:
            disponiveis = ", ".join(sorted(self.groups)) or "(nenhum)"
            raise ValueError(
                f"modo de agrupamento {mode!r} indisponível neste conjunto. "
                f"Modos oferecidos pelo carregador: {disponiveis}"
            )
        return self.groups[mode]

    def group_summary(self, mode: str) -> dict:
        """Estatísticas do agrupamento: nº de grupos, amostras e grupos por classe."""
        vector = self.group_vector(mode)
        if vector is None:
            return {"modo": mode, "grupos": None}
        unique_groups = np.unique(vector)
        sizes = np.array([int(np.sum(vector == g)) for g in unique_groups])
        groups_per_class: dict[str, int] = {}
        for code, name in enumerate(self.class_names):
            mask = self.y == code
            groups_per_class[name] = int(len(np.unique(vector[mask])))
        return {
            "modo": mode,
            "grupos": int(len(unique_groups)),
            "amostras_por_grupo_min": int(sizes.min()),
            "amostras_por_grupo_mediana": float(np.median(sizes)),
            "amostras_por_grupo_max": int(sizes.max()),
            "grupos_por_classe": groups_per_class,
        }


# PUBLICACAO_CORTE_INICIO ====================================================
#  DAQUI ATÉ O CORTE_FIM: CÓDIGO NÃO USADO NESTE TRABALHO.
#
#  Nenhum número do TCC saiu daqui. É o gerador sintético que serve de
#  *fixture* à suíte de testes, e que produz resultado NÃO CITÁVEL.
#
#  O Apêndice A do TCC NÃO publica este bloco. O apêndice existe para reproduzir
#  os resultados, e este código não produziu nenhum.
#
#  ⚠️  O corte é por MARCADOR, não por número de linha. As duas linhas de corte
#      são casadas por texto pelo `listings`; renomeá-las ou removê-las quebra o
#      apêndice em silêncio: a listagem sai truncada ou vazia, sem erro.
#      Por isso os dois nomes não se repetem em nenhum outro ponto do arquivo.
# ---------------------------------------------------------------------------
# Implementação placeholder (SINTÉTICA — NÃO CITÁVEL)
# ---------------------------------------------------------------------------

SYNTHETIC_DEFAULTS = {
    "n_samples": 400,
    "n_features": 48,
    "n_classes": 4,
    # Desbalanceamento deliberado: o balanceamento entre gêneros não é fixado, e
    # um placeholder balanceado esconderia o problema que as métricas por classe
    # e o class_weight da grade existem para expor.
    "weights": (0.40, 0.30, 0.20, 0.10),
    "class_sep": 1.0,
    # Agrupamento sintético: cada "artista" reúne várias amostras e pertence a uma
    # única classe; cada artista tem alguns "álbuns" que subdividem suas amostras.
    "samples_per_artist": 5,
    "albums_per_artist": 2,
    # Assinatura de produção injetada por construção (desvio-padrão do
    # deslocamento aditivo comum às amostras do mesmo artista/álbum). É o que faz
    # a partição agrupada mudar o resultado — e, sendo injetada, a MAGNITUDE da
    # diferença observada é artificial: prova que o mecanismo funciona, não mede
    # efeito álbum real.
    "artist_effect": 1.0,
    "album_effect": 0.5,
}

GROUPING_MODES = ("artista", "album", "nenhum")


def _derive_informative(n_features: int) -> tuple[int, int]:
    """Quantidade de atributos informativos e redundantes, derivada da dimensão.

    Proporção fixa (1/4 informativos, 1/8 redundantes) para que o placeholder
    permaneça consistente quando ``n_features`` variar, em vez de quebrar com um
    valor absoluto herdado do tamanho padrão.
    """
    n_informative = max(2, n_features // 4)
    n_redundant = max(0, min(n_features // 8, n_features - n_informative))
    return n_informative, n_redundant


def load_synthetic(
    *,
    random_state: int,
    n_samples: int = SYNTHETIC_DEFAULTS["n_samples"],
    n_features: int = SYNTHETIC_DEFAULTS["n_features"],
    n_classes: int = SYNTHETIC_DEFAULTS["n_classes"],
    weights: Sequence[float] | None = SYNTHETIC_DEFAULTS["weights"],
    n_informative: int | None = None,
    n_redundant: int | None = None,
    class_sep: float = SYNTHETIC_DEFAULTS["class_sep"],
    samples_per_artist: int = SYNTHETIC_DEFAULTS["samples_per_artist"],
    albums_per_artist: int = SYNTHETIC_DEFAULTS["albums_per_artist"],
    artist_effect: float = SYNTHETIC_DEFAULTS["artist_effect"],
    album_effect: float = SYNTHETIC_DEFAULTS["album_effect"],
) -> Dataset:
    """Gera dado artificial com ``sklearn.datasets.make_classification``.

    NÃO É MÚSICA. Não há MIDI, não há característica extraída de áudio ou de
    música simbólica, não há rótulo de gênero: as colunas de ``X`` são números
    sem significado musical, e não representam nenhum conjunto de características
    real — a escolha desse conjunto é decisão aberta do autor. O
    objetivo é único: exercitar o pipeline, a busca em grade,
    a partição agrupada e o relatório de métricas com um conjunto desbalanceado
    de tamanho e dimensionalidade plausíveis. Todo escore obtido aqui é
    NÃO CITÁVEL.

    Os grupos (artista e álbum) são sintéticos e carregam uma assinatura aditiva
    injetada de propósito, para que a mecânica de agrupamento seja exercitada de
    verdade — sem assinatura compartilhada, partição agrupada e não agrupada
    dariam o mesmo resultado e o mecanismo passaria não testado. Consequência:
    a diferença medida entre os dois modos aqui **não** estima efeito álbum real.
    """
    derived_informative, derived_redundant = _derive_informative(n_features)
    if n_informative is None:
        n_informative = derived_informative
    if n_redundant is None:
        n_redundant = derived_redundant
    if n_informative + n_redundant > n_features:
        raise ValueError(
            f"n_informative ({n_informative}) + n_redundant ({n_redundant}) "
            f"excede n_features ({n_features})"
        )

    if weights is not None:
        if len(weights) != n_classes:
            raise ValueError(
                f"weights precisa ter {n_classes} valores (um por classe); "
                f"recebido {len(weights)}"
            )
        total = float(sum(weights))
        if total <= 0:
            raise ValueError("weights precisa somar valor positivo")
        weights = [w / total for w in weights]

    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        n_repeated=0,
        n_classes=n_classes,
        n_clusters_per_class=1,
        weights=weights,
        flip_y=0.01,
        class_sep=class_sep,
        shuffle=True,
        random_state=random_state,
    )

    class_names = [f"CLASSE_SINTETICA_{i + 1}" for i in range(n_classes)]
    feature_names = [f"attr_{i:03d}" for i in range(n_features)]

    artists, albums = _synthetic_groups(
        y,
        n_classes=n_classes,
        samples_per_artist=samples_per_artist,
        albums_per_artist=albums_per_artist,
        random_state=random_state,
    )
    X = _inject_group_signature(
        X,
        artists=artists,
        albums=albums,
        artist_effect=artist_effect,
        album_effect=album_effect,
        random_state=random_state,
    )

    return Dataset(
        X=X,
        y=y,
        class_names=class_names,
        feature_names=feature_names,
        source="sintetico",
        citable=False,
        groups={"artista": artists, "album": albums},
        notes=(
            "PLACEHOLDER SINTÉTICO — sklearn.datasets.make_classification, com "
            "grupos (artista/álbum) e assinatura de produção injetados por "
            "construção. Não contém música, MIDI nem rótulo de gênero real. "
            "Existe apenas para validar a mecânica do experimento enquanto a "
            "base real não estiver definida. "
            "Resultados NÃO CITÁVEIS."
        ),
        params={
            "n_samples": n_samples,
            "n_features": n_features,
            "n_classes": n_classes,
            "weights": list(weights) if weights is not None else None,
            "n_informative": n_informative,
            "n_redundant": n_redundant,
            "class_sep": class_sep,
            "flip_y": 0.01,
            "samples_per_artist": samples_per_artist,
            "albums_per_artist": albums_per_artist,
            "artist_effect": artist_effect,
            "album_effect": album_effect,
            "random_state": random_state,
        },
    )


def _synthetic_groups(
    y: np.ndarray,
    *,
    n_classes: int,
    samples_per_artist: int,
    albums_per_artist: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Atribui artista e álbum sintéticos às amostras.

    Cada artista pertence a uma única classe (aproximação do caso comum: artista
    associado a um gênero) e reúne cerca de ``samples_per_artist`` amostras,
    subdivididas em até ``albums_per_artist`` álbuns. Assim há vários grupos por
    classe, condição necessária para ``StratifiedGroupKFold``.
    """
    if samples_per_artist < 1:
        raise ValueError("samples_per_artist precisa ser >= 1")
    if albums_per_artist < 1:
        raise ValueError("albums_per_artist precisa ser >= 1")

    rng = np.random.default_rng(random_state)
    artists = np.empty(len(y), dtype=object)
    albums = np.empty(len(y), dtype=object)
    next_artist = 0

    for code in range(n_classes):
        indices = np.flatnonzero(y == code)
        if len(indices) == 0:
            continue
        rng.shuffle(indices)
        n_artists = max(1, min(len(indices), round(len(indices) / samples_per_artist)))
        for chunk in np.array_split(indices, n_artists):
            if len(chunk) == 0:
                continue
            artist = f"ART{next_artist:03d}"
            next_artist += 1
            artists[chunk] = artist
            n_albums = max(1, min(albums_per_artist, len(chunk)))
            for position, sub in enumerate(np.array_split(chunk, n_albums)):
                albums[sub] = f"{artist}-ALB{position + 1}"

    if any(value is None for value in artists) or any(value is None for value in albums):
        raise AssertionError("amostra sem grupo atribuído")
    return artists, albums


def _inject_group_signature(
    X: np.ndarray,
    *,
    artists: np.ndarray,
    albums: np.ndarray,
    artist_effect: float,
    album_effect: float,
    random_state: int,
) -> np.ndarray:
    """Soma a cada amostra um deslocamento comum ao seu artista e ao seu álbum.

    Emula, de forma grosseira e ARTIFICIAL, a assinatura de produção que faz
    faixas do mesmo artista/álbum se parecerem entre si independentemente do
    gênero. Serve para que a partição agrupada tenha algo a evitar.
    """
    rng = np.random.default_rng(random_state + 1)
    n_features = X.shape[1]
    artist_offsets = {
        artist: rng.normal(0.0, artist_effect, n_features)
        for artist in np.unique(artists)
    }
    album_offsets = {
        album: rng.normal(0.0, album_effect, n_features)
        for album in np.unique(albums)
    }
    offsets = np.vstack(
        [artist_offsets[artists[i]] + album_offsets[albums[i]] for i in range(len(X))]
    )
    return X + offsets



#  Daqui em diante volta o código efetivamente usado no trabalho.
# PUBLICACAO_CORTE_FIM =======================================================
# ---------------------------------------------------------------------------
# Base do trabalho — FMA `small`, descritores já extraídos
# ---------------------------------------------------------------------------

FMA_METADATA_PADRAO = "dados/fma/fma_metadata"
CACHE_FMA_PADRAO = "dados/fma-features-518.parquet"

# Recortes oferecidos, espelhando fma_small.RECORTES para a linha de comando
# poder listá-los sem importar o módulo. Um teste guarda a igualdade.
RECORTES_FMA = (
    "top8",
    "sub24",
    "ctrl-top",
    "ctrl-sub",
    "depth1",
    "depth2",
    "depth3",
)

# Espelha fma_small.CONJUNTOS_DE_FAMILIA para a linha de comando poder oferecer as
# opções sem importar o módulo (que só é carregado dentro do carregador). Um teste
# guarda a igualdade entre os dois.
CONJUNTOS_DE_FAMILIA_FMA = ("todas", "timbre", "tonal")

# Espelha o default de fma_small.Recorte.semente_equalizacao; um teste guarda.
SEMENTE_EQUALIZACAO_PADRAO = 20260820
# Outro sorteio de equalização troca artistas e álbuns, mas não estas chaves.
CHAVES_DO_ALVO_INVARIANTES_AO_SORTEIO = ("amostras", "classes", "descartadas")


def load_fma_small(
    *,
    random_state: int,
    metadata: str = FMA_METADATA_PADRAO,
    cache: str = CACHE_FMA_PADRAO,
    recorte: str = "top8",
    familias: str = "todas",
    por_classe: int | None = None,
    conferir_alvo: bool = True,
    semente_equalizacao: int | None = None,
    verbose: bool = True,
    **kwargs,
) -> Dataset:
    """Base do trabalho: FMA com os descritores publicados.

    Dois recortes, cada um com o alvo que a execução tem de reproduzir --- e
    **divergência interrompe a execução**:

    * **`top8`** (*default*) --- `small`, rótulo ``track.genre_top``: 7 996
      amostras, 8 gêneros de topo, 2 302 artistas, 2 463 álbuns.
    * **`sub24`** --- `medium`, subgênero com rótulo único e pisos de 100 faixas
      / 25 artistas: 6 121 amostras, 24 classes, 1 438 artistas, 1 399 álbuns.
      Granularidade fina, para medir se o data leakage cresce com ela.

    Devolve ``groups`` com artista **e** álbum, que são instrumentos distintos e
    não um contido no outro: no `top8`, 175 álbuns reúnem mais de um artista.
    Não padroniza --- é passo do ``Pipeline`` --- nem extrai, porque os
    descritores já vêm publicados pelos autores da base.

    Args:
        random_state: registrado em ``params``; a leitura é determinística e quem
            consome a semente é a partição.
        metadata: diretório com ``tracks.csv``, ``features.csv`` e ``genres.csv``.
        cache: Parquet com as faixas já lidas. Ausente, é construído lendo o CSV
            de 951 MB em blocos, e acumula os recortes já pedidos.
        recorte: ``"top8"`` ou ``"sub24"``.
        familias: ``"todas"`` (518 colunas), ``"timbre"`` (224) ou ``"tonal"``
            (294). Segue citável: recorte de coluna declarado, não amostra
            reduzida.
        por_classe: usa só as ``N`` primeiras amostras de cada classe. **Modo de
            fumaça**: devolve ``citable=False``.
        conferir_alvo: confere o catálogo contra o alvo do recorte.
        semente_equalizacao: outra que não a do recorte (só em recorte
            equalizado) é ANÁLISE COMPLEMENTAR: confere só as chaves de
            CHAVES_DO_ALVO_INVARIANTES_AO_SORTEIO e registra em ``params``.
    """
    import fma_small

    try:
        alvo_recorte = fma_small.RECORTES[recorte]
    except KeyError:
        disponiveis = ", ".join(sorted(fma_small.RECORTES))
        raise ValueError(
            f"recorte desconhecido: {recorte!r}. Disponíveis: {disponiveis}"
        ) from None

    semente_do_recorte = alvo_recorte.semente_equalizacao
    complementar = semente_equalizacao not in (None, semente_do_recorte)
    if complementar and alvo_recorte.por_classe is None:
        raise ValueError(f"recorte `{recorte}` não é equalizado: semente de "
                         "equalização não tem efeito sobre ele e não é aceita")
    if complementar:
        alvo_recorte = replace(alvo_recorte, semente_equalizacao=semente_equalizacao)

    caminhos = fma_small.resolver_metadata(metadata)
    catalogo, diagnostico = fma_small.construir_catalogo(
        caminhos["tracks.csv"], alvo_recorte, caminhos["genres.csv"]
    )

    if conferir_alvo:
        alvo = {k: v for k, v in alvo_recorte.alvo.items()
                if not complementar or k in CHAVES_DO_ALVO_INVARIANTES_AO_SORTEIO}
        problemas = fma_small.conferir(diagnostico, alvo)
        if problemas:
            raise AssertionError(
                f"catálogo divergiu do alvo do recorte `{alvo_recorte.nome}` — "
                "divergência é defeito, não arredondamento:\n  "
                + "\n  ".join(problemas)
            )

    completo = por_classe is None
    if not completo:
        por_rotulo: dict[str, int] = {}
        selecionadas = []
        for amostra in catalogo:
            usados = por_rotulo.get(amostra.rotulo, 0)
            if usados < por_classe:
                selecionadas.append(amostra)
                por_rotulo[amostra.rotulo] = usados + 1
        catalogo = selecionadas

    matriz, nomes, diag_atributos = fma_small.carregar_atributos(
        caminhos["features.csv"],
        [a.track_id for a in catalogo],
        cache,
        verbose=verbose,
    )

    if conferir_alvo:
        divergencias = []
        esperado_colunas = alvo_recorte.alvo["colunas"]
        if len(nomes) != esperado_colunas:
            divergencias.append(
                f"colunas: medido {len(nomes)}, alvo {esperado_colunas}"
            )
        if diag_atributos["celulas_nan"]:
            divergencias.append(
                f"{diag_atributos['celulas_nan']} célula(s) NaN em "
                f"{diag_atributos['colunas_com_nan']} coluna(s) — medida zero"
            )
        if divergencias:
            raise AssertionError(
                f"atributos divergiram do alvo do recorte:\n  "
                + "\n  ".join(divergencias)
            )

    indices, feature_names = fma_small.selecionar_familias(nomes, familias)
    X = matriz[:, indices]

    class_names = sorted({a.rotulo for a in catalogo})
    codigo = {nome: i for i, nome in enumerate(class_names)}
    y = np.array([codigo[a.rotulo] for a in catalogo], dtype=int)
    artistas = np.array([a.artista for a in catalogo], dtype=object)
    albuns = np.array([a.album for a in catalogo], dtype=object)

    motivo = None
    if not completo:
        motivo = (
            f"amostra de fumaça: {por_classe} por classe, {len(catalogo)} "
            f"amostras — NÃO é o recorte `{alvo_recorte.nome}`"
        )
    if alvo_recorte.nivel == "topo":
        descricao_do_rotulo = (
            f"{len(class_names)} gêneros de topo, rótulo track.genre_top "
            "(single-label na base)"
        )
    else:
        descricao_do_rotulo = (
            f"{len(class_names)} subgêneros da taxonomia (rótulo único em "
            f"{'track.genres_all' if alvo_recorte.nivel == 'profundidade' else 'track.genres'}; "
            f"pisos de {alvo_recorte.min_faixas} faixas e {alvo_recorte.min_artistas} artistas "
            f"por classe), distribuídos em {len(diagnostico['classes_por_ramo'])} ramos de topo"
        )
    notes = (
        "FMA (Free Music Archive, Defferrard et al., ISMIR 2017), subconjunto "
        f"`{alvo_recorte.subconjunto}`, recorte `{alvo_recorte.nome}`: "
        f"{len(catalogo)} faixas, {descricao_do_rotulo}. Descritores publicados "
        f"pelos autores: {len(feature_names)} de {len(nomes)} colunas de "
        f"features.csv (conjunto de famílias: {familias}); nenhuma extração "
        "própria. Agrupamento por artista (nome normalizado) e por álbum "
        "(album.id), os dois presentes na base. Licença de features.csv ambígua: "
        "o arquivo e o cache derivado NÃO são redistribuídos no "
        "repositório."
    )
    if motivo:
        notes += f" ATENÇÃO — {motivo}: resultados NÃO CITÁVEIS."
    if complementar:
        notes += (f" ANÁLISE COMPLEMENTAR — semente de equalização {semente_equalizacao}"
                  f" no lugar da {semente_do_recorte} que define o recorte: outra"
                  f" amostra de {alvo_recorte.por_classe} faixas por classe do mesmo pool.")

    dataset = Dataset(
        X=X,
        y=y,
        class_names=class_names,
        feature_names=feature_names,
        source="fma-small",
        citable=completo,
        groups={"artista": artistas, "album": albuns},
        notes=notes,
        params={
            "base": "FMA",
            "config": alvo_recorte.subconjunto,
            "citacao": "Defferrard et al., ISMIR 2017",
            "licenca": "código MIT; metadado CC BY 4.0; features.csv AMBÍGUO",
            "recorte": alvo_recorte.nome,
            "recorte_descricao": alvo_recorte.descricao,
            "nivel_do_rotulo": alvo_recorte.nivel,
            "politica_de_rotulo": alvo_recorte.politica,
            "pisos": diagnostico["pisos"],
            "rotulo": diagnostico["rotulo"],
            "assinatura_do_recorte": diagnostico["assinatura"],
            "alvo": alvo_recorte.alvo,
            "funil": {
                "faixas_no_subconjunto": diagnostico["faixas_no_subconjunto"],
                "faixas_sem_rotulo": diagnostico["faixas_sem_rotulo"],
                "faixas_com_mais_de_um_rotulo": diagnostico[
                    "faixas_com_mais_de_um_rotulo"
                ],
                "faixas_sem_artista_utilizavel": diagnostico[
                    "faixas_sem_artista_utilizavel"
                ],
                "faixas_sem_album_utilizavel": diagnostico[
                    "faixas_sem_album_utilizavel"
                ],
                "faixas_abaixo_do_piso": diagnostico["faixas_abaixo_do_piso"],
                "classes_reprovadas_pelo_piso": diagnostico[
                    "classes_reprovadas_pelo_piso"
                ],
            },
            "catalogo_amostras": diagnostico["amostras"],
            "catalogo_classes": len(diagnostico["classes"]),
            "catalogo_artistas": diagnostico["artistas"],
            "catalogo_albuns": diagnostico["albuns"],
            "amostras_por_classe": diagnostico["amostras_por_classe"],
            "classes_por_ramo": diagnostico["classes_por_ramo"],
            "ramo_por_classe": diagnostico["ramo_por_classe"],
            "grupos": diagnostico["grupos"],
            "albuns_com_mais_de_um_artista": diagnostico[
                "albuns_com_mais_de_um_artista"
            ],
            "recorte_completo": completo,
            "por_classe": por_classe,
            "familias": familias,
            "n_colunas_disponiveis": len(nomes),
            "atributos": diag_atributos,
            "random_state": random_state,
            "motivo_nao_citavel": motivo,
        },
    )
    if complementar:  # só aqui: a execução padrão segue byte a byte igual
        conferidas = {*CHAVES_DO_ALVO_INVARIANTES_AO_SORTEIO, "colunas"}
        dataset.params["equalizacao_complementar"] = {
            "semente_equalizacao": semente_equalizacao,
            "semente_equalizacao_do_recorte": semente_do_recorte,
            "alvo_conferido": conferir_alvo,
            "chaves_do_alvo_conferidas": sorted(conferidas),
            "chaves_do_alvo_dispensadas": sorted(set(alvo_recorte.alvo) - conferidas),
        }
    return dataset


# ---------------------------------------------------------------------------
# Registro de carregadores
# ---------------------------------------------------------------------------

LOADERS: dict[str, Callable[..., Dataset]] = {
    "sintetico": load_synthetic,
    "fma-small": load_fma_small,
}

# Por padrão usa o sintético; a base real deve ser passada explicitamente
# (`--dataset fma-small`).
DEFAULT_LOADER = "sintetico"


def load_dataset(name: str = DEFAULT_LOADER, *, random_state: int, **kwargs) -> Dataset:
    """Carrega um conjunto pelo nome registrado em :data:`LOADERS`.

    Args:
        name: identificador do carregador.
        random_state: semente repassada ao carregador (registrada no log).
        **kwargs: parâmetros específicos do carregador.
    """
    try:
        loader = LOADERS[name]
    except KeyError:
        disponiveis = ", ".join(sorted(LOADERS))
        raise ValueError(
            f"carregador desconhecido: {name!r}. Disponíveis: {disponiveis}"
        ) from None
    dataset = loader(random_state=random_state, **kwargs)
    if dataset.source != name:
        raise AssertionError(
            f"carregador {name!r} declarou source={dataset.source!r}"
        )
    return dataset
