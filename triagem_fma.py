"""Triagem do FMA contra os critérios da D012 — só metadados e atributos.

O FMA (*Free Music Archive*, Defferrard et al., ISMIR 2017) é candidato a
substituir o GigaMIDI **se** o trabalho aceitar atributos derivados de áudio em
vez de simbólicos. Esta triagem responde às mesmas perguntas que decidiram o
recorte do GigaMIDI (D019, D020), para que a comparação seja lado a lado:

1. largura real de ``features.csv`` e quantas colunas têm ``NaN``;
2. colunas de ``tracks.csv``, com identificador de **artista** e de **álbum**;
3. **artistas distintos por gênero** — o número decisivo da D012 — nos três
   subconjuntos (`small`, `medium`, `large`);
4. amostras por artista;
5. efeito de pisos de artistas e de amostras por classe;
6. **famílias de atributo separáveis por prefixo de coluna** — insumo para
   testar a constatação de Flexer (ISMIR 2007) de que representações espectrais
   degradam mais sob filtro de artista que as rítmicas;
7. licença, transcrita da fonte.

**Não** implementa carregador, **não** escolhe subconjunto nem gêneros, e **não**
baixa áudio: só ``fma_metadata.zip``. Nenhum arquivo do GigaMIDI é tocado.

Estrutura dos arquivos, conferida no próprio arquivo:

* ``tracks.csv`` — cabeçalho de **2 níveis** (grupo: ``album``/``artist``/``set``/
  ``track``; campo), índice ``track_id``;
* ``features.csv`` — cabeçalho de **3 níveis** (``feature``: família;
  ``statistics``: agregador; ``number``: índice do coeficiente), índice
  ``track_id``;
* ``genres.csv`` — ``genre_id``, ``#tracks``, ``parent``, ``title``, ``top_level``.
"""

from __future__ import annotations

import argparse
import ast
import json
import statistics
from collections import Counter, defaultdict

SUBCONJUNTOS = ("small", "medium", "large")
K_PARTICOES = 5

# Pisos do item 5: (mínimo de artistas por classe, mínimo de amostras por classe).
PISOS_PADRAO = [(5, 0), (10, 0), (25, 0), (50, 0), (10, 200), (25, 300)]

# Valores de artista que não identificam artista. Mesma regra aplicada ao
# GigaMIDI, para que a comparação seja de igual para igual.
ARTISTAS_SUSPEITOS = {
    "",
    "unknown",
    "unknown artist",
    "various",
    "various artists",
    "va",
    "n/a",
    "none",
    "null",
    "nan",
    "-",
    "?",
    "traditional",
    "trad",
    "trad.",
    "misc",
    "untitled",
    # Acrescentadas por casamento EXATO, nome a nome, depois de conferidas na
    # base (2026-10-04). Não trocar por expressão regular nem por substring:
    # ambas pegam nomes próprios (`anonymous choir`, `v.a.g.u.e.`, `garmisch`).
    "anonymous",
    "anon",
    "(none given)",
    "salon bruit (various artists)",
    "antique phonograph music program [various artists]",
    "various artists [chinstrap music]",
    "various artists [elementperspective]",
    "old town school of folk music (various)",
    "various @ semlabel",
    "varios artistas",
    "hexawe (various artists)",
    "v.a. vol 1 (shaman herrera, maximiliano prietto, werner schneider)",
}


# ---------------------------------------------------------------------------
# Leitura
# ---------------------------------------------------------------------------


def carregar_tracks(caminho: str):
    """``tracks.csv`` com o cabeçalho de dois níveis preservado."""
    import pandas as pd

    return pd.read_csv(caminho, index_col=0, header=[0, 1], low_memory=False)


def carregar_genres(caminho: str):
    import pandas as pd

    return pd.read_csv(caminho, index_col=0)


def cabecalho_features(caminho: str) -> list[tuple[str, str, str]]:
    """Lê **somente** as três linhas de cabeçalho de ``features.csv``.

    Serve ao item 1 e ao item 6 sem carregar 951 MB.
    """
    import csv

    with open(caminho, newline="", encoding="utf-8") as fh:
        leitor = csv.reader(fh)
        familia = next(leitor)
        estatistica = next(leitor)
        numero = next(leitor)
    # A primeira coluna é o índice (``track_id``): fora da contagem de atributos.
    return list(zip(familia[1:], estatistica[1:], numero[1:]))


def carregar_features(caminho: str):
    import pandas as pd

    return pd.read_csv(caminho, index_col=0, header=[0, 1, 2])


# ---------------------------------------------------------------------------
# Identificação de artista e de gênero
# ---------------------------------------------------------------------------


def normalizar_artista(valor: object) -> str | None:
    """Nome de artista utilizável como grupo, ou ``None``."""
    if valor is None:
        return None
    texto = str(valor).strip()
    if not texto or texto.lower() == "nan":
        return None
    chave = " ".join(texto.split()).casefold()
    if chave in ARTISTAS_SUSPEITOS:
        return None
    return chave


def _lista_de_ids(valor: object) -> list[int]:
    """Converte ``"[21, 38]"`` em ``[21, 38]``; devolve ``[]`` quando vazio."""
    if valor is None:
        return []
    texto = str(valor).strip()
    if not texto or texto in {"[]", "nan"}:
        return []
    try:
        interpretado = ast.literal_eval(texto)
    except (ValueError, SyntaxError):
        return []
    if isinstance(interpretado, (list, tuple)):
        return [int(v) for v in interpretado]
    return [int(interpretado)]


# ---------------------------------------------------------------------------
# Itens 1 e 6 — atributos e famílias
# ---------------------------------------------------------------------------


def item1_e_6(caminho_features: str, contar_nan: bool) -> dict:
    colunas = cabecalho_features(caminho_features)
    familias: Counter[str] = Counter()
    estatisticas: Counter[str] = Counter()
    for familia, estatistica, _numero in colunas:
        familias[familia] += 1
        estatisticas[estatistica] += 1

    # Coeficientes por família: quantos valores distintos de "number" existem.
    coeficientes: defaultdict[str, set[str]] = defaultdict(set)
    for familia, _estatistica, numero in colunas:
        coeficientes[familia].add(numero)

    resultado = {
        "n_colunas_de_atributo": len(colunas),
        "n_familias": len(familias),
        "colunas_por_familia": dict(familias.most_common()),
        "coeficientes_por_familia": {
            k: len(v) for k, v in sorted(coeficientes.items())
        },
        "agregadores": dict(estatisticas.most_common()),
        "n_agregadores": len(estatisticas),
    }

    if contar_nan:
        import numpy as np

        features = carregar_features(caminho_features)
        nulos = features.isna().sum()
        por_familia_nan: Counter[str] = Counter()
        for coluna, quantidade in nulos.items():
            if quantidade:
                por_familia_nan[coluna[0]] += 1
        resultado.update(
            {
                "n_faixas_em_features": int(len(features)),
                "colunas_com_nan": int((nulos > 0).sum()),
                "celulas_nan": int(nulos.sum()),
                "faixas_com_algum_nan": int(features.isna().any(axis=1).sum()),
                "colunas_com_nan_por_familia": dict(por_familia_nan.most_common()),
                "colunas_constantes": int((features.nunique(dropna=True) <= 1).sum()),
            }
        )
    return resultado


# ---------------------------------------------------------------------------
# Item 2 — colunas de tracks.csv
# ---------------------------------------------------------------------------


def sentinelas_de_agrupamento(tracks) -> dict:
    """Sentinelas de ausência nos ids que servem de grupo.

    ``faixas_sem_id_de_*`` só pega ausência declarada como célula vazia, e não é
    assim que o FMA codifica álbum ausente: ele grava ``album.id = -1``, com
    ``album.title`` vazio e ``album.tracks = -1``. O id está presente, o álbum
    não existe, e um sentinela desses vira **um grupo único** reunindo faixas de
    centenas de artistas — sem que nada acuse, porque a coluna não tem nulo.

    Medido aqui para que a afirmação de que não há marcador de "sem álbum" seja
    verificável no artefato em vez de deduzida da ausência de nulo (D143).
    """
    import pandas as pd

    def _sentinelas(coluna) -> dict:
        numerico = pd.to_numeric(coluna, errors="coerce")
        negativos = numerico[numerico < 0]
        return {
            "faixas_com_id_zero": int((numerico == 0).sum()),
            "faixas_com_id_negativo": int(len(negativos)),
            "valores_negativos": sorted({int(v) for v in negativos}),
            "faixas_com_id_nao_numerico": int(
                (numerico.isna() & coluna.notna()).sum()
            ),
        }

    resultado = {
        "album_id": _sentinelas(tracks[("album", "id")]),
        "artist_id": _sentinelas(tracks[("artist", "id")]),
    }

    # Corroboração cruzada: se o `-1` é ausência, o título e a contagem de faixas
    # do álbum precisam faltar nas MESMAS faixas. Coincidir é o que distingue
    # sentinela de id legítimo que por acaso é negativo.
    album_negativo = pd.to_numeric(tracks[("album", "id")], errors="coerce") < 0
    if ("album", "title") in tracks.columns:
        titulo = tracks[("album", "title")]
        resultado["faixas_sem_titulo_de_album"] = int(titulo.isna().sum())
        resultado["sem_titulo_e_id_negativo"] = int(
            (titulo.isna() & album_negativo).sum()
        )
    if ("album", "tracks") in tracks.columns:
        n_faixas_do_album = pd.to_numeric(tracks[("album", "tracks")], errors="coerce")
        resultado["album_tracks_negativo"] = int((n_faixas_do_album < 0).sum())
        resultado["album_tracks_negativo_e_id_negativo"] = int(
            ((n_faixas_do_album < 0) & album_negativo).sum()
        )

    # Um sentinela de álbum é grave na medida em que agrega artistas distintos:
    # é isso que o transforma em grupo grande e heterogêneo.
    artistas = tracks[("artist", "name")].map(normalizar_artista)
    resultado["artistas_distintos_sob_id_de_album_negativo"] = int(
        artistas[album_negativo].dropna().nunique()
    )
    return resultado


def item2(tracks, genres) -> dict:
    colunas = [f"{a}.{b}" for a, b in tracks.columns]
    tem = set(colunas)
    generos_top = tracks[("track", "genre_top")]
    generos_lista = tracks[("track", "genres")].map(_lista_de_ids)
    generos_all = tracks[("track", "genres_all")].map(_lista_de_ids)
    return {
        "n_faixas": int(len(tracks)),
        "n_colunas": len(colunas),
        "colunas": colunas,
        "tem_id_de_artista": "artist.id" in tem,
        "tem_nome_de_artista": "artist.name" in tem,
        "tem_id_de_album": "album.id" in tem,
        "tem_titulo_de_album": "album.title" in tem,
        "artistas_distintos_por_id": int(tracks[("artist", "id")].nunique()),
        "artistas_distintos_por_nome": int(tracks[("artist", "name")].nunique()),
        "albuns_distintos_por_id": int(tracks[("album", "id")].nunique()),
        "faixas_sem_id_de_artista": int(tracks[("artist", "id")].isna().sum()),
        "faixas_sem_id_de_album": int(tracks[("album", "id")].isna().sum()),
        "sentinelas_de_agrupamento": sentinelas_de_agrupamento(tracks),
        "genero": {
            "genre_top_preenchido": int(generos_top.notna().sum()),
            "genre_top_distintos": int(generos_top.nunique()),
            "genres_nao_vazio": int((generos_lista.map(len) > 0).sum()),
            "genres_all_nao_vazio": int((generos_all.map(len) > 0).sum()),
            "media_de_genres_por_faixa": round(float(generos_lista.map(len).mean()), 3),
            "media_de_genres_all_por_faixa": round(
                float(generos_all.map(len).mean()), 3
            ),
            "distribuicao_de_n_genres": dict(
                sorted(Counter(generos_lista.map(len)).items())
            ),
        },
        "subconjuntos": {
            str(k): int(v)
            for k, v in tracks[("set", "subset")].value_counts().items()
        },
        "splits_nativos": {
            str(k): int(v)
            for k, v in tracks[("set", "split")].value_counts().items()
        },
        "n_generos_no_catalogo": int(len(genres)),
        "n_generos_de_topo": int((genres["parent"] == 0).sum()),
    }


# ---------------------------------------------------------------------------
# Itens 3, 4 e 5 — por subconjunto
# ---------------------------------------------------------------------------


def _mascara_subconjunto(tracks, subconjunto: str):
    """Máscara do subconjunto. `small` ⊂ `medium` ⊂ `large`, e isso é verificado."""
    coluna = tracks[("set", "subset")].astype(str)
    ordem = {"small": 0, "medium": 1, "large": 2}
    limite = ordem[subconjunto]
    return coluna.map(lambda v: ordem.get(v, 99) <= limite)


def analisar_subconjunto(tracks, subconjunto: str, pisos) -> dict:
    mascara = _mascara_subconjunto(tracks, subconjunto)
    recorte = tracks[mascara]
    rotulos = recorte[("track", "genre_top")]
    artistas = recorte[("artist", "name")].map(normalizar_artista)
    ids_artista = recorte[("artist", "id")]

    validas = rotulos.notna() & artistas.notna()
    n_sem_rotulo = int((~rotulos.notna()).sum())
    n_sem_artista = int((~artistas.notna()).sum())

    amostras_por_genero: Counter[str] = Counter()
    artistas_por_genero: defaultdict[str, set[str]] = defaultdict(set)
    ids_por_genero: defaultdict[str, set[int]] = defaultdict(set)
    amostras_por_artista: Counter[str] = Counter()
    for rotulo, artista, id_artista in zip(
        rotulos[validas], artistas[validas], ids_artista[validas]
    ):
        amostras_por_genero[str(rotulo)] += 1
        artistas_por_genero[str(rotulo)].add(artista)
        if id_artista == id_artista:  # não-NaN
            ids_por_genero[str(rotulo)].add(int(id_artista))
        amostras_por_artista[artista] += 1

    tabela = []
    for genero, n in amostras_por_genero.most_common():
        n_artistas = len(artistas_por_genero[genero])
        tabela.append(
            {
                "genero": genero,
                "amostras": n,
                "artistas_distintos": n_artistas,
                "artistas_distintos_por_id": len(ids_por_genero[genero]),
                "amostras_por_artista": round(n / n_artistas, 2) if n_artistas else None,
                "sustenta_k5": n_artistas >= K_PARTICOES,
            }
        )

    resultado: dict = {
        "subconjunto": subconjunto,
        "faixas_no_subconjunto": int(len(recorte)),
        "faixas_sem_genre_top": n_sem_rotulo,
        "faixas_sem_artista_utilizavel": n_sem_artista,
        "faixas_utilizaveis": int(validas.sum()),
        "n_generos": len(tabela),
        "distribuicao": tabela,
    }
    # Estrutura de grupos sobre as faixas utilizáveis: quantos nomes
    # normalizados contra quantos identificadores numéricos, e quantos álbuns
    # reúnem mais de um artista (coletâneas e discos divididos).
    albuns = recorte[("album", "id")]
    com_album = validas & albuns.notna() & (albuns >= 0)
    artistas_por_album = artistas[com_album].groupby(albuns[com_album]).nunique()
    multiplos = set(artistas_por_album[artistas_por_album > 1].index)
    faixas_multiplos = int(albuns[com_album].isin(multiplos).sum())
    resultado["agrupamento"] = {
        "nomes_de_artista": int(artistas[validas].nunique()),
        "ids_de_artista": int(ids_artista[validas].nunique()),
        "albuns_com_mais_de_um_artista": len(multiplos),
        "faixas_em_albuns_com_mais_de_um_artista": faixas_multiplos,
        "fracao_das_utilizaveis": round(faixas_multiplos / int(validas.sum()), 4)
        if int(validas.sum())
        else None,
    }
    if tabela:
        amostras = [linha["amostras"] for linha in tabela]
        arts = [linha["artistas_distintos"] for linha in tabela]
        resultado["agregado"] = {
            "amostras_total": sum(amostras),
            "amostras_min": min(amostras),
            "amostras_mediana": statistics.median(amostras),
            "amostras_max": max(amostras),
            "desbalanceamento_max_min": round(max(amostras) / min(amostras), 2),
            "artistas_min": min(arts),
            "artistas_mediana": statistics.median(arts),
            "artistas_max": max(arts),
            "n_generos_que_sustentam_k5": sum(1 for l in tabela if l["sustenta_k5"]),
            "generos_que_nao_sustentam_k5": [
                linha["genero"] for linha in tabela if not linha["sustenta_k5"]
            ],
        }
    if amostras_por_artista:
        valores = list(amostras_por_artista.values())
        total = sum(valores)
        resultado["amostras_por_artista"] = {
            "n_artistas": len(valores),
            "amostras": total,
            "min": min(valores),
            "mediana": statistics.median(valores),
            "media": round(total / len(valores), 3),
            "max": max(valores),
            "p90": _percentil(valores, 90),
            "p99": _percentil(valores, 99),
            "n_artistas_com_1_amostra": sum(1 for v in valores if v == 1),
            "fracao_no_maior": round(max(valores) / total, 4),
            "fracao_nos_10_maiores": round(
                sum(v for _, v in amostras_por_artista.most_common(10)) / total, 4
            ),
            "top_15": amostras_por_artista.most_common(15),
        }
    resultado["pisos"] = []
    for min_artistas, min_amostras in pisos:
        aprovados = [
            linha
            for linha in tabela
            if linha["artistas_distintos"] >= min_artistas
            and linha["amostras"] >= min_amostras
        ]
        uniao: set[str] = set()
        for linha in aprovados:
            uniao |= artistas_por_genero[linha["genero"]]
        resultado["pisos"].append(
            {
                "min_artistas": min_artistas,
                "min_amostras": min_amostras,
                "n_generos": len(aprovados),
                "generos": [linha["genero"] for linha in aprovados],
                "amostras": sum(linha["amostras"] for linha in aprovados),
                "artistas_no_recorte": len(uniao),
            }
        )
    return resultado


def _percentil(valores, p: float) -> float:
    ordenado = sorted(valores)
    if not ordenado:
        return float("nan")
    k = (len(ordenado) - 1) * p / 100.0
    baixo = int(k)
    alto = min(baixo + 1, len(ordenado) - 1)
    return ordenado[baixo] + (ordenado[alto] - ordenado[baixo]) * (k - baixo)


# ---------------------------------------------------------------------------
# Relatório
# ---------------------------------------------------------------------------


def imprimir(resultado: dict, limite_generos: int) -> None:
    print("=" * 78)
    print("FMA — triagem contra os critérios da D012")
    print("=" * 78)

    a = resultado["item_1_6_atributos"]
    print()
    print("ITEM 1 — largura real de features.csv")
    print(f"  colunas de atributo ....... {a['n_colunas_de_atributo']:,}")
    print(f"  famílias .................. {a['n_familias']}")
    print(f"  agregadores ............... {a['n_agregadores']} {list(a['agregadores'])}")
    if "colunas_com_nan" in a:
        print(f"  faixas em features.csv .... {a['n_faixas_em_features']:,}")
        print(f"  colunas com NaN ........... {a['colunas_com_nan']:,}")
        print(f"  células NaN ............... {a['celulas_nan']:,}")
        print(f"  faixas com algum NaN ...... {a['faixas_com_algum_nan']:,}")
        print(f"  colunas constantes ........ {a['colunas_constantes']:,}")

    print()
    print("ITEM 6 — famílias de atributo (separáveis pelo 1º nível do cabeçalho)")
    print(f"  {'família':<22} {'colunas':>8} {'coeficientes':>13}")
    for familia, n in a["colunas_por_familia"].items():
        print(f"  {familia:<22} {n:>8} {a['coeficientes_por_familia'][familia]:>13}")

    t = resultado["item_2_tracks"]
    print()
    print("ITEM 2 — tracks.csv")
    print(f"  faixas .................... {t['n_faixas']:,}")
    print(f"  colunas ................... {t['n_colunas']}")
    print(f"  id de artista ............. {t['tem_id_de_artista']}  "
          f"(distintos: {t['artistas_distintos_por_id']:,})")
    print(f"  nome de artista ........... {t['tem_nome_de_artista']}  "
          f"(distintos: {t['artistas_distintos_por_nome']:,})")
    print(f"  id de álbum ............... {t['tem_id_de_album']}  "
          f"(distintos: {t['albuns_distintos_por_id']:,})")
    print(f"  faixas sem id de artista .. {t['faixas_sem_id_de_artista']:,}")
    print(f"  faixas sem id de álbum .... {t['faixas_sem_id_de_album']:,}")
    s = t["sentinelas_de_agrupamento"]
    for campo, rotulo in (("album_id", "álbum"), ("artist_id", "artista")):
        d = s[campo]
        print(f"  sentinelas em id de {rotulo:<8} zero: {d['faixas_com_id_zero']:,}  "
              f"negativo: {d['faixas_com_id_negativo']:,} {d['valores_negativos']}  "
              f"não numérico: {d['faixas_com_id_nao_numerico']:,}")
    if "sem_titulo_e_id_negativo" in s:
        print(f"  álbum sem título .......... {s['faixas_sem_titulo_de_album']:,} "
              f"({s['sem_titulo_e_id_negativo']:,} com id negativo)")
    print("  artistas sob id de álbum negativo "
          f"{s['artistas_distintos_sob_id_de_album_negativo']:,}")
    g = t["genero"]
    print(f"  genre_top preenchido ...... {g['genre_top_preenchido']:,} "
          f"({g['genre_top_distintos']} valores distintos)")
    print(f"  genres (lista) não vazio .. {g['genres_nao_vazio']:,} "
          f"(média {g['media_de_genres_por_faixa']} por faixa)")
    print(f"  genres_all não vazio ...... {g['genres_all_nao_vazio']:,} "
          f"(média {g['media_de_genres_all_por_faixa']})")
    print(f"  subconjuntos .............. {t['subconjuntos']}")
    print(f"  splits nativos ............ {t['splits_nativos']}")
    print(f"  gêneros no catálogo ....... {t['n_generos_no_catalogo']} "
          f"({t['n_generos_de_topo']} de topo)")

    for chave in SUBCONJUNTOS:
        s = resultado["itens_3_4_5_por_subconjunto"].get(chave)
        if not s:
            continue
        print()
        print("=" * 78)
        print(f"SUBCONJUNTO '{chave}' — {s['faixas_no_subconjunto']:,} faixas")
        print("=" * 78)
        print(f"  sem genre_top ............. {s['faixas_sem_genre_top']:,}")
        print(f"  sem artista utilizável .... {s['faixas_sem_artista_utilizavel']:,}")
        print(f"  utilizáveis ............... {s['faixas_utilizaveis']:,}")
        ag = s.get("agregado")
        print()
        print("  ITEM 3 — artistas distintos por gênero")
        print(f"    {'gênero':<26} {'amostras':>9} {'artistas':>9} {'am/art':>8} {'k=5':>5}")
        for linha in s["distribuicao"][:limite_generos]:
            print(
                f"    {linha['genero'][:26]:<26} {linha['amostras']:>9,} "
                f"{linha['artistas_distintos']:>9,} "
                f"{str(linha['amostras_por_artista']):>8} "
                f"{'ok' if linha['sustenta_k5'] else 'NÃO':>5}"
            )
        if len(s["distribuicao"]) > limite_generos:
            print(f"    ... e {len(s['distribuicao']) - limite_generos} gêneros menores")
        if ag:
            print(
                f"    amostras min/mediana/max = {ag['amostras_min']:,}/"
                f"{ag['amostras_mediana']:,}/{ag['amostras_max']:,} | "
                f"desbalanceamento {ag['desbalanceamento_max_min']}"
            )
            print(
                f"    artistas por classe min/mediana/max = {ag['artistas_min']:,}/"
                f"{ag['artistas_mediana']:,}/{ag['artistas_max']:,}"
            )
            print(
                f"    sustentam k=5: {ag['n_generos_que_sustentam_k5']} de {s['n_generos']}"
            )
            nao = ag["generos_que_nao_sustentam_k5"]
            print(f"    NÃO sustentam: {nao[:20] if nao else 'nenhum'}"
                  + (f" ... (+{len(nao) - 20})" if len(nao) > 20 else ""))

        apa = s.get("amostras_por_artista")
        if apa:
            print()
            print("  ITEM 4 — amostras por artista")
            print(f"    artistas .............. {apa['n_artistas']:,}")
            print(
                f"    min/mediana/média/max . {apa['min']}/{apa['mediana']}/"
                f"{apa['media']}/{apa['max']}"
            )
            print(f"    p90 / p99 ............. {apa['p90']} / {apa['p99']}")
            print(f"    com 1 amostra ......... {apa['n_artistas_com_1_amostra']:,}")
            print(f"    fração no maior ....... {apa['fracao_no_maior']}")
            print(f"    fração nos 10 maiores . {apa['fracao_nos_10_maiores']}")
            print("    maiores concentradores:")
            for artista, n in apa["top_15"][:10]:
                print(f"      {n:>6,}  {artista}")

        print()
        print("  ITEM 5 — efeito de pisos")
        for piso in s["pisos"]:
            print(
                f"    >= {piso['min_artistas']:>3} artistas e >= {piso['min_amostras']:>4} "
                f"amostras -> {piso['n_generos']:>3} gêneros, {piso['amostras']:>7,} "
                f"amostras, {piso['artistas_no_recorte']:>6,} artistas"
            )

    print()
    print("ITEM 7 — licença")
    for linha in resultado["item_7_licenca"]["transcricoes"]:
        print(f"  {linha}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diretorio",
        default="dados/fma/fma_metadata",
        help="diretório com tracks.csv, features.csv, genres.csv",
    )
    parser.add_argument(
        "--sem-nan",
        action="store_true",
        help="não carrega features.csv inteiro (pula a contagem de NaN)",
    )
    parser.add_argument("--limite-generos", type=int, default=25)
    parser.add_argument("--saida", default=None)
    parser.add_argument(
        "--tabelas", default=None, help="diretório para as tabelas CSV do texto"
    )
    return parser


def escrever_tabelas(resultado: dict, destino: str) -> list[str]:
    """CSV para o texto consumir. Não calcula nada: reorganiza o medido."""
    import csv as csvmod
    import os

    os.makedirs(destino, exist_ok=True)
    caminhos = []

    caminho = os.path.join(destino, "fma-artistas-por-genero.csv")
    with open(caminho, "w", encoding="utf-8", newline="") as fh:
        escritor = csvmod.writer(fh)
        escritor.writerow(
            ["subconjunto", "genero", "amostras", "artistas_distintos",
             "artistas_distintos_por_id", "amostras_por_artista", "sustenta_k5"]
        )
        for chave, dados in resultado["itens_3_4_5_por_subconjunto"].items():
            for linha in dados["distribuicao"]:
                escritor.writerow(
                    [chave, linha["genero"], linha["amostras"],
                     linha["artistas_distintos"], linha["artistas_distintos_por_id"],
                     linha["amostras_por_artista"],
                     "sim" if linha["sustenta_k5"] else "nao"]
                )
    caminhos.append(caminho)

    caminho = os.path.join(destino, "fma-pisos.csv")
    with open(caminho, "w", encoding="utf-8", newline="") as fh:
        escritor = csvmod.writer(fh)
        escritor.writerow(
            ["subconjunto", "min_artistas_por_classe", "min_amostras_por_classe",
             "generos", "amostras", "artistas_no_recorte"]
        )
        for chave, dados in resultado["itens_3_4_5_por_subconjunto"].items():
            for piso in dados["pisos"]:
                escritor.writerow(
                    [chave, piso["min_artistas"], piso["min_amostras"],
                     piso["n_generos"], piso["amostras"], piso["artistas_no_recorte"]]
                )
    caminhos.append(caminho)

    caminho = os.path.join(destino, "fma-familias-de-atributo.csv")
    atributos = resultado["item_1_6_atributos"]
    with open(caminho, "w", encoding="utf-8", newline="") as fh:
        escritor = csvmod.writer(fh)
        escritor.writerow(["familia", "colunas", "coeficientes", "agregadores"])
        n_agregadores = atributos["n_agregadores"]
        for familia, n in atributos["colunas_por_familia"].items():
            escritor.writerow(
                [familia, n, atributos["coeficientes_por_familia"][familia], n_agregadores]
            )
    caminhos.append(caminho)
    return caminhos


def main(argv: list[str] | None = None) -> int:
    import os

    args = build_parser().parse_args(argv)
    caminho_tracks = os.path.join(args.diretorio, "tracks.csv")
    caminho_features = os.path.join(args.diretorio, "features.csv")
    caminho_genres = os.path.join(args.diretorio, "genres.csv")
    caminho_readme = os.path.join(args.diretorio, "README.txt")
    for caminho in (caminho_tracks, caminho_features, caminho_genres):
        if not os.path.exists(caminho):
            raise SystemExit(
                f"não encontrei {caminho}. Baixe e extraia fma_metadata.zip "
                "(ver codigo/README.md)."
            )

    tracks = carregar_tracks(caminho_tracks)
    genres = carregar_genres(caminho_genres)

    transcricoes = []
    if os.path.exists(caminho_readme):
        with open(caminho_readme, encoding="utf-8") as fh:
            transcricoes = [linha.rstrip() for linha in fh if linha.strip()]

    resultado = {
        "fonte": "FMA — fma_metadata.zip",
        "arquivos": {
            "tracks.csv": os.stat(caminho_tracks).st_size,
            "features.csv": os.stat(caminho_features).st_size,
            "genres.csv": os.stat(caminho_genres).st_size,
        },
        "item_1_6_atributos": item1_e_6(caminho_features, contar_nan=not args.sem_nan),
        "item_2_tracks": item2(tracks, genres),
        "itens_3_4_5_por_subconjunto": {
            chave: analisar_subconjunto(tracks, chave, PISOS_PADRAO)
            for chave in SUBCONJUNTOS
        },
        "item_7_licenca": {"transcricoes": transcricoes},
    }
    imprimir(resultado, args.limite_generos)
    if args.tabelas:
        for caminho in escrever_tabelas(resultado, args.tabelas):
            print(f"[tabela em {caminho}]")
    if args.saida:
        with open(args.saida, "w", encoding="utf-8") as fh:
            json.dump(resultado, fh, ensure_ascii=False, indent=1)
        print(f"\n[saída em {args.saida}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
