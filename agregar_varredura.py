#!/usr/bin/env python3
"""Agrega a varredura: média e desvio entre sementes, por recorte e via.

Lê os JSON de `tabelas/varredura/<recorte>-<via>-s<semente>.json` e responde à
pergunta que decide o enquadramento: **a inflação por ignorar o
agrupamento cresce quando o rótulo fica mais fino?**

Três decisões de análise:

1. **A inflação é calculada por semente e só depois agregada.** As três vias de
   uma semente compartilham o sorteio da partição, logo são pareadas; a razão das
   médias descartaria o pareamento e alargaria o intervalo sem motivo.

2. **A comparação decisiva é `ctrl-top` contra `ctrl-sub`**, de mesmo número de
   classes, tamanho e balanceamento. `top8` e `sub24` entram como os recortes
   naturais, e a diferença entre eles **não** isola a granularidade: mostra o
   efeito no recorte que o trabalho usa, não sustenta a causa.

3. **As três correlações de postos do capítulo de resultados saem daqui**: nível
   do rótulo × inflação, exposição × inflação, e faixas por artista da classe ×
   variação de F1 da classe. Calculá-las fora contrariaria a declaração de
   `sec:met-ia`: todo número do trabalho vem da execução deste código.

Uso:
    python agregar_varredura.py
    python agregar_varredura.py --saida tabelas/varredura-resumo.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

VIAS = ("nenhum", "artista", "album")
RECORTES = (
    "top8", "sub24", "ctrl-top", "ctrl-sub",
    "depth1", "depth2", "depth3",
)
CURVA = ("depth1", "depth2", "depth3")
METRICAS = ("mcc", "f1_macro", "acuracia")


def ler(diretorio: Path) -> dict:
    """`{recorte: {via: {semente: métricas}}}`, do que existir em disco."""
    dados: defaultdict[str, defaultdict[str, dict]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for caminho in sorted(diretorio.glob("*.json")):
        nome = caminho.stem
        # <recorte>-<via>-s<semente>; o recorte pode conter hífen.
        resto, marca = nome.rsplit("-", 1)
        recorte, via = resto.rsplit("-", 1)
        if not marca.startswith("s"):
            continue
        d = json.loads(caminho.read_text(encoding="utf-8"))
        t = d["teste"]
        par = d["dados"]["parametros"]
        grupos = par["grupos"]
        ranking = d["validacao"]["ranking"]
        dados[recorte][via][int(marca[1:])] = {
            "mcc": t["metricas_confusao"]["MCC_multiclasse"],
            "f1_macro": t["f1_macro"],
            "acuracia": t["acuracia"],
            "desvio_validacao": ranking[0]["desvio_validacao"],
            "best": d["best_params_"],
            # A ordenação gravada é a segunda leitura da configuração escolhida;
            # diverge do `best_params_` quando há empate no primeiro posto.
            "ordenacao_topo": ranking[0]["params"],
            "empate_topo": sum(1 for x in ranking if x["rank"] == 1) > 1,
            "citavel": d["citavel"],
            "teste_n": d["protocolo"]["teste"],
            "amostras": par.get("catalogo_amostras"),
            "artistas": par.get("catalogo_artistas"),
            "f1_por_classe": {c["classe"]: c["f1"] for c in t["por_classe"]},
            "suporte_por_classe": {c["classe"]: c["suporte"] for c in t["por_classe"]},
            "matriz": t.get("matriz_confusao"),
            "ordem_matriz": t.get("ordem_matriz"),
            "ramo_por_classe": par.get("ramo_por_classe"),
            "treino_n": d["protocolo"]["treino"],
            # Faixas por artista da classe: média dentro da classe. As duas
            # contagens são do recorte, não da partição — não dependem da via.
            "faixas_por_artista": {
                classe: n / grupos["artista"]["grupos_por_classe"][classe]
                for classe, n in par["amostras_por_classe"].items()
                if grupos["artista"]["grupos_por_classe"].get(classe)
            },
            "exposicao": {
                nome: grupos[nome]["fracao_de_faixas_que_pode_vazar"]
                for nome in ("artista", "album")
            },
        }
    return {r: dict(v) for r, v in dados.items()}


def resumo(valores: list[float]) -> dict:
    """Média, desvio amostral e extremos. Desvio de uma amostra só é `None`."""
    return {
        "n": len(valores),
        "media": statistics.fmean(valores) if valores else None,
        "desvio": statistics.stdev(valores) if len(valores) > 1 else None,
        "min": min(valores) if valores else None,
        "max": max(valores) if valores else None,
    }


def inflacoes(por_via: dict) -> dict:
    """Inflação pareada por semente: `nenhum` sobre cada via agrupada."""
    saida = {}
    for agrupada in ("artista", "album"):
        sementes = sorted(
            set(por_via.get("nenhum", {})) & set(por_via.get(agrupada, {}))
        )
        por_metrica = {}
        for metrica in METRICAS:
            razoes, diferencas = [], []
            for s in sementes:
                base = por_via["nenhum"][s][metrica]
                alvo = por_via[agrupada][s][metrica]
                diferencas.append(base - alvo)
                if alvo > 0:
                    razoes.append(base / alvo - 1)
            por_metrica[metrica] = {
                "diferenca": resumo(diferencas),
                "inflacao_relativa": resumo(razoes),
            }
        saida[agrupada] = {"sementes": sementes, "metricas": por_metrica}
    return saida


def _razoes(por_via: dict, agrupada: str) -> list[float]:
    """Inflação do MCC, uma por semente."""
    sementes = sorted(set(por_via.get("nenhum", {})) & set(por_via.get(agrupada, {})))
    return [
        por_via["nenhum"][s]["mcc"] / por_via[agrupada][s]["mcc"] - 1
        for s in sementes
        if por_via[agrupada][s]["mcc"] > 0
    ]


def mann_whitney_par(
    dados: dict, agrupada: str, menor: str, maior: str
) -> tuple[float, float] | None:
    """Teste exato, unilateral: a inflação de `maior` supera a de `menor`?

    Não pareado, e de propósito: dois recortes são conjuntos de faixas
    diferentes. A semente compartilhada sorteia a partição, não os dados — não há
    par a preservar entre os recortes. `None` se faltar recorte.
    """
    from scipy.stats import mannwhitneyu

    if menor not in dados or maior not in dados:
        return None
    x = _razoes(dados[menor], agrupada)
    y = _razoes(dados[maior], agrupada)
    if len(x) < 3 or len(y) < 3:
        return None
    resultado = mannwhitneyu(y, x, alternative="greater", method="exact")
    return float(resultado.statistic), float(resultado.pvalue)


def _mann_whitney(dados: dict, agrupada: str) -> tuple[float, float] | None:
    """O par de controle: `ctrl-sub` (subgênero) contra `ctrl-top` (topo)."""
    return mann_whitney_par(dados, agrupada, "ctrl-top", "ctrl-sub")


def pares_da_curva(dados: dict, agrupada: str) -> dict:
    """As três comparações par a par da curva, nível mais fino contra mais grosso."""
    return {
        f"{a}<{b}": mann_whitney_par(dados, agrupada, a, b)
        for a, b in ((CURVA[0], CURVA[1]), (CURVA[1], CURVA[2]), (CURVA[0], CURVA[2]))
    }


def _spearman(x: list[float], y: list[float]) -> tuple[float, float]:
    """Correlação de postos. Import tardio, como no Mann-Whitney."""
    from scipy.stats import spearmanr

    resultado = spearmanr(x, y)
    return float(resultado.statistic), float(resultado.pvalue)


def _exposicao(por_via: dict, agrupada: str) -> float | None:
    """Fração de faixas que pode vazar. É do recorte, igual em todas as vias."""
    for por_semente in por_via.values():
        for registro in por_semente.values():
            valor = registro["exposicao"].get(agrupada)
            if valor is not None:
                return valor
    return None


def spearman_curva(dados: dict, agrupada: str) -> tuple[float, float] | None:
    """Nível do rótulo × inflação, ao longo da curva.

    São **quinze observações — três níveis por cinco sementes**, e não três
    médias. Correlacionar as médias descartaria a variação entre sementes, que
    é justamente o que sustenta a afirmação de monotonicidade.
    """
    if not all(r in dados for r in CURVA):
        return None
    niveis, inflacao = [], []
    for nivel, recorte in enumerate(CURVA, start=1):
        for razao in _razoes(dados[recorte], agrupada):
            niveis.append(nivel)
            inflacao.append(razao)
    if len(inflacao) < 3:
        return None
    return _spearman(niveis, inflacao)


def spearman_exposicao(dados: dict, agrupada: str) -> tuple[float, float] | None:
    """Exposição ao data leakage × inflação, um ponto por recorte.

    A exposição é propriedade do recorte e não da semente; a inflação é a média
    das sementes. Daí um ponto por recorte, e não um por execução.
    """
    exposicao, inflacao = [], []
    for recorte in RECORTES:
        if recorte not in dados:
            continue
        razoes = _razoes(dados[recorte], agrupada)
        fracao = _exposicao(dados[recorte], agrupada)
        if not razoes or fracao is None:
            continue
        exposicao.append(fracao)
        inflacao.append(statistics.fmean(razoes))
    if len(exposicao) < 3:
        return None
    return _spearman(exposicao, inflacao)


def spearman_por_classe(por_via: dict, agrupada: str = "artista") -> dict | None:
    """Faixas por artista da classe × variação de F1 da classe.

    Duas leituras, ambas relatadas porque respondem a perguntas diferentes:

    - `rho_da_media` correlaciona sobre o ΔF1 **médio** das sementes. É o teste
      principal: pergunta se as duas grandezas se associam ao longo das classes,
      com o ruído de partição já reduzido pela média.
    - `rho_por_semente` dá um coeficiente por semente, e mostra a dispersão. É o
      que revela quando um valor isolado é artefato de uma partição — foi assim
      que derrubou o par de semente única que estava no texto.

    ⚠️ O tamanho da amostra é o **número de classes**, não o de sementes: com
    oito classes, `p < 0,05` exige |rho| >= 0,71. Mais sementes reduzem o ruído
    do ΔF1, mas não baixam esse limiar.
    """
    sementes = sorted(set(por_via.get("nenhum", {})) & set(por_via.get(agrupada, {})))
    if not sementes:
        return None
    delta: defaultdict[str, list[float]] = defaultdict(list)
    for s in sementes:
        base = por_via["nenhum"][s]["f1_por_classe"]
        alvo = por_via[agrupada][s]["f1_por_classe"]
        for classe, valor in base.items():
            if classe in alvo:
                delta[classe].append(alvo[classe] - valor)
    faixas = por_via["nenhum"][sementes[0]]["faixas_por_artista"]
    classes = sorted(c for c in delta if c in faixas and len(delta[c]) == len(sementes))
    if len(classes) < 3:
        return None
    x = [faixas[c] for c in classes]
    rho_medio, p_medio = _spearman(x, [statistics.fmean(delta[c]) for c in classes])
    por_semente = [
        _spearman(x, [delta[c][i] for c in classes])[0] for i in range(len(sementes))
    ]
    return {
        "classes": len(classes),
        "sementes": len(sementes),
        "rho_da_media": rho_medio,
        "p_da_media": p_medio,
        "rho_por_semente": por_semente,
    }


# --------------------------------------------------------------------------
# Leituras complementares do capítulo de resultados. Eram contadas fora do
# código publicado; pela mesma razão das correlações acima, passam a sair daqui.
# --------------------------------------------------------------------------

# Extremos da grade (`pipeline.C_VALUES`, `pipeline.GAMMA_VALUES`), como o
# registro os grava: texto. `scale` não é extremo, mas é ~1/518 com os
# descritores padronizados, isto é, região inferior.
C_TETO = "100.0"
GAMMA_PISO = "0.001"
GAMMA_SCALE = "scale"


def artista_supera_album(dados: dict) -> tuple[int, int]:
    """Em quantas configurações (recorte × semente) a inflação por artista
    supera a por álbum. Devolve `(contagem, total)`."""
    contagem = total = 0
    for recorte in RECORTES:
        por_via = dados.get(recorte, {})
        comuns = set(por_via.get("nenhum", {})) & set(por_via.get("artista", {})) & set(
            por_via.get("album", {})
        )
        for s in sorted(comuns):
            base = por_via["nenhum"][s]["mcc"]
            artista = base / por_via["artista"][s]["mcc"] - 1
            album = base / por_via["album"][s]["mcc"] - 1
            total += 1
            contagem += artista > album
    return contagem, total


def concentracao(por_via: dict) -> dict | None:
    """Faixas por artista: média entre as classes da razão dentro da classe, e
    a razão entre os totais do recorte. As duas são do recorte, não da via."""
    for por_semente in por_via.values():
        for registro in por_semente.values():
            fpa = registro["faixas_por_artista"]
            if not fpa or not registro.get("artistas"):
                return None
            return {
                "media_das_classes": statistics.fmean(fpa.values()),
                "razao_dos_totais": registro["amostras"] / registro["artistas"],
            }
    return None


def configuracoes(por_via: dict, via: str, leitura: str = "best") -> list[dict]:
    """A configuração selecionada em cada semente, na ordem das sementes.

    `leitura` é `"best"` (o `best_params_`, com que o classificador final é
    ajustado) ou `"ordenacao"` (o primeiro posto da ordenação gravada).
    """
    campo = "best" if leitura == "best" else "ordenacao_topo"
    return [por_via[via][s][campo] for s in sorted(por_via.get(via, {}))]


def bordas(dados: dict, leitura: str = "best") -> dict:
    """Por via, quantas execuções selecionaram o teto de C, o piso de gamma e
    `scale`, e quais encostaram nas duas bordas ao mesmo tempo."""
    saida = {}
    for via in VIAS:
        bloco = {"n": 0, "c_teto": 0, "gamma_piso": 0, "gamma_scale": 0, "duas_bordas": []}
        for recorte in RECORTES:
            por_via = dados.get(recorte, {})
            for s, cfg in zip(sorted(por_via.get(via, {})), configuracoes(por_via, via, leitura)):
                c, gamma = cfg.get("classify__C"), cfg.get("classify__gamma")
                bloco["n"] += 1
                bloco["c_teto"] += c == C_TETO
                bloco["gamma_piso"] += gamma == GAMMA_PISO
                bloco["gamma_scale"] += gamma == GAMMA_SCALE
                if c == C_TETO and gamma == GAMMA_PISO:
                    bloco["duas_bordas"].append(f"{recorte}-{via}-s{s}")
        saida[via] = bloco
    return saida


def empates(*conjuntos: dict) -> dict:
    """Empate no primeiro posto e divergência entre as duas leituras da
    configuração, sobre todas as execuções dos conjuntos dados (a varredura e,
    se passada, a por família)."""
    saida = {"n": 0, "empate_topo": 0, "diverge": 0, "diverge_por_parametro": defaultdict(int)}
    for dados in conjuntos:
        for por_via in dados.values():
            for por_semente in por_via.values():
                for registro in por_semente.values():
                    saida["n"] += 1
                    saida["empate_topo"] += registro["empate_topo"]
                    best, topo = registro["best"], registro["ordenacao_topo"]
                    if best != topo:
                        saida["diverge"] += 1
                        for chave in set(best) | set(topo):
                            if best.get(chave) != topo.get(chave):
                                saida["diverge_por_parametro"][chave] += 1
    saida["diverge_por_parametro"] = dict(saida["diverge_por_parametro"])
    return saida


def dispersao(dados: dict, agrupada: str) -> dict:
    """Desvio do escore entre as partições da validação, agrupado contra sem
    agrupamento.

    O fator por recorte é a razão entre as médias das sementes (a leitura do
    texto). Também se devolvem as razões por semente, cuja média e mediana o
    texto relata como sensibilidade à forma de agregar.
    """
    maior = total = 0
    por_recorte = {}
    for recorte in RECORTES:
        por_via = dados.get(recorte, {})
        sementes = sorted(set(por_via.get("nenhum", {})) & set(por_via.get(agrupada, {})))
        if not sementes:
            continue
        base = [por_via["nenhum"][s]["desvio_validacao"] for s in sementes]
        alvo = [por_via[agrupada][s]["desvio_validacao"] for s in sementes]
        razoes = [a / b for a, b in zip(alvo, base)]
        maior += sum(a > b for a, b in zip(alvo, base))
        total += len(sementes)
        por_recorte[recorte] = {
            "fator": statistics.fmean(alvo) / statistics.fmean(base),
            "media_das_razoes": statistics.fmean(razoes),
            "mediana_das_razoes": statistics.median(razoes),
            "maior_razao": max(razoes),
        }
    return {"maior_sob_agrupamento": maior, "n": total, "por_recorte": por_recorte}


def classes_esvaziadas(por_via: dict) -> dict:
    """Por via, as classes com F1 igual a zero no teste: `(semente, classe,
    faixas da classe no teste, fração do teste)`."""
    return {
        via: [
            (
                s,
                classe,
                registro["suporte_por_classe"].get(classe),
                registro["suporte_por_classe"].get(classe, 0) / registro["teste_n"],
            )
            for s, registro in sorted(por_semente.items())
            for classe, f1 in sorted(registro["f1_por_classe"].items())
            if f1 == 0
        ]
        for via, por_semente in por_via.items()
    }


def erros_no_ramo(por_via: dict) -> dict:
    """Fração dos erros que caem em outra classe do mesmo ramo de topo, por via.

    O acaso é a proporção de pares ordenados de classes distintas que
    pertencem ao mesmo ramo; a razão é a fração média sobre esse acaso.
    """
    saida = {}
    for via, por_semente in por_via.items():
        erros, fracoes, acaso = [], [], None
        for registro in por_semente.values():
            ordem, matriz = registro["ordem_matriz"], registro["matriz"]
            ramo = registro["ramo_por_classe"]
            if not ordem or not matriz or not ramo:
                continue
            total = dentro = 0
            for i, a in enumerate(ordem):
                for k, b in enumerate(ordem):
                    if i != k:
                        total += matriz[i][k]
                        dentro += matriz[i][k] * (ramo[a] == ramo[b])
            erros.append(total)
            fracoes.append(dentro / total)
            pares = sum(1 for a in ordem for b in ordem if a != b and ramo[a] == ramo[b])
            acaso = (pares, len(ordem) * (len(ordem) - 1))
        if fracoes and acaso and acaso[0]:
            saida[via] = {
                "erros": statistics.fmean(erros),
                "fracao_no_ramo": resumo(fracoes),
                "acaso": acaso,
                "razao_sobre_o_acaso": statistics.fmean(fracoes) / (acaso[0] / acaso[1]),
            }
    return saida


def treino_por_via(dados: dict, agrupada: str = "artista") -> dict:
    """Diferença relativa no número de amostras de treino entre a via agrupada
    e a via sem agrupamento: a maior entre as médias de um recorte, e a maior
    numa execução isolada."""
    medias, isoladas = {}, []
    for recorte in RECORTES:
        por_via = dados.get(recorte, {})
        sementes = sorted(set(por_via.get("nenhum", {})) & set(por_via.get(agrupada, {})))
        if not sementes:
            continue
        base = [por_via["nenhum"][s]["treino_n"] for s in sementes]
        alvo = [por_via[agrupada][s]["treino_n"] for s in sementes]
        medias[recorte] = statistics.fmean(alvo) / statistics.fmean(base) - 1
        isoladas += [y / x - 1 for x, y in zip(base, alvo)]
    return {
        "por_recorte": medias,
        "maior_media": max((abs(v) for v in medias.values()), default=None),
        "maior_isolada": max((abs(v) for v in isoladas), default=None),
    }


def leituras_familias(dados: dict, agrupada: str = "artista") -> dict | None:
    """O experimento por família (`fam-todas`, `fam-timbre`, `fam-tonal`):
    perda de MCC de cada conjunto em relação ao completo, por semente; se a
    ordem completo > timbre > tonal vale em todas as sementes; a fração do
    MCC completo que o tonal alcança; quantas execuções de cada conjunto
    selecionaram o piso de gamma; e em quantas sementes a inflação do timbre
    supera a do tonal, com o teste de sinais exato, bilateral. As duas séries
    são pareadas: mesmo recorte e mesmas sementes, logo mesma partição."""
    if not all(f"fam-{c}" in dados for c in ("todas", "timbre", "tonal")):
        return None
    ref = dados["fam-todas"][agrupada]
    sementes = sorted(set(ref) & set(dados["fam-timbre"][agrupada]) & set(dados["fam-tonal"][agrupada]))
    mcc = {c: [dados[f"fam-{c}"][agrupada][s]["mcc"] for s in sementes] for c in ("todas", "timbre", "tonal")}
    return {
        "perda": {
            c: resumo([1 - x / r for x, r in zip(mcc[c], mcc["todas"])]) for c in ("timbre", "tonal")
        },
        "ordem_em_todas_as_sementes": all(
            a > b > c for a, b, c in zip(mcc["todas"], mcc["timbre"], mcc["tonal"])
        ),
        "fracao_do_completo_tonal": statistics.fmean(mcc["tonal"]) / statistics.fmean(mcc["todas"]),
        "gamma_piso": {
            c: sum(
                r["best"].get("classify__gamma") == GAMMA_PISO
                for r in dados[f"fam-{c}"][agrupada].values()
            )
            for c in ("todas", "timbre", "tonal")
        },
        "inflacao": _sinais(
            _razoes(dados["fam-timbre"], agrupada), _razoes(dados["fam-tonal"], agrupada)
        ),
    }


def _sinais(x: list[float], y: list[float]) -> dict:
    """Pares em que `x` supera `y`, e o teste de sinais exato, bilateral."""
    from scipy.stats import binomtest

    acima = sum(a > b for a, b in zip(x, y))
    n = sum(a != b for a, b in zip(x, y))
    return {
        "acima": acima,
        "pares": n,
        "p_bilateral": float(binomtest(acima, n, 0.5).pvalue) if n else None,
    }
# PUBLICACAO_CORTE_INICIO

def imprimir(dados: dict) -> None:
    print("=" * 78)
    print("VARREDURA — média ± desvio entre sementes")
    print("=" * 78)
    for recorte in RECORTES:
        if recorte not in dados:
            continue
        print(f"\n--- {recorte} ---")
        print(f"  {'via':9s} {'n':>2s} {'MCC':>17s} {'F1 macro':>17s} {'ACU':>17s}")
        for via in VIAS:
            por_semente = dados[recorte].get(via, {})
            if not por_semente:
                continue
            celulas = []
            for metrica in METRICAS:
                r = resumo([v[metrica] for v in por_semente.values()])
                desvio = f"±{r['desvio']:.4f}" if r["desvio"] is not None else "       "
                celulas.append(f"{r['media']:.4f} {desvio}")
            print(f"  {via:9s} {len(por_semente):2d} " + " ".join(f"{c:>17s}" for c in celulas))
        infl = inflacoes(dados[recorte])
        for agrupada, bloco in infl.items():
            r = bloco["metricas"]["mcc"]["inflacao_relativa"]
            if r["media"] is None:
                continue
            desvio = f" ± {r['desvio']*100:.1f}" if r["desvio"] is not None else ""
            print(
                f"    inflação do MCC, nenhum sobre {agrupada:8s}: "
                f"{r['media']*100:+.1f}%{desvio}  (n={r['n']}, "
                f"faixa {r['min']*100:+.1f}% a {r['max']*100:+.1f}%)"
            )

    print()
    print("=" * 78)
    print("A COMPARAÇÃO QUE DECIDE — mesmo nº de classes, tamanho e balanceamento")
    print("=" * 78)
    for agrupada in ("artista", "album"):
        linhas = []
        for recorte in ("ctrl-top", "ctrl-sub"):
            if recorte not in dados:
                continue
            r = inflacoes(dados[recorte])[agrupada]["metricas"]["mcc"][
                "inflacao_relativa"
            ]
            if r["media"] is not None:
                linhas.append((recorte, r))
        if len(linhas) == 2:
            (_, grosso), (_, fino) = linhas
            print(
                f"  {agrupada:8s}: topo {grosso['media']*100:+.1f}%  ->  "
                f"subgênero {fino['media']*100:+.1f}%   "
                f"(diferença {(fino['media']-grosso['media'])*100:+.1f} pontos)"
            )
            teste = _mann_whitney(dados, agrupada)
            if teste is not None:
                u, p = teste
                sobrepoe = grosso["max"] >= fino["min"]
                print(
                    f"            Mann-Whitney exato, unilateral: U={u:.0f}, p={p:.4f}"
                    + ("  (faixas se sobrepõem)" if sobrepoe else "  (separação completa)")
                )
    if all(r in dados for r in CURVA):
        print()
        print("=" * 78)
        print("CURVA DE GRANULARIDADE — mesmo subconjunto, 8 classes, 1 992 faixas")
        print("=" * 78)
        for agrupada in ("artista", "album"):
            medias = []
            for recorte in CURVA:
                r = inflacoes(dados[recorte])[agrupada]["metricas"]["mcc"][
                    "inflacao_relativa"
                ]
                medias.append(r)
            if any(m["media"] is None for m in medias):
                continue
            texto = "  ->  ".join(
                f"n{i+1} {m['media']*100:+.1f}%" for i, m in enumerate(medias)
            )
            crescente = all(
                medias[i]["media"] < medias[i + 1]["media"] for i in range(len(medias) - 1)
            )
            print(f"  {agrupada:8s}: {texto}")
            print(
                "            "
                + ("monótona crescente" if crescente else "NÃO é monótona")
            )

    print()
    print("=" * 78)
    print("CORRELAÇÕES DE POSTOS (Spearman)")
    print("=" * 78)
    for agrupada in ("artista", "album"):
        teste = spearman_curva(dados, agrupada)
        if teste is not None:
            rho, p = teste
            print(
                f"  nível do rótulo × inflação  ({agrupada:7s}): "
                f"rho = {rho:+.3f}, p = {p:.6f}   (15 observações)"
            )
    for agrupada in ("artista", "album"):
        teste = spearman_exposicao(dados, agrupada)
        if teste is not None:
            rho, p = teste
            print(
                f"  exposição × inflação        ({agrupada:7s}): "
                f"rho = {rho:+.3f}, p = {p:.4f}   (7 recortes)"
            )
    print()
    print("  faixas por artista da classe × ΔF1 da classe, via artista:")
    print(
        f"    {'recorte':11s} {'classes':>7s} {'rho da média':>13s} {'p':>7s}"
        "  rho por semente"
    )
    for recorte in RECORTES:
        if recorte not in dados:
            continue
        bloco = spearman_por_classe(dados[recorte])
        if bloco is None:
            continue
        serie = " ".join(f"{v:+.2f}" for v in bloco["rho_por_semente"])
        print(
            f"    {recorte:11s} {bloco['classes']:>7d} "
            f"{bloco['rho_da_media']:>+13.3f} {bloco['p_da_media']:>7.3f}  {serie}"
        )
    print()
    print("  O limiar de significância depende do número de CLASSES: |rho| >= 0,71")
    print("  para oito classes, 0,40 para vinte e quatro. Mais sementes reduzem o")
    print("  ruído do ΔF1, mas não baixam o limiar.")
    print("  Os recortes se sobrepõem — top8, ctrl-top e depth1 saem das mesmas oito")
    print("  classes de topo. NÃO combinar num teste de sinais: sete de sete daria")
    print("  p = 0,016 tratando como independente o que não é.")

    print()
    print("Com duas comparações, o limiar de Bonferroni é 0,025 — uma diferença com")
    print("p entre 0,025 e 0,05 não sobrevive à correção e deve ser relatada como")
    print("indício, não como efeito estabelecido.")
    print()
    print("Leitura: se a inflação do subgênero for claramente maior COM as classes")
    print("igualadas, a granularidade é a causa. Se as faixas se sobrepuserem, o")
    print("desenho não separa granularidade de número de classes.")


def imprimir_complementares(dados: dict, familias: dict | None = None) -> None:
    f = leituras_familias(dados)
    if f is not None:
        print()
        print("=" * 78)
        print("EXPERIMENTO POR FAMÍLIA — via artista")
        print("=" * 78)
        for c, r in f["perda"].items():
            print(f"  perda de MCC, {c:6s} contra todas: {r['media']*100:.1f}% ± {r['desvio']*100:.1f}")
        print(f"  todas > timbre > tonal em todas as sementes: {f['ordem_em_todas_as_sementes']}")
        print(f"  tonal alcança {f['fracao_do_completo_tonal']*100:.0f}% do MCC do conjunto completo")
        print(f"  gamma no piso (de 5): {f['gamma_piso']}")
        i = f["inflacao"]
        print(
            f"  inflação timbre > tonal em {i['acima']} de {i['pares']} sementes; "
            f"teste de sinais exato, bilateral: p = {i['p_bilateral']:.4f}"
        )
    # As demais leituras complementares são da varredura principal.
    if not any(r in dados for r in RECORTES):
        return
    print()
    print("=" * 78)
    print("LEITURAS COMPLEMENTARES")
    print("=" * 78)
    for agrupada in ("artista", "album"):
        for par, teste in pares_da_curva(dados, agrupada).items():
            if teste is not None:
                print(f"  curva, {agrupada:7s} {par:15s}: U={teste[0]:.0f}, p={teste[1]:.4f}")
    contagem, total = artista_supera_album(dados)
    print(f"\n  inflação por artista > por álbum: {contagem} de {total} configurações")
    print("\n  faixas por artista (média das classes | razão dos totais):")
    for recorte in RECORTES:
        bloco = concentracao(dados.get(recorte, {}))
        if bloco is not None:
            print(
                f"    {recorte:9s} {bloco['media_das_classes']:.2f} | "
                f"{bloco['razao_dos_totais']:.2f}"
            )
    for leitura in ("best", "ordenacao"):
        print(f"\n  bordas da grade, leitura {leitura!r}:")
        for via, bloco in bordas(dados, leitura).items():
            print(
                f"    {via:8s} n={bloco['n']:3d}  C=teto {bloco['c_teto']:2d}  "
                f"gamma=piso {bloco['gamma_piso']:2d}  gamma=scale {bloco['gamma_scale']:2d}"
                f"  duas bordas: {bloco['duas_bordas'] or '-'}"
            )
    print("\n  configuração selecionada (best_params_), C por semente:")
    for recorte in ("top8", "sub24", "depth3"):
        for via in VIAS:
            cfgs = configuracoes(dados.get(recorte, {}), via)
            serie = " ".join(
                f"{c.get('classify__kernel')}/C={c.get('classify__C')}/"
                f"{c.get('classify__class_weight')}"
                for c in cfgs
            )
            print(f"    {recorte:7s} {via:8s} {serie}")
    conjuntos = (dados,) + ((familias,) if familias else ())
    e = empates(*conjuntos)
    print(
        f"\n  empate no primeiro posto: {e['empate_topo']} de {e['n']} execuções; "
        f"best_params_ diverge da ordenação em {e['diverge']} "
        f"(por parâmetro: {e['diverge_por_parametro']})"
    )
    for agrupada in ("artista", "album"):
        d = dispersao(dados, agrupada)
        fatores = " ".join(
            f"{r}={b['fator']:.2f}" for r, b in d["por_recorte"].items()
        )
        print(
            f"\n  dispersão, {agrupada}: maior sob agrupamento em "
            f"{d['maior_sob_agrupamento']} de {d['n']}; fator por recorte: {fatores}"
        )
        medias = [b["media_das_razoes"] for b in d["por_recorte"].values()]
        medianas = " ".join(
            f"{r}={b['mediana_das_razoes']:.2f}" for r, b in d["por_recorte"].items()
        )
        maior = max(b["maior_razao"] for b in d["por_recorte"].values())
        print(
            f"    por semente: média das razões {min(medias):.2f} a {max(medias):.2f}; "
            f"maior razão isolada {maior:.2f}; medianas: {medianas}"
        )
    print("\n  erros no mesmo ramo de topo (sub24):")
    for via, bloco in erros_no_ramo(dados.get("sub24", {})).items():
        f = bloco["fracao_no_ramo"]
        print(
            f"    {via:8s} erros {bloco['erros']:.0f}  no ramo {f['media']*100:.1f}% "
            f"± {f['desvio']*100:.1f}  razão {bloco['razao_sobre_o_acaso']:.2f}  "
            f"acaso {bloco['acaso'][0]}/{bloco['acaso'][1]}"
        )
    t = treino_por_via(dados)
    if t["maior_media"] is not None:
        print(
            f"\n  treino, artista contra sem agrupamento: média difere no máximo "
            f"{t['maior_media']*100:.1f}%, execução isolada {t['maior_isolada']*100:.1f}%"
        )
    print("\n  classes com F1 zero no teste (semente, classe, faixas, fração do teste):")
    for recorte in RECORTES:
        for via, ocorrencias in classes_esvaziadas(dados.get(recorte, {})).items():
            if ocorrencias:
                serie = ", ".join(f"s{s} {c} {n} ({f*100:.1f}%)" for s, c, n, f in ocorrencias)
                print(f"    {recorte:9s} {via:8s} {serie}")
# PUBLICACAO_CORTE_FIM

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diretorio", type=Path, default=Path("tabelas/varredura"))
    parser.add_argument("--saida", type=Path, default=None)
    # Só a contagem de empates soma a varredura por família (as 135 execuções).
    parser.add_argument("--familias", type=Path, default=Path("tabelas/familias"))
    args = parser.parse_args(argv)

    dados = ler(args.diretorio)
    if not dados:
        print(f"nada em {args.diretorio}")
        return 1
    # Rodado sobre a própria família, o padrão a somaria a ela mesma.
    mesma = args.familias.resolve() == args.diretorio.resolve()
    familias = ler(args.familias) if args.familias.is_dir() and not mesma else None
    imprimir(dados)
    imprimir_complementares(dados, familias)

    if args.saida is not None:
        relatorio = {
            "por_recorte": {
                r: {
                    "por_via": {
                        via: {
                            m: resumo([v[m] for v in por_semente.values()])
                            for m in METRICAS
                        }
                        for via, por_semente in vias.items()
                    },
                    "inflacoes": inflacoes(vias),
                    "sementes": sorted(
                        {s for vias_ in vias.values() for s in vias_}
                    ),
                }
                for r, vias in dados.items()
            },
            "correlacoes": {
                "nivel_x_inflacao": {
                    agrupada: spearman_curva(dados, agrupada)
                    for agrupada in ("artista", "album")
                },
                "exposicao_x_inflacao": {
                    agrupada: spearman_exposicao(dados, agrupada)
                    for agrupada in ("artista", "album")
                },
                "faixas_por_artista_x_delta_f1": {
                    r: spearman_por_classe(vias) for r, vias in dados.items()
                },
            },
            "complementares": {
                "pares_da_curva": {
                    agrupada: pares_da_curva(dados, agrupada)
                    for agrupada in ("artista", "album")
                },
                "artista_supera_album": artista_supera_album(dados),
                "concentracao": {r: concentracao(vias) for r, vias in dados.items()},
                "bordas": {
                    leitura: bordas(dados, leitura) for leitura in ("best", "ordenacao")
                },
                "empates": empates(*((dados,) + ((familias,) if familias else ()))),
                "dispersao": {
                    agrupada: dispersao(dados, agrupada)
                    for agrupada in ("artista", "album")
                },
                "classes_esvaziadas": {
                    r: classes_esvaziadas(vias) for r, vias in dados.items()
                },
                "erros_no_ramo": erros_no_ramo(dados.get("sub24", {})),
                "treino_por_via": treino_por_via(dados),
                "familias": leituras_familias(dados),
                "controle": {
                    agrupada: _mann_whitney(dados, agrupada)
                    for agrupada in ("artista", "album")
                },
                "configuracoes": {
                    r: {via: configuracoes(dados[r], via) for via in VIAS}
                    for r in ("top8", "sub24", "depth3")
                    if r in dados
                },
            },
        }
        args.saida.parent.mkdir(parents=True, exist_ok=True)
        args.saida.write_text(
            json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nResumo gravado em: {args.saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
