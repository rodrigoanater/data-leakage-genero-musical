#!/usr/bin/env python3
"""Experimento de classificação de gênero musical com SVM — esqueleto executável.

Protocolo:

1. Carrega o conjunto pela interface única ``dataset.load_dataset``.
2. Separa o teste com partição **agrupada** (``GroupShuffleSplit``), de modo que
   nenhum artista/álbum apareça nos dois lados; ``random_state`` fixo.
3. Busca em grade (``GridSearchCV``) sobre o **pipeline inteiro**, com
   ``StratifiedGroupKFold`` e ``groups=`` no ``.fit()``, guiada por F1 macro.
4. Reporta três números que nunca se confundem: o escore de validação da busca
   (``best_score_``), otimista porque foi reutilizado na seleção; a configuração
   vencedora (``best_params_``); e o escore no teste, avaliado **uma única vez**.
5. Reporta matriz de confusão, precisão/revocação/F1 por classe e as métricas
   derivadas da confusão — acurácia isolada não descreve base desbalanceada.

O agrupamento é parametrizável (``--agrupamento artista|album|nenhum``), e
``nenhum`` existe só para medir por contraste o quanto a partição não agrupada
infla o resultado; não é modo de produção.

``--dataset fma-small`` produz resultado **citável**. O placeholder ``sintetico``
serve aos testes, e com ele — ou com ``--por-classe``, que reduz a base a uma
amostra de fumaça — **todo número é NÃO CITÁVEL**. O relatório sempre imprime
qual modo e qual dos dois casos produziu os números.

Uso:
    python experimento_svm.py --help
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV

import dataset as dataset_module
import metricas as metricas_module
import particao as particao_module
import pipeline as pipeline_module

SEPARATOR = "=" * 78
SUBSEPARATOR = "-" * 78


# ---------------------------------------------------------------------------
# Linha de comando
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Classificação de gênero musical com SVM: Pipeline + GridSearchCV, "
            "teste avaliado uma única vez. Base do trabalho: FMA `small` com os "
            "descritores publicados (--dataset fma-small)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        default=dataset_module.DEFAULT_LOADER,
        choices=["fma-small", "sintetico"],
        help="carregador de dados (interface única com a base)",
    )
    parser.add_argument(
        "--random-state", type=int, default=42, help="semente, registrada no log"
    )
    parser.add_argument(
        "--test-size", type=float, default=0.25, help="fração reservada ao teste"
    )
    parser.add_argument(
        "--cv-folds", type=int, default=5, help="partições da validação cruzada"
    )
    parser.add_argument(
        "--agrupamento",
        default="artista",
        choices=list(dataset_module.GROUPING_MODES),
        help=(
            "unidade mantida inteira em um só lado da partição. "
            "'nenhum' desliga o agrupamento e serve apenas para medir, por "
            "contraste, o quanto o data leakage por grupo infla o resultado"
        ),
    )
    parser.add_argument(
        "--scoring",
        default="f1_macro",
        help="métrica que guia a seleção de hiperparâmetros",
    )
    parser.add_argument(
        "--reduce-dim",
        default="none",
        choices=list(pipeline_module.REDUCERS),
        help="passo de redução de dimensionalidade do pipeline",
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        nargs="+",
        default=list(pipeline_module.PCA_COMPONENTS),
        help="valores de reduce_dim__n_components (só com --reduce-dim pca)",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="processos paralelos da busca (1 = determinismo antes de velocidade)",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=None,
        help="arquivo JSON opcional com os números medidos",
    )
    parser.add_argument(
        "--verbose-busca",
        type=int,
        default=0,
        help="verbosidade repassada ao GridSearchCV",
    )

    fma = parser.add_argument_group(
        "base do trabalho (só com --dataset fma-small)"
    )
    fma.add_argument(
        "--recorte",
        default="top8",
        choices=sorted(dataset_module.RECORTES_FMA),
        help="top8: `small`, 8 gêneros de topo, 7 996 faixas. "
        "sub24: `medium`, 24 subgêneros de rótulo único com pisos 100/25, "
        "6 121 faixas — granularidade fina",
    )
    fma.add_argument(
        "--fma-metadata",
        default=dataset_module.FMA_METADATA_PADRAO,
        help="diretório com tracks.csv, features.csv e genres.csv do fma_metadata",
    )
    fma.add_argument(
        "--cache-fma",
        default=dataset_module.CACHE_FMA_PADRAO,
        help="Parquet com o recorte de features.csv já filtrado",
    )
    fma.add_argument(
        "--familias",
        default="todas",
        choices=sorted(dataset_module.CONJUNTOS_DE_FAMILIA_FMA),
        help="conjunto de famílias de atributo: todas (518), timbre (224) ou "
        "tonal (294)",
    )
    fma.add_argument(
        "--semente-equalizacao",
        type=int,
        default=dataset_module.SEMENTE_EQUALIZACAO_PADRAO,
        help="sorteio das faixas nos recortes equalizados. O padrão é o do recorte "
        "(execução idêntica à sem o parâmetro); outro valor é ANÁLISE COMPLEMENTAR, "
        "com artistas e álbuns do alvo dispensados e registro no JSON",
    )

    fma.add_argument(
        "--por-classe",
        type=int,
        default=None,
        help="usa apenas N amostras por classe — AMOSTRA DE FUMAÇA, resultado NÃO "
        "CITÁVEL, porque não é o recorte decidido",
    )

    sintetico = parser.add_argument_group(
        "placeholder sintético (só com --dataset sintetico; NÃO CITÁVEL)"
    )
    defaults = dataset_module.SYNTHETIC_DEFAULTS
    sintetico.add_argument("--amostras", type=int, default=defaults["n_samples"])
    sintetico.add_argument("--atributos", type=int, default=defaults["n_features"])
    sintetico.add_argument("--classes", type=int, default=defaults["n_classes"])
    sintetico.add_argument(
        "--pesos",
        type=float,
        nargs="+",
        default=list(defaults["weights"]),
        help="proporção por classe (desbalanceamento do placeholder)",
    )
    sintetico.add_argument(
        "--amostras-por-artista",
        type=int,
        default=defaults["samples_per_artist"],
        help="tamanho médio do grupo 'artista' no placeholder",
    )
    sintetico.add_argument(
        "--albuns-por-artista",
        type=int,
        default=defaults["albums_per_artist"],
        help="quantos grupos 'álbum' subdividem cada artista",
    )
    sintetico.add_argument(
        "--efeito-artista",
        type=float,
        default=defaults["artist_effect"],
        help=(
            "desvio-padrão da assinatura artificial compartilhada pelo artista "
            "(injetada de propósito; magnitude arbitrária)"
        ),
    )
    sintetico.add_argument(
        "--efeito-album",
        type=float,
        default=defaults["album_effect"],
        help="desvio-padrão da assinatura artificial compartilhada pelo álbum",
    )
    return parser


# ---------------------------------------------------------------------------
# Relatório
# ---------------------------------------------------------------------------


def print_header(args: argparse.Namespace) -> dict:
    environment = {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "plataforma": platform.platform(),
        "executado_em_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    print(SEPARATOR)
    print("EXPERIMENTO — CLASSIFICAÇÃO DE GÊNERO MUSICAL COM SVM (ESQUELETO)")
    print(SEPARATOR)
    print(f"Comando       : {' '.join([Path(sys.argv[0]).name, *sys.argv[1:]])}")
    print(f"Python        : {environment['python']}")
    print(f"scikit-learn  : {environment['scikit-learn']}")
    print(f"numpy         : {environment['numpy']}")
    print(f"scipy         : {environment['scipy']}")
    print(f"Plataforma    : {environment['plataforma']}")
    print(f"Execução (UTC): {environment['executado_em_utc']}")
    print(f"Semente       : random_state={args.random_state}")
    return environment


def print_dataset(ds: dataset_module.Dataset, agrupamento: str) -> dict:
    print(SUBSEPARATOR)
    print("DADOS")
    print(SUBSEPARATOR)
    print(f"Carregador    : {ds.source}")
    print(f"Amostras      : {len(ds.y)}")
    print(f"Atributos     : {ds.X.shape[1]}")
    print(f"Classes       : {ds.n_classes}")
    print("Distribuição  :")
    total = len(ds.y)
    for name, count in ds.class_distribution().items():
        print(f"  {name:<24} {count:>5}  ({100.0 * count / total:5.1f}%)")

    summary = ds.group_summary(agrupamento)
    print(f"Agrupamento   : {agrupamento}")
    if summary["grupos"] is None:
        print("  SEM agrupamento — partição só estratificada. Modo de contraste,")
        print("  não de produção: faixas do mesmo artista/álbum podem cair em")
        print("  treino e teste ao mesmo tempo e inflar o resultado.")
    else:
        print(f"  Grupos                 : {summary['grupos']}")
        print(
            "  Amostras por grupo     : "
            f"mín {summary['amostras_por_grupo_min']}, "
            f"mediana {summary['amostras_por_grupo_mediana']:.1f}, "
            f"máx {summary['amostras_por_grupo_max']}"
        )
        print("  Grupos por classe      :")
        for name, quantidade in summary["grupos_por_classe"].items():
            print(f"    {name:<24} {quantidade:>4}")
    if ds.params:
        print(f"Parâmetros    : {json.dumps(ds.params, ensure_ascii=False)}")
    print(f"Procedência   : {ds.notes}")
    if not ds.citable:
        print()
        print("*** ATENÇÃO: dado NÃO CITÁVEL ***")
        print("*** Todo escore abaixo serve só para provar que a mecânica roda. ***")
        print("*** Nenhum número desta execução pode ir para o texto do TCC.   ***")
    return summary


def print_confusion_matrix(matrix: np.ndarray, class_names: list[str]) -> None:
    labels = [f"C{i + 1}" for i in range(len(class_names))]
    width = max(6, max(len(label) for label in labels) + 2)
    header = " " * (width + 2) + "".join(f"{label:>{width}}" for label in labels)
    print("Matriz de confusão (linha = classe verdadeira, coluna = predita):")
    print(header)
    for label, row in zip(labels, matrix):
        cells = "".join(f"{int(value):>{width}}" for value in row)
        print(f"  {label:<{width}}{cells}")
    print("Legenda:")
    for label, name in zip(labels, class_names):
        print(f"  {label} = {name}")


def print_per_class(y_true: np.ndarray, y_pred: np.ndarray, ds) -> list[dict]:
    labels = list(range(ds.n_classes))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    print("Métricas por classe:")
    print(f"  {'classe':<24}{'precisão':>10}{'revocação':>11}{'F1':>8}{'suporte':>9}")
    per_class = []
    for index, name in enumerate(ds.class_names):
        print(
            f"  {name:<24}{precision[index]:>10.4f}{recall[index]:>11.4f}"
            f"{f1[index]:>8.4f}{int(support[index]):>9}"
        )
        per_class.append(
            {
                "classe": name,
                "precisao": float(precision[index]),
                "revocacao": float(recall[index]),
                "f1": float(f1[index]),
                "suporte": int(support[index]),
            }
        )
    return per_class


def print_top_configurations(search: GridSearchCV, top: int = 5) -> list[dict]:
    results = search.cv_results_
    order = np.argsort(results["rank_test_score"])[:top]
    print(f"Melhores {len(order)} configurações por escore de validação:")
    print(f"  {'#':<4}{'média':>9}{'desvio':>9}  parâmetros")
    ranking = []
    for position in order:
        params = {
            key: value for key, value in results["params"][position].items()
        }
        print(
            f"  {int(results['rank_test_score'][position]):<4}"
            f"{results['mean_test_score'][position]:>9.4f}"
            f"{results['std_test_score'][position]:>9.4f}  {params}"
        )
        ranking.append(
            {
                "rank": int(results["rank_test_score"][position]),
                "media_validacao": float(results["mean_test_score"][position]),
                "desvio_validacao": float(results["std_test_score"][position]),
                "params": {str(k): str(v) for k, v in params.items()},
            }
        )
    return ranking


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------


def run(args: argparse.Namespace) -> dict:
    environment = print_header(args)

    loader_kwargs: dict = {}
    if args.dataset == "sintetico":
        loader_kwargs = {
            "n_samples": args.amostras,
            "n_features": args.atributos,
            "n_classes": args.classes,
            "weights": args.pesos,
            "samples_per_artist": args.amostras_por_artista,
            "albums_per_artist": args.albuns_por_artista,
            "artist_effect": args.efeito_artista,
            "album_effect": args.efeito_album,
        }
    elif args.dataset == "fma-small":
        loader_kwargs = {
            "por_classe": args.por_classe,
            "metadata": args.fma_metadata,
            "cache": args.cache_fma,
            "recorte": args.recorte,
            "familias": args.familias,
            "semente_equalizacao": args.semente_equalizacao,
        }

    ds = dataset_module.load_dataset(
        args.dataset, random_state=args.random_state, **loader_kwargs
    )
    group_summary = print_dataset(ds, args.agrupamento)
    groups = ds.group_vector(args.agrupamento)

    # --- Partição: agrupada e semeada. O teste fica intocado até o fim. ---
    train_idx, test_idx, split_strategy = particao_module.split_train_test(
        y=ds.y,
        groups=groups,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    split_check = particao_module.check_split(
        y=ds.y,
        train_idx=train_idx,
        test_idx=test_idx,
        groups=groups,
        class_names=ds.class_names,
    )
    X_train, y_train = ds.X[train_idx], ds.y[train_idx]
    X_test, y_test = ds.X[test_idx], ds.y[test_idx]
    groups_train = None if groups is None else groups[train_idx]

    min_train_class = int(np.min(np.bincount(y_train, minlength=ds.n_classes)))
    if min_train_class < args.cv_folds:
        raise SystemExit(
            f"classe menos frequente do treino tem {min_train_class} amostras, "
            f"menos que --cv-folds={args.cv_folds}. Reduza as partições ou "
            "reveja o balanceamento do conjunto."
        )
    if groups_train is not None:
        min_groups = particao_module.min_groups_per_class(
            y_train, groups_train, ds.n_classes
        )
        if min_groups < args.cv_folds:
            raise SystemExit(
                f"classe com menos grupos no treino tem {min_groups} grupos "
                f"('{args.agrupamento}'), menos que --cv-folds={args.cv_folds}. "
                "StratifiedGroupKFold não consegue manter todas as classes em "
                "todas as partições. Reduza --cv-folds ou aumente o número de "
                "grupos por classe."
            )

    pipe = pipeline_module.build_pipeline(
        random_state=args.random_state, reduce_dim=args.reduce_dim
    )
    grid = pipeline_module.build_param_grid(
        reduce_dim=args.reduce_dim, pca_components=args.pca_components
    )
    if args.reduce_dim == "pca":
        max_components = min(len(X_train), X_train.shape[1])
        invalid = [n for n in args.pca_components if n > max_components]
        if invalid:
            raise SystemExit(
                f"n_components {invalid} excede o limite do treino "
                f"({max_components}). Ajuste --pca-components."
            )

    cv, cv_description = particao_module.make_cv(
        groups=groups_train,
        n_splits=args.cv_folds,
        random_state=args.random_state,
    )
    cv_audit = particao_module.audit_cv(
        cv=cv, y=y_train, groups=groups_train, n_classes=ds.n_classes
    )

    print(SUBSEPARATOR)
    print("CONFIGURAÇÃO")
    print(SUBSEPARATOR)
    print(f"Pipeline      : {' -> '.join(name for name, _ in pipe.steps)}")
    for name, step in pipe.steps:
        print(f"  {name:<12} {step}")
    print(f"Agrupamento   : {args.agrupamento}")
    print(f"Partição      : treino {len(y_train)} / teste {len(y_test)}")
    print(f"  estratégia            : {split_strategy}")
    if groups is not None:
        print(f"  grupos treino / teste : {split_check['grupos_treino']} / "
              f"{split_check['grupos_teste']}")
        print(f"  grupos disjuntos      : "
              f"{'sim' if split_check['grupos_disjuntos'] else 'NÃO'}")
        print("  obs.: partição por grupo não estratifica — a distribuição por "
              "classe no treino e no teste é consequência, não é imposta:")
    else:
        print("  distribuição por classe no treino e no teste:")
    for name in ds.class_names:
        n_tr = ds.class_distribution(train_idx)[name]
        n_te = ds.class_distribution(test_idx)[name]
        print(f"    {name:<24} treino {n_tr:>4}  teste {n_te:>4}")
    print(f"Validação     : {cv_description}")
    if cv_audit["grupos_disjuntos_em_todas"] is not None:
        print("  grupos disjuntos em todas as partições: "
              f"{'sim' if cv_audit['grupos_disjuntos_em_todas'] else 'NÃO'}")
    print("  todas as classes presentes em todas as validações: "
          f"{'sim' if cv_audit['todas_as_classes_em_todas_validacoes'] else 'NÃO'}")
    print("  tamanhos por partição (treino/validação): "
          + ", ".join(f"{f['treino']}/{f['validacao']}" for f in cv_audit["particoes"]))
    print(f"Seleção por   : scoring={args.scoring} (F1 macro pondera as classes "
          "igualmente, o que acurácia não faz em base desbalanceada)")
    print("  as métricas da matriz de confusão (ACU, SEN, ESP, EFC, VPP, VPN, MCC) entram no "
          "relatório, não no critério de seleção")
    print(f"Redução dim.  : {args.reduce_dim}")
    print(f"Grade ({pipeline_module.grid_size(grid)} combinações, "
          f"{pipeline_module.grid_size(grid) * args.cv_folds} ajustes):")
    for block in grid:
        print(f"  {json.dumps({k: [str(v) for v in vs] for k, vs in block.items()}, ensure_ascii=False)}")

    search = GridSearchCV(
        estimator=pipe,
        param_grid=grid,
        scoring=args.scoring,
        cv=cv,
        n_jobs=args.n_jobs,
        refit=True,
        return_train_score=False,
        verbose=args.verbose_busca,
    )
    # Ajuste apenas no treino: o pré-processamento é reajustado dentro de cada
    # partição da validação cruzada, nunca no conjunto completo. `groups` vai no
    # fit para que StratifiedGroupKFold mantenha artista/álbum inteiro em um só
    # lado de cada partição.
    search.fit(X_train, y_train, groups=groups_train)

    print(SUBSEPARATOR)
    print("RESULTADO 1/3 — ESCORE DE VALIDAÇÃO DA BUSCA (otimista)")
    print(SUBSEPARATOR)
    print(f"best_score_ ({args.scoring}, média das {args.cv_folds} partições): "
          f"{search.best_score_:.4f}")
    print("Este número foi reutilizado na seleção; não é estimativa de "
          "desempenho em dado novo.")
    ranking = print_top_configurations(search)

    print(SUBSEPARATOR)
    print("RESULTADO 2/3 — CONFIGURAÇÃO VENCEDORA")
    print(SUBSEPARATOR)
    for key in sorted(search.best_params_):
        print(f"  {key} = {search.best_params_[key]!r}")

    print(SUBSEPARATOR)
    print("RESULTADO 3/3 — CONJUNTO DE TESTE (avaliação única)")
    print(SUBSEPARATOR)
    # ÚNICO ponto do script em que X_test/y_test são usados. Nada é ajustado
    # depois desta linha; ajustar qualquer coisa olhando o teste invalidaria o
    # resultado.
    y_pred = search.predict(X_test)

    test_accuracy = float(accuracy_score(y_test, y_pred))
    test_f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    test_f1_weighted = float(
        f1_score(y_test, y_pred, average="weighted", zero_division=0)
    )
    metricas_conf = metricas_module.metricas_confusao(y_test, y_pred, ds.class_names)

    print(f"Agrupamento usado : {args.agrupamento}")
    print(f"Acurácia (ACU)    : {test_accuracy:.4f}")
    print(f"F1 macro          : {test_f1_macro:.4f}")
    print(f"F1 ponderado      : {test_f1_weighted:.4f}")
    print(f"MCC (multiclasse) : {metricas_conf['MCC_multiclasse']:.4f}")
    print(f"MCC (média das versões uma-contra-o-resto): "
          f"{metricas_conf['MCC_macro_uma_contra_resto']:.4f}")
    print(f"SEN macro {metricas_conf['SEN_macro']:.4f} | ESP macro {metricas_conf['ESP_macro']:.4f} | "
          f"EFC macro {metricas_conf['EFC_macro']:.4f} | VPP macro {metricas_conf['VPP_macro']:.4f} | "
          f"VPN macro {metricas_conf['VPN_macro']:.4f}")
    print()
    per_class = print_per_class(y_test, y_pred, ds)
    print()
    print("Métricas por classe (uma-contra-o-resto; "
          "SEN = revocação e VPP = precisão, por definição):")
    print(metricas_module.formatar_tabela_metricas(metricas_conf))
    print()
    matrix = confusion_matrix(y_test, y_pred, labels=list(range(ds.n_classes)))
    print_confusion_matrix(matrix, ds.class_names)
    print()
    print("classification_report do scikit-learn:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=list(range(ds.n_classes)),
            target_names=ds.class_names,
            zero_division=0,
            digits=4,
        )
    )

    print(SEPARATOR)
    if ds.citable:
        print("Dado real: resultados citáveis, conforme procedência acima.")
    else:
        motivo = (ds.params or {}).get("motivo_nao_citavel")
        print(
            "NÃO CITÁVEL — "
            + (motivo if motivo else "dado placeholder (ver 'Procedência')")
            + ". Nenhum número desta execução pode ir para o texto do TCC."
        )
    print(SEPARATOR)

    return {
        "citavel": bool(ds.citable),
        "ambiente": environment,
        "comando": [Path(sys.argv[0]).name, *sys.argv[1:]],
        "random_state": args.random_state,
        "dados": {
            "carregador": ds.source,
            "amostras": int(len(ds.y)),
            "atributos": int(ds.X.shape[1]),
            "classes": ds.class_names,
            "distribuicao": ds.class_distribution(),
            "procedencia": ds.notes,
            "parametros": ds.params,
            "agrupamento": group_summary,
        },
        "protocolo": {
            "test_size": args.test_size,
            "treino": int(len(y_train)),
            "teste": int(len(y_test)),
            "cv_folds": args.cv_folds,
            "scoring": args.scoring,
            "reduce_dim": args.reduce_dim,
            "combinacoes_grade": pipeline_module.grid_size(grid),
            "agrupamento": args.agrupamento,
            "particao_treino_teste": split_strategy,
            "validacao_cruzada": cv_description,
            "checagem_particao": split_check,
            "auditoria_validacao_cruzada": cv_audit,
            "distribuicao_treino": ds.class_distribution(train_idx),
            "distribuicao_teste": ds.class_distribution(test_idx),
        },
        "validacao": {
            "best_score_": float(search.best_score_),
            "metrica": args.scoring,
            "ranking": ranking,
        },
        "best_params_": {str(k): str(v) for k, v in search.best_params_.items()},
        "teste": {
            "acuracia": test_accuracy,
            "f1_macro": test_f1_macro,
            "f1_ponderado": test_f1_weighted,
            "por_classe": per_class,
            "matriz_confusao": matrix.tolist(),
            "ordem_matriz": ds.class_names,
            "metricas_confusao": metricas_conf,
        },
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run(args)
    if args.saida is not None:
        args.saida.parent.mkdir(parents=True, exist_ok=True)
        args.saida.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Números medidos gravados em: {args.saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
