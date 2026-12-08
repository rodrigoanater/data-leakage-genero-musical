"""Pipeline de classificação e grade de busca.

Contrato metodológico: todo pré-processamento vive dentro do ``Pipeline``, e nada
é ajustado no conjunto completo antes da partição — ajustar ``StandardScaler`` ou
PCA fora dele vaza o teste no treino. A busca percorre o pipeline inteiro, com os
parâmetros prefixados pelo passo (``classify__C``, ``reduce_dim__n_components``),
de modo que o pré-processamento se reajusta em cada partição.

Passos: ``impute`` → ``scale`` → ``reduce_dim`` (opcional) → ``classify``.

O ``impute`` é guarda contra ``NaN``, que ``StandardScaler`` e ``SVC`` não aceitam
e cujo descarte mudaria o recorte. Aqui ela nunca dispara: o descritor vem pronto
do FMA, e ``dataset.py`` aborta se ``celulas_nan`` > 0. A mediana sai só do treino.
"""

from __future__ import annotations

from typing import Sequence

from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Valores da grade. Ficam aqui, em um lugar só, para que a grade reportada no log
# seja exatamente a grade executada.
C_VALUES: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)
GAMMA_VALUES: tuple[object, ...] = ("scale", 1e-3, 1e-2, 1e-1)
KERNELS: tuple[str, ...] = ("rbf", "linear")
# class_weight entra na grade porque o balanceamento entre gêneros é questão
# aberta: deixar a escolha para a validação cruzada, e não para o autor do
# código, é o único caminho honesto enquanto a distribuição real for desconhecida.
CLASS_WEIGHTS: tuple[object, ...] = (None, "balanced")
PCA_COMPONENTS: tuple[int, ...] = (10, 20)

REDUCERS = ("none", "pca")


def build_pipeline(*, random_state: int, reduce_dim: str = "none") -> Pipeline:
    """Monta o pipeline ``scale`` → ``reduce_dim`` → ``classify``.

    Args:
        random_state: semente do SVC e do PCA.
        reduce_dim: ``"none"`` (passo neutro) ou ``"pca"``.
    """
    if reduce_dim not in REDUCERS:
        raise ValueError(
            f"reduce_dim inválido: {reduce_dim!r}. Use um de {REDUCERS}."
        )

    if reduce_dim == "pca":
        reducer = PCA(random_state=random_state)
    else:
        # "passthrough" mantém o passo no pipeline (e portanto o nome do
        # parâmetro estável) sem transformar nada.
        reducer = "passthrough"

    return Pipeline(
        steps=[
            # Mediana, não média: a média desloca o imputado sob cauda pesada, e
            # há curtose e assimetria entre os 7 agregadores. Inócuo sem NaN.
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("reduce_dim", reducer),
            ("classify", SVC(random_state=random_state)),
        ]
    )


def build_param_grid(
    *,
    reduce_dim: str = "none",
    c_values: Sequence[float] = C_VALUES,
    gamma_values: Sequence[object] = GAMMA_VALUES,
    kernels: Sequence[str] = KERNELS,
    class_weights: Sequence[object] = CLASS_WEIGHTS,
    pca_components: Sequence[int] = PCA_COMPONENTS,
) -> list[dict]:
    """Grade de busca sobre o pipeline inteiro.

    ``gamma`` só faz sentido para kernels não lineares, então a grade é uma lista
    de dicionários (um bloco por kernel) em vez de um produto cartesiano único —
    assim não se gastam ajustes em combinações redundantes de ``linear`` ×
    ``gamma``.
    """
    if reduce_dim not in REDUCERS:
        raise ValueError(
            f"reduce_dim inválido: {reduce_dim!r}. Use um de {REDUCERS}."
        )

    grid: list[dict] = []
    for kernel in kernels:
        block: dict = {
            "classify__kernel": [kernel],
            "classify__C": list(c_values),
            "classify__class_weight": list(class_weights),
        }
        if kernel != "linear":
            block["classify__gamma"] = list(gamma_values)
        if reduce_dim == "pca":
            block["reduce_dim__n_components"] = list(pca_components)
        grid.append(block)
    return grid


def grid_size(grid: Sequence[dict]) -> int:
    """Número de combinações de hiperparâmetros na grade."""
    total = 0
    for block in grid:
        combinations = 1
        for values in block.values():
            combinations *= len(values)
        total += combinations
    return total
