"""Partição dos dados: agrupada por artista/álbum e estratificada por gênero.

Requisito, não opção: faixas do mesmo artista ou álbum nos dois lados inflam o
resultado, porque o classificador passa a reconhecer assinatura de produção em vez
de gênero (efeito álbum / filtro de artista). Daí ``GroupShuffleSplit`` no teste,
``StratifiedGroupKFold`` na validação cruzada — que mantém os grupos disjuntos
**e** estratifica — e o vetor de grupos repassado no ``.fit()`` da busca.

O modo ``nenhum`` desliga o agrupamento, para o log medir por contraste quanto o
data leakage inflava o resultado; não é modo de produção.

Limitação inerente: ``GroupShuffleSplit`` **não** estratifica, de modo que a
proporção entre classes deixa de ser controlada e uma classe rara pode ficar de
fora. O módulo verifica isso e falha com mensagem explícita, em vez de seguir com
partição inválida.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)


def split_train_test(
    *,
    y: np.ndarray,
    groups: np.ndarray | None,
    test_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Índices de treino e teste, agrupados quando ``groups`` é fornecido.

    Returns:
        ``(indices_treino, indices_teste, descricao_da_estrategia)``.
    """
    indices = np.arange(len(y))
    if groups is None:
        train_idx, test_idx = train_test_split(
            indices, test_size=test_size, random_state=random_state, stratify=y
        )
        strategy = (
            f"train_test_split(test_size={test_size}, stratify=y, "
            f"random_state={random_state}) — SEM agrupamento"
        )
        return np.sort(train_idx), np.sort(test_idx), strategy

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(splitter.split(indices, y, groups))
    strategy = (
        f"GroupShuffleSplit(n_splits=1, test_size={test_size}, "
        f"random_state={random_state}) — grupos disjuntos"
    )
    return np.sort(train_idx), np.sort(test_idx), strategy


def make_cv(
    *, groups: np.ndarray | None, n_splits: int, random_state: int
) -> tuple[object, str]:
    """Validador cruzado: ``StratifiedGroupKFold`` com grupos, ``StratifiedKFold`` sem."""
    if groups is None:
        cv = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        return cv, (
            f"StratifiedKFold(n_splits={n_splits}, shuffle=True, "
            f"random_state={random_state}) — SEM agrupamento"
        )
    cv = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    return cv, (
        f"StratifiedGroupKFold(n_splits={n_splits}, shuffle=True, "
        f"random_state={random_state}) — grupos disjuntos entre partições"
    )


def check_split(
    *,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    groups: np.ndarray | None,
    class_names: list[str],
) -> dict:
    """Valida a partição e devolve o que precisa ir para o log.

    Falha (``ValueError``) se alguma classe ficar ausente do treino ou do teste —
    situação possível com partição agrupada, porque ela não estratifica.
    """
    faltando_treino = [
        class_names[code]
        for code in range(len(class_names))
        if not np.any(y[train_idx] == code)
    ]
    faltando_teste = [
        class_names[code]
        for code in range(len(class_names))
        if not np.any(y[test_idx] == code)
    ]
    if faltando_treino or faltando_teste:
        raise ValueError(
            "partição agrupada deixou classe(s) sem amostra: "
            f"ausentes no treino {faltando_treino}, ausentes no teste "
            f"{faltando_teste}. Partição por grupo não estratifica; com poucos "
            "grupos na classe minoritária isso acontece. Ajuste o número de "
            "grupos por classe ou --test-size."
        )

    info: dict = {"grupos_disjuntos": None, "grupos_treino": None, "grupos_teste": None}
    if groups is not None:
        grupos_treino = set(np.unique(groups[train_idx]).tolist())
        grupos_teste = set(np.unique(groups[test_idx]).tolist())
        intersecao = grupos_treino & grupos_teste
        info = {
            "grupos_disjuntos": not intersecao,
            "grupos_treino": len(grupos_treino),
            "grupos_teste": len(grupos_teste),
            "grupos_em_comum": sorted(intersecao),
        }
        if intersecao:
            raise ValueError(
                f"grupos presentes em treino e teste: {sorted(intersecao)} — "
                "a partição agrupada falhou."
            )
    return info


def audit_cv(
    *,
    cv,
    y: np.ndarray,
    groups: np.ndarray | None,
    n_classes: int,
) -> dict:
    """Percorre as partições da validação cruzada e confere a mecânica.

    Verifica, para cada partição: quantas amostras em treino e validação, se todas
    as classes estão presentes na validação e — quando há grupos — se os grupos de
    treino e validação são disjuntos.
    """
    X_dummy = np.zeros((len(y), 1))
    folds = []
    disjoint = True
    all_classes_present = True
    for fold, (train_idx, valid_idx) in enumerate(cv.split(X_dummy, y, groups), start=1):
        classes_presentes = int(len(np.unique(y[valid_idx])))
        if classes_presentes < n_classes:
            all_classes_present = False
        entry = {
            "particao": fold,
            "treino": int(len(train_idx)),
            "validacao": int(len(valid_idx)),
            "classes_na_validacao": classes_presentes,
        }
        if groups is not None:
            comum = set(np.unique(groups[train_idx]).tolist()) & set(
                np.unique(groups[valid_idx]).tolist()
            )
            entry["grupos_disjuntos"] = not comum
            if comum:
                disjoint = False
        folds.append(entry)
    return {
        "particoes": folds,
        "grupos_disjuntos_em_todas": disjoint if groups is not None else None,
        "todas_as_classes_em_todas_validacoes": all_classes_present,
    }


def min_groups_per_class(y: np.ndarray, groups: np.ndarray, n_classes: int) -> int:
    """Menor número de grupos distintos observado em uma classe."""
    contagens = []
    for code in range(n_classes):
        mask = y == code
        contagens.append(int(len(np.unique(groups[mask]))) if np.any(mask) else 0)
    return min(contagens)
