"""Métricas de avaliação por classe, calculadas a partir da matriz de confusão.

ACU, SEN, ESP, EFC, VPP, VPN e MCC são definidas sobre uma matriz de confusão
binária (VP, FP, FN, VN). No caso multiclasse a matriz é expandida: para cada
classe, contagens *uma-contra-o-resto* e, a partir delas, as métricas abaixo.

* ACU = (VP + VN) / N — no caso multiclasse, a proporção de acertos totais.
* SEN = VP / (VP + FN)  — sensibilidade (coincide com a revocação da classe).
* ESP = VN / (VN + FP)  — especificidade.
* EFC = (SEN + ESP) / 2 — eficiência (média aritmética das duas).
* VPP = VP / (VP + FP)  — valor preditivo positivo (coincide com a precisão).
* VPN = VN / (VN + FN)  — valor preditivo negativo.
* MCC = (VP·VN − FP·FN) / sqrt((VP+FP)(VP+FN)(VN+FP)(VN+FN)), com **denominador
  zero tratado como 1**, o que leva o coeficiente a 0.

As métricas entram no **relatório**; o critério de seleção de hiperparâmetros
segue F1 macro (``scoring=f1_macro``).

Nota de sobreposição: VPP é a mesma quantidade que a precisão e SEN a mesma que a
revocação, calculadas uma-contra-o-resto. O que se acrescenta ao relatório do
scikit-learn é ESP, EFC, VPN e MCC.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import confusion_matrix, matthews_corrcoef


def _safe_ratio(numerator: float, denominator: float) -> float:
    """Razão com denominador zero convencionado como 0 (classe ausente)."""
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def one_vs_rest_counts(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int
) -> list[dict[str, int]]:
    """VP, FP, FN e VN de cada classe, na expansão uma-contra-o-resto."""
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    total = int(matrix.sum())
    counts = []
    for index in range(n_classes):
        true_positive = int(matrix[index, index])
        false_negative = int(matrix[index, :].sum()) - true_positive
        false_positive = int(matrix[:, index].sum()) - true_positive
        true_negative = total - true_positive - false_negative - false_positive
        counts.append(
            {
                "VP": true_positive,
                "FP": false_positive,
                "FN": false_negative,
                "VN": true_negative,
            }
        )
    return counts


def mcc_from_counts(counts: dict[str, int]) -> float:
    """MCC com denominador zero convencionado como 1."""
    vp, fp, fn, vn = counts["VP"], counts["FP"], counts["FN"], counts["VN"]
    numerator = float(vp * vn - fp * fn)
    denominator = math.sqrt(float((vp + fp) * (vp + fn) * (vn + fp) * (vn + fn)))
    if denominator == 0.0:
        denominator = 1.0
    return numerator / denominator


def metricas_confusao(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]
) -> dict:
    """Agregado, por classe e média macro das por classe."""
    n_classes = len(class_names)
    counts = one_vs_rest_counts(y_true, y_pred, n_classes)

    per_class = []
    for index, name in enumerate(class_names):
        c = counts[index]
        sen = _safe_ratio(c["VP"], c["VP"] + c["FN"])
        esp = _safe_ratio(c["VN"], c["VN"] + c["FP"])
        per_class.append(
            {
                "classe": name,
                "VP": c["VP"],
                "FP": c["FP"],
                "FN": c["FN"],
                "VN": c["VN"],
                "SEN": sen,
                "ESP": esp,
                "EFC": (sen + esp) / 2.0,
                "VPP": _safe_ratio(c["VP"], c["VP"] + c["FP"]),
                "VPN": _safe_ratio(c["VN"], c["VN"] + c["FN"]),
                "MCC": mcc_from_counts(c),
            }
        )

    def macro(key: str) -> float:
        return float(np.mean([item[key] for item in per_class]))

    # ACU multiclasse: proporção de acertos totais (equação 69 generalizada).
    acuracia = _safe_ratio(int(np.sum(np.asarray(y_true) == np.asarray(y_pred))), len(y_true))

    return {
        "ACU": acuracia,
        # MCC multiclasse do scikit-learn (generalização de Gorodkin), reportado
        # ao lado da média das versões uma-contra-o-resto.
        "MCC_multiclasse": float(matthews_corrcoef(y_true, y_pred)),
        "MCC_macro_uma_contra_resto": macro("MCC"),
        "SEN_macro": macro("SEN"),
        "ESP_macro": macro("ESP"),
        "EFC_macro": macro("EFC"),
        "VPP_macro": macro("VPP"),
        "VPN_macro": macro("VPN"),
        "por_classe": per_class,
    }


def formatar_tabela_metricas(metrics: dict) -> str:
    """Tabela textual das métricas por classe, em pt-BR."""
    header = (
        f"  {'classe':<24}{'VP':>5}{'FP':>5}{'FN':>5}{'VN':>5}"
        f"{'SEN':>8}{'ESP':>8}{'EFC':>8}{'VPP':>8}{'VPN':>8}{'MCC':>8}"
    )
    lines = [header]
    for item in metrics["por_classe"]:
        lines.append(
            f"  {item['classe']:<24}{item['VP']:>5}{item['FP']:>5}"
            f"{item['FN']:>5}{item['VN']:>5}"
            f"{item['SEN']:>8.4f}{item['ESP']:>8.4f}{item['EFC']:>8.4f}"
            f"{item['VPP']:>8.4f}{item['VPN']:>8.4f}{item['MCC']:>8.4f}"
        )
    return "\n".join(lines)
