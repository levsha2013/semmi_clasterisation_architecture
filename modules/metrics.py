import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def clustering_similarity(labels1, labels2, method='adjusted_rand'):
    """
    Вычисляет степень схожести двух результатов кластеризации.

    Parameters:
    -----------
    labels1 : array-like
        Метки кластеров из первого разбиения
    labels2 : array-like
        Метки кластеров из второго разбиения
    method : str, default='adjusted_rand'
        Метод расчета: 'adjusted_rand', 'nmi', 'purity', 'fowlkes_mallows'

    Returns:
    --------
    float
        Значение метрики от 0 (разные) до 1 (идентичные)
    """
    labels1 = np.array(labels1)
    labels2 = np.array(labels2)

    if len(labels1) != len(labels2):
        raise ValueError("Длины массивов меток должны совпадать")

    if method == 'adjusted_rand':
        # Adjusted Rand Index - самая популярная метрика
        # Учитывает случайные совпадения
        ari = adjusted_rand_score(labels1, labels2)
        # ARI может быть отрицательным, нормализуем к [0, 1]
        return (ari + 1) / 2

    elif method == 'nmi':
        # Normalized Mutual Information
        # Основана на теории информации
        return normalized_mutual_info_score(labels1, labels2)

    elif method == 'purity':
        # Purity - простая и интуитивная метрика
        return _purity_score(labels1, labels2)

    elif method == 'fowlkes_mallows':
        # Fowlkes-Mallows Index
        return _fowlkes_mallows_score(labels1, labels2)

    else:
        raise ValueError(f"Неизвестный метод: {method}")


def _purity_score(labels_true, labels_pred):
    """
    Вычисляет Purity Score.
    """
    # Матрица сопряженности
    contingency_matrix = np.zeros((len(np.unique(labels_true)),
                                   len(np.unique(labels_pred))))

    for i, label_true in enumerate(np.unique(labels_true)):
        for j, label_pred in enumerate(np.unique(labels_pred)):
            contingency_matrix[i, j] = np.sum((labels_true == label_true) &
                                              (labels_pred == label_pred))

    return np.sum(np.max(contingency_matrix, axis=0)) / len(labels_true)


def _fowlkes_mallows_score(labels1, labels2):
    """
    Вычисляет Fowlkes-Mallows Index.
    """
    # Количество пар объектов
    n = len(labels1)

    # True Positives: пары в одном кластере в обоих разбиениях
    tp = 0
    for i in range(n):
        for j in range(i + 1, n):
            if (labels1[i] == labels1[j]) and (labels2[i] == labels2[j]):
                tp += 1

    # False Positives: пары вместе в labels1, но раздельно в labels2
    fp = 0
    for i in range(n):
        for j in range(i + 1, n):
            if (labels1[i] == labels1[j]) and (labels2[i] != labels2[j]):
                fp += 1

    # False Negatives: пары раздельно в labels1, но вместе в labels2
    fn = 0
    for i in range(n):
        for j in range(i + 1, n):
            if (labels1[i] != labels1[j]) and (labels2[i] == labels2[j]):
                fn += 1

    if tp + fp == 0 or tp + fn == 0:
        return 0.0

    precision = tp / (tp + fp)
    recall = tp / (tp + fn)

    return np.sqrt(precision * recall)


def v_measure_score(labels1, labels2):
    """
    V-measure - гармоническое среднее между homogeneity и completeness.
    Значения от 0 до 1.
    """
    from sklearn.metrics import v_measure_score as sklearn_v_measure
    return sklearn_v_measure(labels1, labels2)


# Пример использования
if __name__ == "__main__":
    # Два идентичных разбиения
    labels_a = [0, 0, 1, 1, 2, 2]
    labels_b = [0, 0, 1, 1, 2, 2]

    print("Идентичные разбиения:")
    print(f"Adjusted Rand Index: {clustering_similarity(labels_a, labels_b, 'adjusted_rand'):.3f}")
    print(f"NMI: {clustering_similarity(labels_a, labels_b, 'nmi'):.3f}")
    print(f"Purity: {clustering_similarity(labels_a, labels_b, 'purity'):.3f}")
    print(f"Fowlkes-Mallows: {clustering_similarity(labels_a, labels_b, 'fowlkes_mallows'):.3f}")

    # Похожие, но не идентичные разбиения
    labels_c = [0, 0, 1, 1, 2, 2]
    labels_d = [1, 1, 0, 0, 2, 2]  # переставлены метки кластеров

    print("\nПохожие разбиения (переставлены метки):")
    print(f"Adjusted Rand Index: {clustering_similarity(labels_c, labels_d, 'adjusted_rand'):.3f}")
    print(f"NMI: {clustering_similarity(labels_c, labels_d, 'nmi'):.3f}")
    print(f"Purity: {clustering_similarity(labels_c, labels_d, 'purity'):.3f}")
    print(f"Fowlkes-Mallows: {clustering_similarity(labels_c, labels_d, 'fowlkes_mallows'):.3f}")

    # Совершенно разные разбиения
    labels_e = [0, 0, 1, 1, 2, 2]
    labels_f = [0, 1, 0, 1, 0, 1]

    print("\nСовершенно разные разбиения:")
    print(f"Adjusted Rand Index: {clustering_similarity(labels_e, labels_f, 'adjusted_rand'):.3f}")
    print(f"NMI: {clustering_similarity(labels_e, labels_f, 'nmi'):.3f}")
    print(f"Purity: {clustering_similarity(labels_e, labels_f, 'purity'):.3f}")
    print(f"Fowlkes-Mallows: {clustering_similarity(labels_e, labels_f, 'fowlkes_mallows'):.3f}")
