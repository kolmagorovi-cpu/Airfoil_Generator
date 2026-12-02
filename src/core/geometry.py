"""Геометрические характеристики профиля в формате Selig."""

import numpy as np


def geometry_calculate(x, y):
    """Возвращает словарь геометрических характеристик профиля.

    x, y: одномерные последовательности координат x/c, y/c.
    Порядок: задняя кромка -> верхняя поверхность -> передняя
    кромка -> нижняя поверхность -> задняя кромка.
    Проверка пригодности входных данных выполняется вне этой функции.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    # Удаление последовательных полностью совпадающих точек.
    keep = np.r_[True, (np.diff(x) != 0) | (np.diff(y) != 0)]
    x, y = x[keep], y[keep]

    # Разделение на поверхности по передней кромке.
    i = int(np.argmin(x))
    xu, yu = x[:i + 1][::-1].copy(), y[:i + 1][::-1]
    xl, yl = x[i:].copy(), y[i:]

    # Общая сетка из всех узлов обеих поверхностей. Для кусочно-линейной
    # интерполяции экстремумы и площадь определяются без дополнительного шага сетки.
    x_grid = np.union1d(xu, xl)
    yu_grid = np.interp(x_grid, xu, yu)
    yl_grid = np.interp(x_grid, xl, yl)

    # Вертикальная толщина и средняя линия.
    thickness = yu_grid - yl_grid
    # Для расчёта неотрицательной толщины сохраняем исходный метод.
    # Вставляем точки пересечения с нулём для точного интегрирования max(t, 0).
    crossing = np.flatnonzero((thickness[:-1] * thickness[1:]) < 0)
    if crossing.size:
        x_zero = x_grid[crossing] - thickness[crossing] * (
            x_grid[crossing + 1] - x_grid[crossing]
        ) / (thickness[crossing + 1] - thickness[crossing])
        x_grid = np.union1d(x_grid, x_zero)
        yu_grid = np.interp(x_grid, xu, yu)
        yl_grid = np.interp(x_grid, xl, yl)
        thickness = yu_grid - yl_grid
    thickness = np.maximum(thickness, 0.0)
    camber = (yu_grid + yl_grid) / 2.0

    it = int(np.argmax(thickness))
    ic = int(np.argmax(np.abs(camber)))

    # Интегрирование методом трапеций (совместимо с NumPy 1.x и 2.x).
    area = np.sum((thickness[:-1] + thickness[1:]) * np.diff(x_grid) / 2.0)

    # Преобразование в обычные float для совместимости с json.dumps().
    return {
        "max_thickness": float(thickness[it]),
        "max_thickness_x": float(x_grid[it]),
        "max_camber": float(abs(camber[ic])),
        "max_camber_x": float(x_grid[ic]),
        "max_camber_signed": float(camber[ic]),
        "area": float(area),
        "trailing_edge_thickness": float(thickness[-1]),
    }
