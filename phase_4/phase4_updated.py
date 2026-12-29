"""Фаза 4. Монте-Карло для девяти задач фазы 5.

Трёхточечные оценки взяты из файла
Calculation_of_three_8209_point_estimates_for_phase_8239_5.xlsx.
История недель условная (в исходном файле её нет).
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

SEED = 20261201
N_RUNS = 50_000

TASKS = [
    ("5.1", "Разложить проект на 20–25 задач", 1.5, 2.0, 3.0),
    ("5.2", "Определить состав команды", 0.25, 0.5, 1.0),
    ("5.3", "Указать ресурсные требования", 1.0, 1.5, 2.5),
    ("5.4", "Построить связи предшествования", 1.0, 1.5, 2.5),
    ("5.5", "Подготовить входные данные для эвристик", 0.5, 1.0, 1.5),
    ("5.6", "Запустить детерминированные эвристики", 1.5, 2.0, 3.5),
    ("5.7", "Сгенерировать случайные эвристики и выбрать лучшее решение", 1.0, 2.0, 4.0),
    ("5.8", "Перевести решение на 8-часовой рабочий график", 1.0, 1.5, 2.5),
    ("5.9", "Оформить результаты и обновить RACI", 1.0, 1.5, 2.5),
]

# Условная недельная история из прошлой версии работы.
TASKS_PER_WEEK = np.array([3, 4, 2, 5, 3, 4, 1, 5, 2, 4], dtype=int)
TEAM_HOURS_PER_WEEK = np.array([12, 16, 10, 19, 14, 17, 8, 20, 11, 16], dtype=float)


def simulate_task_counts(rng):
    remaining = np.full(N_RUNS, len(TASKS), dtype=int)
    weeks = np.zeros(N_RUNS, dtype=int)
    while np.any(remaining > 0):
        active = np.flatnonzero(remaining > 0)
        remaining[active] -= rng.choice(TASKS_PER_WEEK, size=len(active), replace=True)
        weeks[active] += 1
    return weeks


def simulate_hours(rng):
    estimates = np.asarray([task[2:5] for task in TASKS], dtype=float)
    samples = rng.triangular(estimates[:, 0], estimates[:, 1], estimates[:, 2],
                             size=(N_RUNS, len(TASKS)))
    work_remaining = samples.sum(axis=1)
    weeks = np.zeros(N_RUNS, dtype=int)
    while np.any(work_remaining > 0):
        active = np.flatnonzero(work_remaining > 0)
        work_remaining[active] -= rng.choice(TEAM_HOURS_PER_WEEK, size=len(active), replace=True)
        weeks[active] += 1
    return weeks, samples.sum(axis=1)


def p_nearest(weeks, fraction):
    values, counts = np.unique(weeks, return_counts=True)
    return int(values[np.searchsorted(np.cumsum(counts), fraction * len(weeks), side='left')])


def distribution(weeks):
    values, counts = np.unique(weeks, return_counts=True)
    return [(int(v), int(c), float(c / len(weeks)), float(sum(counts[:i+1]) / len(weeks)))
            for i, (v, c) in enumerate(zip(values, counts))]


def draw(weeks, name, filename):
    values, counts = np.unique(weeks, return_counts=True)
    plt.figure(figsize=(7, 4))
    plt.bar(values, counts / len(weeks) * 100)
    plt.xlabel('Длительность, недель')
    plt.ylabel('Доля запусков, %')
    plt.xticks(values)
    plt.title(name)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def main():
    rng = np.random.default_rng(SEED)
    first = simulate_task_counts(rng)
    second, total_hours = simulate_hours(rng)
    root = Path(__file__).resolve().parent
    for number, weeks in [(1, first), (2, second)]:
        print(f'Модель {number}: среднее {weeks.mean():.3f}, P50={p_nearest(weeks, .5)}, '
              f'P80={p_nearest(weeks, .8)}, P90={p_nearest(weeks, .9)} недель')
        rows = distribution(weeks)
        print('Распределение:', [(x[0], x[1]) for x in rows])
        with (root / f'phase4_model_{number}_frequency.csv').open('w', newline='', encoding='utf-8-sig') as f:
            out = csv.writer(f, delimiter=';')
            out.writerow(['Неделя', 'Количество симуляций', 'Доля', 'Накопленная доля'])
            out.writerows(rows)
        draw(weeks, f'Модель {number}', root / f'phase4_model_{number}.png')
    arr = np.asarray([task[2:] for task in TASKS], dtype=float)
    print('Суммарные O/M/P:', arr.sum(axis=0))
    print('Ожидание PERT:', ((arr[:,0]+4*arr[:,1]+arr[:,2])/6).sum())
    print('Теоретическое ожидание треугольного:', (arr.mean(axis=1)).sum())
    print('Среднее из симуляции, часы:', total_hours.mean())
    print('Средняя историческая ёмкость, ч/нед.:', TEAM_HOURS_PER_WEEK.mean())

if __name__ == '__main__':
    main()
