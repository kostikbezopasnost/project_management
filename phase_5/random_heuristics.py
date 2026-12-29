"""
random_heuristics.py
Случайные порядки задач с локальным поиском (local search) для улучшения решения.
"""

import random
from typing import Dict, List, Tuple
from deterministic_heuristics import (
    TASKS, RESOURCE_CAPACITIES, schedule_with_resources, calculate_cpm
)


def is_valid_order(task_order: List[str], tasks: Dict) -> bool:
    """Проверяет, что порядок задач удовлетворяет ограничениям предшествования."""
    position = {task_id: i for i, task_id in enumerate(task_order)}

    for task_id in task_order:
        for pred in tasks[task_id]["predecessors"]:
            if position[pred] >= position[task_id]:
                return False
    return True


def generate_random_valid_order(tasks: Dict) -> List[str]:
    """Генерирует случайный порядок задач с учётом предшествования."""
    task_ids = list(tasks.keys())
    random.shuffle(task_ids)

    # Топологическая сортировка с случайным выбором
    result = []
    remaining = set(task_ids)

    while remaining:
        # Находим задачи, все предшественники которых уже в результате
        available = [
            task_id for task_id in remaining
            if all(pred in result for pred in tasks[task_id]["predecessors"])
        ]

        if not available:
            # Если нет доступных задач, но остались задачи — ошибка
            break

        # Выбираем случайную доступную задачу
        chosen = random.choice(available)
        result.append(chosen)
        remaining.remove(chosen)

    return result


def local_search_improve(task_order: List[str], tasks: Dict,
                         capacities: Dict, max_iterations: int = 1000) -> Tuple[List[str], int]:
    """
    Локальный поиск: меняет местами соседние задачи и проверяет улучшение.
    """
    current_order = task_order.copy()
    _, _, current_makespan = schedule_with_resources(current_order, tasks, capacities)

    improved = True
    iteration = 0

    while improved and iteration < max_iterations:
        improved = False
        iteration += 1

        for i in range(len(current_order) - 1):
            # Пробуем поменять местами задачи i и i+1
            new_order = current_order.copy()
            new_order[i], new_order[i + 1] = new_order[i + 1], new_order[i]

            # Проверяем валидность
            if not is_valid_order(new_order, tasks):
                continue

            # Считаем makespan
            _, _, new_makespan = schedule_with_resources(new_order, tasks, capacities)

            # Если лучше — принимаем
            if new_makespan < current_makespan:
                current_order = new_order
                current_makespan = new_makespan
                improved = True
                break

    return current_order, current_makespan


def random_heuristics_search(tasks: Dict, capacities: Dict,
                             num_random_starts: int = 50,
                             num_iterations_per_start: int = 3) -> Tuple[List[str], int]:
    """
    Генерирует случайные порядки и улучшает каждый локальным поиском.
    """
    best_order = None
    best_makespan = float('inf')

    for start in range(num_random_starts):
        # Генерируем случайный порядок
        random_order = generate_random_valid_order(tasks)

        # Улучшаем локальным поиском
        for _ in range(num_iterations_per_start):
            improved_order, improved_makespan = local_search_improve(
                random_order, tasks, capacities
            )

            if improved_makespan < best_makespan:
                best_order = improved_order
                best_makespan = improved_makespan

            random_order = improved_order

    return best_order, best_makespan


def main():
    print("=" * 60)
    print("СЛУЧАЙНЫЕ ЭВРИСТИКИ С ЛОКАЛЬНЫМ ПОИСКОМ")
    print("=" * 60)

    # Параметры поиска
    NUM_RANDOM_STARTS = 50
    NUM_ITERATIONS_PER_START = 3

    print(f"\nПараметры поиска:")
    print(f"  Случайных стартов: {NUM_RANDOM_STARTS}")
    print(f"  Итераций локального поиска на старт: {NUM_ITERATIONS_PER_START}")
    print(f"  Всего прогонов: {NUM_RANDOM_STARTS * NUM_ITERATIONS_PER_START}")
    print()

    # Запускаем поиск
    best_order, best_makespan = random_heuristics_search(
        TASKS, RESOURCE_CAPACITIES, NUM_RANDOM_STARTS, NUM_ITERATIONS_PER_START
    )

    # Выводим результат
    print("=" * 60)
    print("РЕЗУЛЬТАТ")
    print("=" * 60)
    print(f"Лучший makespan: {best_makespan} ч")
    print()

    # Детализация расписания
    start_times, finish_times, _ = schedule_with_resources(
        best_order, TASKS, RESOURCE_CAPACITIES
    )

    print("Расписание задач:")
    print(f"{'ID':<6} {'Задача':<40} {'Начало':<8} {'Конец':<8}")
    print("-" * 70)

    for task_id in best_order:
        task_name = TASKS[task_id]["name"]
        print(f"{task_id:<6} {task_name:<40} {start_times[task_id]:<8} {finish_times[task_id]:<8}")

    print("=" * 60)
    print(f"\nИтоговое решение: {best_makespan} ч")



if __name__ == "__main__":
    main()
