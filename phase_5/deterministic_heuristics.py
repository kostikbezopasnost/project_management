"""
deterministic_heuristics.py
12 детерминированных эвристик для задачи планирования с ресурсными ограничениями (RCPSP).
"""

import itertools
from typing import Dict, List, Tuple, Optional
import numpy as np


# ==================== ДАННЫЕ ИЗ EXCEL ====================
TASKS = {
    "T-01": {"name": "Инициализация проекта", "duration": 6, "resources": {"BE": 1, "FE": 1, "DB": 0, "QA": 0, "OPS": 1}, "predecessors": []},
    "T-02": {"name": "Проектирование БД", "duration": 4, "resources": {"BE": 1, "FE": 0, "DB": 1, "QA": 0, "OPS": 0}, "predecessors": ["T-01"]},
    "T-03": {"name": "Backend: Аутентификация", "duration": 4, "resources": {"BE": 2, "FE": 0, "DB": 0, "QA": 0, "OPS": 0}, "predecessors": ["T-02"]},
    "T-04": {"name": "Frontend: Вход/регистрация", "duration": 3, "resources": {"BE": 0, "FE": 2, "DB": 0, "QA": 0, "OPS": 0}, "predecessors": ["T-03"]},
    "T-05": {"name": "Каталог услуг", "duration": 4, "resources": {"BE": 1, "FE": 1, "DB": 0, "QA": 0, "OPS": 0}, "predecessors": ["T-02"]},
    "T-06": {"name": "Backend: Поиск слотов", "duration": 8, "resources": {"BE": 2, "FE": 0, "DB": 0, "QA": 0, "OPS": 0}, "predecessors": ["T-02"]},
    "T-07": {"name": "Frontend: Поиск времени", "duration": 4, "resources": {"BE": 1, "FE": 1, "DB": 0, "QA": 0, "OPS": 0}, "predecessors": ["T-06"]},
    "T-08": {"name": "Backend: Подача заявки", "duration": 6, "resources": {"BE": 2, "FE": 0, "DB": 0, "QA": 0, "OPS": 0}, "predecessors": ["T-06"]},
    "T-09": {"name": "Frontend: Интерфейс заявки", "duration": 3, "resources": {"BE": 0, "FE": 1, "DB": 0, "QA": 0, "OPS": 0}, "predecessors": ["T-07", "T-08"]},
    "T-10": {"name": "Просмотр своих записей", "duration": 4, "resources": {"BE": 1, "FE": 1, "DB": 0, "QA": 0, "OPS": 0}, "predecessors": ["T-08"]},
    "T-11": {"name": "Отмена записи клиентом", "duration": 5, "resources": {"BE": 1, "FE": 1, "DB": 0, "QA": 0, "OPS": 0}, "predecessors": ["T-10"]},
    "T-12": {"name": "Календарь сотрудника", "duration": 6, "resources": {"BE": 1, "FE": 1, "DB": 0, "QA": 0, "OPS": 0}, "predecessors": ["T-08"]},
    "T-13": {"name": "Работа с заявками", "duration": 6, "resources": {"BE": 1, "FE": 1, "DB": 0, "QA": 0, "OPS": 0}, "predecessors": ["T-09", "T-12"]},
    "T-14": {"name": "Журнал записей", "duration": 7, "resources": {"BE": 1, "FE": 1, "DB": 0, "QA": 0, "OPS": 0}, "predecessors": ["T-08"]},
    "T-15": {"name": "Справочники", "duration": 7, "resources": {"BE": 1, "FE": 1, "DB": 0, "QA": 0, "OPS": 0}, "predecessors": ["T-02"]},
    "T-16": {"name": "Экстренная отмена", "duration": 8, "resources": {"BE": 1, "FE": 1, "DB": 0, "QA": 0, "OPS": 0}, "predecessors": ["T-14"]},
    "T-17": {"name": "Фоновое задание", "duration": 4, "resources": {"BE": 1, "FE": 0, "DB": 0, "QA": 0, "OPS": 0}, "predecessors": ["T-08"]},
    "T-18": {"name": "Интеграционное тестирование", "duration": 8, "resources": {"BE": 1, "FE": 1, "DB": 0, "QA": 1, "OPS": 0}, "predecessors": ["T-04", "T-09", "T-11", "T-13", "T-16", "T-17"]},
    "T-19": {"name": "Документация", "duration": 4, "resources": {"BE": 1, "FE": 1, "DB": 0, "QA": 0, "OPS": 0}, "predecessors": ["T-18"]},
    "T-20": {"name": "Развёртывание", "duration": 4, "resources": {"BE": 1, "FE": 0, "DB": 0, "QA": 0, "OPS": 1}, "predecessors": ["T-18"]},
    "T-21": {"name": "Приёмочное тестирование", "duration": 6, "resources": {"BE": 1, "FE": 1, "DB": 0, "QA": 1, "OPS": 0}, "predecessors": ["T-20"]},
}

RESOURCE_CAPACITIES = {"BE": 2, "FE": 2, "DB": 1, "QA": 1, "OPS": 1}


# ==================== ПРОВЕРКА ВАЛИДНОСТИ ПОРЯДКА ====================
def is_valid_order(task_order: List[str], tasks: Dict) -> bool:
    """Проверяет, что порядок задач удовлетворяет ограничениям предшествования."""
    position = {task_id: i for i, task_id in enumerate(task_order)}

    for task_id in task_order:
        for pred in tasks[task_id]["predecessors"]:
            if position[pred] >= position[task_id]:
                return False
    return True


def topological_sort_with_priority(tasks: Dict, priority_func) -> List[str]:
    """
    Топологическая сортировка с учётом приоритета.
    На каждом шаге выбирает доступную задачу с наивысшим приоритетом.
    """
    result = []
    remaining = set(tasks.keys())

    while remaining:
        # Находим задачи, все предшественники которых уже в результате
        available = [
            task_id for task_id in remaining
            if all(pred in result for pred in tasks[task_id]["predecessors"])
        ]

        if not available:
            # Цикл в зависимостях — ошибка
            raise ValueError("Циклическая зависимость в задачах")

        # Выбираем задачу с наивысшим приоритетом
        chosen = min(available, key=priority_func)
        result.append(chosen)
        remaining.remove(chosen)

    return result


# ==================== CPM (Critical Path Method) ====================
def calculate_cpm(tasks: Dict) -> Tuple[Dict, Dict, Dict, Dict, int]:
    """Рассчитывает ранние/поздние начала и завершения для всех задач."""
    # Прямой проход (Forward Pass)
    early_start = {}
    early_finish = {}

    for task_id in tasks:
        predecessors = tasks[task_id]["predecessors"]
        if not predecessors:
            early_start[task_id] = 0
        else:
            early_start[task_id] = max(early_finish[p] for p in predecessors)
        early_finish[task_id] = early_start[task_id] + tasks[task_id]["duration"]

    project_duration = max(early_finish.values())

    # Обратный проход (Backward Pass)
    late_finish = {}
    late_start = {}

    # Находим задачи без последователей
    successors = {task_id: [] for task_id in tasks}
    for task_id, task_data in tasks.items():
        for pred in task_data["predecessors"]:
            successors[pred].append(task_id)

    for task_id in reversed(list(tasks.keys())):
        if not successors[task_id]:
            late_finish[task_id] = project_duration
        else:
            late_finish[task_id] = min(late_start[s] for s in successors[task_id])
        late_start[task_id] = late_finish[task_id] - tasks[task_id]["duration"]

    return early_start, early_finish, late_start, late_finish, project_duration


def calculate_slack(early_start: Dict, early_finish: Dict,
                   late_start: Dict, late_finish: Dict) -> Tuple[Dict, Dict]:
    """Рассчитывает общий и свободный резервы для каждой задачи."""
    total_slack = {}
    free_slack = {}

    for task_id in early_start:
        total_slack[task_id] = late_start[task_id] - early_start[task_id]

        # Свободный резерв = min(ES последователей) - EF данной задачи
        successors = []
        for other_id, other_data in TASKS.items():
            if task_id in other_data["predecessors"]:
                successors.append(other_id)

        if successors:
            min_successor_es = min(early_start[s] for s in successors)
            free_slack[task_id] = max(0, min_successor_es - early_finish[task_id])
        else:
            free_slack[task_id] = total_slack[task_id]

    return total_slack, free_slack


# ==================== SCHEDULING WITH RESOURCE CONSTRAINTS ====================
def schedule_with_resources(task_order: List[str], tasks: Dict,
                           capacities: Dict) -> Tuple[Dict, Dict, int]:
    """
    Планирует задачи в заданном порядке с учётом ресурсных ограничений.
    Возвращает start_times, finish_times, makespan.
    """
    start_times = {}
    finish_times = {}
    resource_usage = {res: [] for res in capacities}  # Список (start, end, amount)

    for task_id in task_order:
        task = tasks[task_id]
        duration = task["duration"]
        resources = task["resources"]
        predecessors = task["predecessors"]

        # Раннее начало по предшественникам
        earliest_start = 0
        if predecessors:
            earliest_start = max(finish_times[p] for p in predecessors)

        # Проверяем доступность ресурсов
        current_time = earliest_start

        while True:
            # Проверяем, достаточно ли ресурсов в интервале [current_time, current_time + duration]
            can_start = True

            for res_type, amount_needed in resources.items():
                if amount_needed == 0:
                    continue

                # Проверяем использование ресурса в каждой единице времени
                for t in range(current_time, current_time + duration):
                    used = sum(amt for start, end, amt in resource_usage[res_type]
                             if start <= t < end)
                    if used + amount_needed > capacities[res_type]:
                        can_start = False
                        # Находим, когда освободится ресурс
                        conflict_end = min(end for start, end, amt in resource_usage[res_type]
                                         if start <= t < end and used + amount_needed > capacities[res_type])
                        current_time = max(current_time + 1, conflict_end)
                        break

                if not can_start:
                    break

            if can_start:
                break

        start_times[task_id] = current_time
        finish_times[task_id] = current_time + duration

        # Добавляем использование ресурсов
        for res_type, amount in resources.items():
            if amount > 0:
                resource_usage[res_type].append((current_time, current_time + duration, amount))

    makespan = max(finish_times.values())
    return start_times, finish_times, makespan


# ==================== ЭВРИСТИКИ ====================
def heuristic_slk(tasks: Dict) -> List[str]:
    """SLK - по возрастанию общего резерва"""
    es, ef, ls, lf, _ = calculate_cpm(tasks)
    total_slack, _ = calculate_slack(es, ef, ls, lf)
    return topological_sort_with_priority(tasks, lambda x: total_slack[x])


def heuristic_free(tasks: Dict) -> List[str]:
    """FREE - по возрастанию свободного резерва"""
    es, ef, ls, lf, _ = calculate_cpm(tasks)
    _, free_slack = calculate_slack(es, ef, ls, lf)
    return topological_sort_with_priority(tasks, lambda x: free_slack[x])


def heuristic_lst(tasks: Dict) -> List[str]:
    """LST - по возрастанию позднего времени начала"""
    _, _, ls, _, _ = calculate_cpm(tasks)
    return topological_sort_with_priority(tasks, lambda x: ls[x])


def heuristic_lft(tasks: Dict) -> List[str]:
    """LFT - по возрастанию позднего времени завершения"""
    _, _, _, lf, _ = calculate_cpm(tasks)
    return topological_sort_with_priority(tasks, lambda x: lf[x])


def heuristic_lstlft(tasks: Dict) -> List[str]:
    """LSTLFT - по возрастанию суммы LS + LF"""
    _, _, ls, lf, _ = calculate_cpm(tasks)
    return topological_sort_with_priority(tasks, lambda x: ls[x] + lf[x])


def heuristic_grpw(tasks: Dict) -> List[str]:
    """GRPW - по убыванию суммы длительности задачи и её последователей"""
    successors = {task_id: [] for task_id in tasks}
    for task_id, task_data in tasks.items():
        for pred in task_data["predecessors"]:
            successors[pred].append(task_id)

    def grpw_value(task_id):
        total = tasks[task_id]["duration"]
        for succ in successors[task_id]:
            total += tasks[succ]["duration"]
        return total

    # Для убывания используем отрицание
    return topological_sort_with_priority(tasks, lambda x: -grpw_value(x))


def heuristic_lpt(tasks: Dict) -> List[str]:
    """LPT - по убыванию длительности"""
    return topological_sort_with_priority(tasks, lambda x: -tasks[x]["duration"])


def heuristic_mis(tasks: Dict) -> List[str]:
    """MIS - по убыванию числа прямых последователей"""
    successors = {task_id: [] for task_id in tasks}
    for task_id, task_data in tasks.items():
        for pred in task_data["predecessors"]:
            successors[pred].append(task_id)

    return topological_sort_with_priority(tasks, lambda x: -len(successors[x]))


def heuristic_grd(tasks: Dict) -> List[str]:
    """GRD - по убыванию произведения длительности и суммарных затрат ресурсов"""
    def grd_value(task_id):
        duration = tasks[task_id]["duration"]
        total_resources = sum(tasks[task_id]["resources"].values())
        return duration * total_resources

    return topological_sort_with_priority(tasks, lambda x: -grd_value(x))


def heuristic_grwc(tasks: Dict) -> List[str]:
    """GRWC - по убыванию суммарных затрат ресурсов"""
    def grwc_value(task_id):
        return sum(tasks[task_id]["resources"].values())

    return topological_sort_with_priority(tasks, lambda x: -grwc_value(x))


def heuristic_gcrwc(tasks: Dict) -> List[str]:
    """GCRWC - по убыванию суммы ресурсов задачи и её последователей"""
    successors = {task_id: [] for task_id in tasks}
    for task_id, task_data in tasks.items():
        for pred in task_data["predecessors"]:
            successors[pred].append(task_id)

    def gcrwc_value(task_id):
        total = sum(tasks[task_id]["resources"].values())
        for succ in successors[task_id]:
            total += sum(tasks[succ]["resources"].values())
        return total

    return topological_sort_with_priority(tasks, lambda x: -gcrwc_value(x))


def heuristic_rot(tasks: Dict) -> List[str]:
    """ROT - по убыванию суммы отношений ресурсов к запасам, делённой на длительность"""
    def rot_value(task_id):
        duration = tasks[task_id]["duration"]
        ratio_sum = 0
        for res_type, amount in tasks[task_id]["resources"].items():
            ratio_sum += amount / RESOURCE_CAPACITIES[res_type]
        return ratio_sum / duration

    return topological_sort_with_priority(tasks, lambda x: -rot_value(x))


# ==================== MAIN ====================
def main():
    heuristics = {
        "SLK": heuristic_slk,
        "FREE": heuristic_free,
        "LST": heuristic_lst,
        "LFT": heuristic_lft,
        "LSTLFT": heuristic_lstlft,
        "GRPW": heuristic_grpw,
        "LPT": heuristic_lpt,
        "MIS": heuristic_mis,
        "GRD": heuristic_grd,
        "GRWC": heuristic_grwc,
        "GCRWC": heuristic_gcrwc,
        "ROT": heuristic_rot,
    }

    results = []

    for name, heuristic_func in heuristics.items():
        task_order = heuristic_func(TASKS)

        # Проверяем валидность порядка
        if not is_valid_order(task_order, TASKS):
            print(f"Предупреждение: эвристика {name} сгенерировала невалидный порядок")
            continue

        start_times, finish_times, makespan = schedule_with_resources(
            task_order, TASKS, RESOURCE_CAPACITIES
        )
        results.append((name, makespan))

    # Сортируем по makespan
    results.sort(key=lambda x: x[1])

    # Выводим результаты
    print("=" * 60)
    print("РЕЗУЛЬТАТЫ ДЕТЕРМИНИРОВАННЫХ ЭВРИСТИК")
    print("=" * 60)
    print(f"{'Эвристика':<12} {'Makespan, ч':<15} {'Отклонение':<15}")
    print("-" * 60)

    best_makespan = results[0][1]
    for name, makespan in results:
        deviation = makespan - best_makespan
        print(f"{name:<12} {makespan:<15} {deviation:<15}")

    print("=" * 60)
    print(f"\nЛучшая эвристика: {results[0][0]} с makespan = {results[0][1]} ч")


if __name__ == "__main__":
    main()
