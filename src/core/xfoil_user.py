
from pathlib import Path
from time import perf_counter
import aerosandbox as asb

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Manager, current_process

import warnings

from tqdm import tqdm

import json
import numpy as np
from pathlib import Path

import numpy as np
import scipy as sp
from scipy.stats import qmc
from shapely.geometry import LineString
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = Path("data/xfoil_results")

def reader(file_path):
    with file_path.open("r", encoding="utf-8-sig") as f:
        lines = f.readlines()
    coordinates = np.array((lines))
    return coordinates

def clear_folder(folder):
    for file in folder.iterdir():
        if file.is_file():
            file.unlink()


def saving_results(name, RESULT_DIR, results):
    RESULT_DIR = Path(RESULT_DIR)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    output = RESULT_DIR / f"{name}.json"

    with output.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=lambda x: x.tolist())
        


def xfoil_user(PROFILE_PATH, Re, alpha):
    # Путь к программе XFOIL
    XFOIL_EXE = r"C:\XFOIL\xfoil.exe"
    # Загружаем координаты
    airfoil = asb.Airfoil(
        name=PROFILE_PATH.stem,
        coordinates=str(PROFILE_PATH)
                                    )
    # Настраиваем аэродинамический расчёт
    xf = asb.XFoil(
        airfoil=airfoil,
        Re=Re,
        mach=0,
        n_crit=9,
        max_iter=100,
        timeout=120,
        xfoil_command=XFOIL_EXE,
        hinge_point_x=0.75,
        include_bl_data=True
        )
    # Способ 1: задан угол атаки
    start = perf_counter()
    result = xf.alpha(alpha)
    time = perf_counter() - start
    """""
    # Способ 2: задан коэффициент подъёмной силы
    start = perf_counter()
    result_cl = xf.cl(0.8)
    time_cl = perf_counter() - start
    """
    # Обработка результатов
    #print(f"Время расчёта: {time:.3f} с")

    """""
    if len(result["alpha"]) == 0:
        print("Расчёт не сошёлся")
        continue
    """""
    # Проверка наличия результатов
    if len(result["CL"]) == 0:
        #print(f"Расчёт не сошёлся: Re={Re}, alpha={alpha}")
        return None
    
    """""
    # Интегральные характеристики
    aerodynamics = [result["CL"][0], result["CD"][0],
                    result["CDp"][0], result["CM"][0], 
                    result["CL"][0]/result["CD"][0]]

    # Распределённые характеристики
    boundary_layer= result["bl_data"][0]
    """

    """"
    # Сохраняем полную таблицу распределений
    output = RESULTS_DIR / f"{PROFILE_PATH.stem}.csv"
    bl.to_csv(output, index=False)

    print(f"Результаты сохранены: {output}")
    """
    return result

def sampling(n, method, rng):
    if method == 0:
        return rng.random(n)

    if method == 1:
        return qmc.LatinHypercube(d=1, rng=rng).random(n)[:, 0]

    if method == 2:
        m = (n - 1).bit_length()
        return qmc.Sobol(d=1, scramble=True, rng=rng).random_base2(m)[:n, 0]

    raise ValueError("Неизвестный метод")

def flow_parameters(Re, alpha, n_re, n_alpha, method=1):
    rng = np.random.default_rng(42)

    # Генерация чисел Рейнольдса
    re_values = sampling(n_re, method, rng)
    re_values = Re[0] * (Re[1] / Re[0]) ** re_values

    # Формирование пакетов
    batches = []

    for re in re_values:
        alphas = sampling(n_alpha, method, rng)
        alphas = alpha[0] + alphas * (alpha[1] - alpha[0])

        batches.append((re, alphas))

    return batches


def calculate_profile(file_path, dp, progress_queue, job_id):

    name = file_path.stem
    results = []

    # Сообщаем основному процессу о начале обработки
    pid = current_process().pid
    progress_queue.put(("start", job_id, pid, name))

    for Re, alphas in dp:

        #result = xfoil_user(file_path, Re, alphas)
        # Перехватываем предупреждения XFOIL
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always")
            result = xfoil_user(file_path, Re, alphas)

        # Передаём предупреждения основному процессу
        for message in messages:
            if "XFoil run timed out!" in str(message.message):
                progress_queue.put(("timeout", job_id))
            else:
                progress_queue.put(("warning", job_id, str(message.message)))

        # Передаём предупреждения основному процессу
        for message in messages:

            if "XFoil run timed out!" in str(message.message):
                progress_queue.put(("timeout", job_id))
            else:
                progress_queue.put(("warning", job_id, str(message.message)))

        if result is not None:

            for i, angle in enumerate(result["alpha"]):

                cl = float(result["CL"][i])
                cd = float(result["CD"][i])
                cdp = float(result["CDp"][i])
                cm = float(result["CM"][i])

                results.append({
                    "Re": float(Re),
                    "alpha": float(angle),
                    "aerodynamics": [
                        cl, cd, cdp, cm,
                        cl / cd if cd != 0 else None
                    ],
                    "boundary_layer": result["bl_data"][i].to_dict(orient="list")
                })

        # Сообщаем о завершении пакета углов
        progress_queue.put(("progress", job_id, len(alphas)))

    # Сохраняем результаты профиля
    saving_results(name, RESULTS_DIR, results)

    return name



def main():

    #Корневая папка проекта
    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    # Папка с профилями
    Processed_DIR = PROJECT_ROOT / "data" / "processed"
    RESULTS_DIR = Path("data/xfoil_results")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Путь к папке c результатами расчётов: {RESULTS_DIR}")
    print(f"Путь к папке обработанными координатами: {Processed_DIR}")

    clear_folder(RESULTS_DIR)

    dp = flow_parameters(
        Re=[100000, 5000000],
        alpha=[-5, 10],
        n_re=54,
        n_alpha=30,
        method=1
    )

    files = list(Processed_DIR.rglob("*.dat"))

    if not files:
        print("Профили не найдены")
        return

    # Количество процессов и случаев на профиль
    workers = min(12, len(files))
    cases = sum(len(alphas) for Re, alphas in dp)

    # Общая очередь сообщений
    with Manager() as manager:

        progress_queue = manager.Queue()

        # Пул рабочих процессов
        with ProcessPoolExecutor(max_workers=workers) as executor:

            futures = {}

            # Отправка всех профилей на расчёт
            for job_id, file_path in enumerate(files):

                future = executor.submit(
                    calculate_profile,
                    file_path,
                    dp,
                    progress_queue,
                    job_id
                )

                futures[job_id] = future

                # Сигнал о завершении задачи
                future.add_done_callback(
                    lambda _, i=job_id: progress_queue.put(("done", i))
                )

            # Общий прогресс-бар
            total_bar = tqdm(
                total=len(files),
                desc="Профили",
                position=0
            )

            # Прогресс-бары рабочих процессов
            bars = {}
            active_jobs = {}
            job_to_pid = {}
            timeouts = {}
            pid_to_position = {}

            completed = 0
            errors = 0

            try:
                while completed < len(files):

                    # Получаем следующее сообщение
                    event = progress_queue.get()

                    kind = event[0]
                    job_id = event[1]

                    # Начало обработки профиля
                    if kind == "start":

                        pid, name = event[2], event[3]
                        job_to_pid[job_id] = pid
                        active_jobs[pid] = job_id

                        if pid not in bars:

                            position = len(bars) + 1
                            pid_to_position[pid] = position
                            bars[pid] = tqdm(
                                total=cases,
                                position=position,
                                leave=False
                            )

                        else:
                            bars[pid].reset(total=cases)

                        bars[pid].set_description_str(
                            f"П{pid_to_position[pid]}: {name[:20]}"
                        )

                    # Завершился пакет расчётов
                    elif kind == "progress":

                        count = event[2]
                        pid = job_to_pid[job_id]

                        bars[pid].update(count)

                    # Завершилась обработка профиля
                    elif kind == "done":

                        future = futures[job_id]
                        name = files[job_id].stem

                        try:
                            future.result()

                        except Exception as error:
                            errors += 1
                            tqdm.write(f"Ошибка {name}: {error}")

                        completed += 1
                        total_bar.update(1)

                        # Отмечаем освободившийся процесс
                        pid = job_to_pid.get(job_id)

                        if pid is not None:
                            if active_jobs[pid] == job_id:
                                bars[pid].set_description_str(
                                    f"Готово: {name[:20]}"
                                )

            finally:

                for bar in bars.values():
                    bar.close()

                total_bar.close()

    print(f"Обработано профилей: {completed}")
    print(f"Ошибок обработки: {errors}")


if __name__ == "__main__":
    main()







