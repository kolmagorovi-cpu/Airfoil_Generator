import numpy as np
import scipy as sp
from shapely.geometry import LineString
import pandas as pd
import matplotlib as plt

from pathlib import Path

#Корневая папка проекта
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Папка с профилями
RAW_DIR = PROJECT_ROOT / "data" / "raw"
Rejected_DIR = PROJECT_ROOT / "data" / "rejected"
Processed_DIR = PROJECT_ROOT / "data" / "processed"
print(f"Путь к папке с данными: {RAW_DIR}")
print(f"Путь к папке с отклонёнными координатами: {Rejected_DIR}")
print(f"Путь к папке обработанными координатами: {Processed_DIR}")

def shift_x(coordinates):
    x_min = np.min(coordinates[:, 0])
    coordinates[:, 0] -= x_min
    return coordinates

def reader(file_path):
    with file_path.open("r", encoding="utf-8-sig") as f:
        lines = f.readlines()
    coordinates = np.array(find_coordinates(lines))
    return coordinates

def find_coordinates(lines):
    indices = []
    coordinates = []
    for i, line in enumerate(lines):
        values = line.split()
        if len(values) != 2:
            continue
        try:
            x, y = map(float, values)
                        # Проверяем, не является ли строка заголовком Lednicer
            if  x > 2 or y > 2:
                continue  # Пропускаем предполагаемое количество точек
            indices.append(i)
            coordinates.append([x,y])
        except ValueError:
            continue
    return coordinates
   
def scaling_coordinates(coordinates):
    coordinates = coordinates / np.max(coordinates[:, 0])
    return coordinates

def Lednicer2Selig(Lednicer):
    if Lednicer[0][0] == 1:
        return Lednicer
    x = Lednicer[:, 0]
    i = np.where(np.isclose(x, 1.0))[0][0]
    upper = Lednicer[:i+1]; upper = upper[::-1]
    lower = Lednicer[i+2:]
    Selig = np.vstack((upper, lower))
    return Selig

def validator(coordinates):
    
    if not isinstance(coordinates, np.ndarray): 
        return False
    if coordinates.ndim != 2 or coordinates.shape[1] !=2: 
        return False
    if len(coordinates) <4: 
        return False
    if not LineString(coordinates).is_simple:
        return False
    if np.isclose(coordinates[0, 0], 1.0, rtol=0.05) and np.isclose(coordinates[-1, 0], 1.0, rtol=0.05):
        return True
    else:
        return False

def clear_folder(folder):
    for file in folder.iterdir():
        if file.is_file():
            file.unlink()

def check_orientation(coordinates):
    x = coordinates[:, 0]
    y = coordinates[:, 1]

    area = 0.5 * np.sum(
        x * np.roll(y, -1) - np.roll(x, -1) * y
    )
    if area < 0:
            coordinates = coordinates[::-1]
    return coordinates

def saving(coordinates, valid, file_path):
    coordinates = check_orientation(coordinates)
    if valid == True:
        print(f"Запись профиля {file_path.name} корректна")
        np.savetxt(Processed_DIR/file_path.name, 
                                    coordinates, 
                                    fmt="%.6f")
    else:
        print(f"Запись профиля {file_path.name} не корректна")
        np.savetxt(Rejected_DIR/file_path.name, 
                                    coordinates, 
                                    fmt="%.6f")

def remove_duplicate_x(coordinates):
    result = [coordinates[0]]  # Сохраняем первую точку
    for point in coordinates[1:]:  # Перебираем остальные точки
        if point[0] == result[-1][0]:
            continue  # Пропускаем точку с повторяющимся X
        result.append(point)  # Добавляем точку

    return np.array(result)

def main():
    clear_folder(Rejected_DIR)
    clear_folder(Processed_DIR)
    #Поиск файлов профилей
    files = list(RAW_DIR.rglob("*.dat"))
    print(f"Найдено файлов: {len(files)}")
    for file_path in files:
        name = file_path.stem
        print(f"Открыт профиль {name}")
        coordinates = reader(file_path)
        coordinates = np.round(coordinates, 6)
        coordinates = shift_x(coordinates)
        if np.linalg.norm(coordinates[0] - coordinates[-1]) < 1e-4:
            coordinates[-1] = coordinates[0]
        coordinates = scaling_coordinates(coordinates)
        coordinates = Lednicer2Selig(coordinates)
        coordinates = remove_duplicate_x(coordinates)
        saving(coordinates, validator(coordinates), file_path)
if __name__ == "__main__":
    main()