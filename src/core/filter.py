import numpy as np
import scipy as sp
import shapely
import pandas as pd
import matplotlib as plt

from pathlib import Path

#Корневая папка проекта
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Папка с профилями
RAW_DIR = PROJECT_ROOT / "data" / "raw"
Rejected_DIR = PROJECT_ROOT / "data" / "rejected"
print(f"Путь к папке с данными: {RAW_DIR}")
print(f"Путь к папке с обработанными координатами: {Rejected_DIR}")

def reader(RAW_DIR, Rejected_DIR):
    #Поиск файлов профилей
    files = list(RAW_DIR.rglob("*.dat"))
    print(f"Найдено файлов: {len(files)}")
    for file_path in files:
        name = file_path.stem
        print(f"Открыт профиль {name}")
        with file_path.open("r", encoding="utf-8-sig") as f:
            lines = f.readlines()
            coordinates = []
            for line in lines:
                if len(line.split()) != 2:
                    continue
                try:
                    coordinates.append([float(x) for x in line.split()])
                except (ValueError, TypeError):
                    continue
            #print(f"Координаты: {coordinates}")
            coordinates = np.array(coordinates)
            x_min = coordinates[:, 0].min()
            x_max = coordinates[:, 0].max()
            chord = x_max - x_min
            coordinates[:, 0] = (coordinates[:, 0] - x_min) / chord
            coordinates[:, 1] = coordinates[:, 1] / chord
            if coordinates[0][0] != 1:
                coordinates = Lednicer2Selig(coordinates)
            if validator(coordinates) == True:
                print(f"Проверка пройдена")
                np.savetxt(Rejected_DIR/file_path.name, 
                            coordinates, 
                            fmt="%.6f")



def Lednicer2Selig(Lednicer):
    x = Lednicer[:, 0]
    i = np.where(np.isclose(x, 1.0))[0][0]
    upper = Lednicer[:i+1]; upper = upper[::-1]
    lower = Lednicer[i+2:]
    Selig = np.vstack((upper, lower))
    return Selig

def validator(coordinates):
    
    if not isinstance(coordinates, np.ndarray): return False
    if coordinates.ndim != 2 or coordinates.shape[1] !=2: return False
    if len(coordinates) <3: return False
    if np.isclose(coordinates[0, 0], 1.0) and np.isclose(coordinates[-1, 0], 1.0):
        return True
    else:
        return False
    return True



def main():
    reader(RAW_DIR, Rejected_DIR)

if __name__ == "__main__":
    main()