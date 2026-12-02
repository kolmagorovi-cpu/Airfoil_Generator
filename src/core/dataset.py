import zipfile
import json
from pathlib import Path
import numpy as np
import tqdm
from geometry import geometry_calculate

PROJECT_ROOT = Path(__file__).resolve().parents[2]
XFOIL_DATA_PATH = PROJECT_ROOT/ "data" / "xfoil_results.zip"
DATASET_DIR = PROJECT_ROOT/"ML"/"datasets"/"xfoil dataset"
Processed_DIR = PROJECT_ROOT / "data" / "processed"
CST_DIR = PROJECT_ROOT/"data"/"cst"


"""""
def open_file(file_path):
    if Path(file_path).suffix == ".zip":
        return xfoil_results_read(file_path)


def xfoil_results_read(file_path):
    return None

"""

def cst_read(file_path):
    with file_path.open("r", encoding="utf-8-sig") as f:
        lines = np.array(f.readlines(), dtype = float)
        upper_weights = lines[0:8]
        lower_weights = lines [8:16]
        leading_edge_weight = lines[16]
        TE_thickness = lines[17]
    return upper_weights, lower_weights, leading_edge_weight, TE_thickness 

def coordinates_read(file_path):
    with file_path.open("r", encoding="utf-8-sig") as f:
        values = np.loadtxt(f, dtype=float)
        x = values[:, 0]; y = values[:, 1]
        return x, y

def xfoil_result_read(archive, file_path): #открытие json последовательно
    with archive.open(file_path, "r") as f:
        data = json.load(f)
    return data

def dataset_create(name, coordinates, cst, geometry, xfoil_data):
    profile = {}

    profile["name"] = name

    profile["coordinates"] = {}
    profile["cst"] = {}


    x, y = coordinates
    profile["coordinates"]["x"] = x.tolist()
    profile["coordinates"]["y"] = y.tolist()

    uw, lw, lew, TEt = cst
    profile["cst"]["upper_weights"] = uw.tolist()
    profile["cst"]["lower_weights"] = lw.tolist()
    profile["cst"]["leading_edge_weight"] = lew.tolist()
    profile["cst"]["TE_thickness"] = TEt.tolist()

    profile["geometry"] = geometry
    profile["xfoil"] = xfoil_data

    return profile

def dataset_save(profile, dataset_archive):
    filename = profile["name"] + ".json"
    json_data = json.dumps(profile, allow_nan=False, separators=(",", ":"))
    dataset_archive.writestr(filename, json_data)

def validate_profile(coordinates, cst, xfoil_data):

    def valid_array(values, size=None):
        try:
            arr = np.asarray(values)
            return (
                arr.ndim == 1
                and arr.size > 0
                and (size is None or arr.size == size)
                and arr.dtype.kind in "iuf"
                and bool(np.all(np.isfinite(arr)))
            )
        except (ValueError, TypeError):
            return False

    def valid_number(value):
        return valid_array([value])

    # Проверка координат
    x, y = coordinates

    if not valid_array(x) or not valid_array(y):
        return False

    if len(x) != len(y) or len(x) < 3:
        return False

    # Проверка CST
    uw, lw, lew, TEt = cst

    if not valid_array(uw, 8):
        return False

    if not valid_array(lw, 8):
        return False

    if not valid_number(lew):
        return False

    if not valid_number(TEt) or TEt < 0:
        return False


    # Проверка наличия результатов XFOIL
    if not isinstance(xfoil_data, list) or not xfoil_data:
        return False

    bl_keys = (
        "s", "x", "y", "ue/vinf", "dstar",
        "theta", "cf", "H", "Cp", "Re_theta"
    )

    # Проверка расчётных режимов
    for result in xfoil_data:

        if not isinstance(result, dict):
            return False

        Re = result.get("Re")
        alpha = result.get("alpha")
        aero = result.get("aerodynamics")
        bl = result.get("boundary_layer")

        if not valid_number(Re) or Re <= 0:
            return False

        if not valid_number(alpha):
            return False

        if not valid_array(aero, 5):
            return False

        if aero[1] <= 0:
            return False

        if not isinstance(bl, dict):
            return False

        if not all(key in bl for key in bl_keys):
            return False

        if not all(valid_array(bl[key]) for key in bl_keys):
            return False

        if not all(len(bl[key]) == len(bl["s"])
                   for key in bl_keys):
            return False

    return True

def save_rejected_profiles(rejected_profiles):
    file_path = Path(__file__).resolve().parent / "rejected_profiles.txt"

    with file_path.open("w", encoding="utf-8") as f:
        for name in rejected_profiles:
            f.write(name + "\n")

def main():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(XFOIL_DATA_PATH, "r") as archive:
        xfoil_PathList = [f for f in archive.namelist() if Path(f).suffix == ".json"]
        with zipfile.ZipFile(DATASET_DIR / "dataset.zip", "w", compression=zipfile.ZIP_DEFLATED) as dataset_archive:
            rejected_profiles = []
            for file_path in tqdm.tqdm(xfoil_PathList, desc="Сборка датасета"):
                name = Path(file_path).stem

                try:
                    coordinates = coordinates_read(Processed_DIR / (name + ".dat"))
                    cst = cst_read(CST_DIR / (name + ".dat"))
                    xfoil_data = xfoil_result_read(archive, file_path)
                    if not validate_profile(coordinates, cst, xfoil_data):
                        rejected_profiles.append(name)
                        continue
                    geometry = geometry_calculate(coordinates[0], coordinates[1])
                    data = dataset_create(name, coordinates, cst, geometry, xfoil_data)


                except (OSError, ValueError, IndexError, zipfile.BadZipFile) as e:
                    rejected_profiles.append(name)
                    tqdm.tqdm.write(f"Профиль {name} отклонён: {e}")
                    continue  

                try:
                    dataset_save(data, dataset_archive)
                except (ValueError, TypeError, OSError) as e:
                    tqdm.tqdm.write(f"Ошибка сохранения профиля {name}: {e}")
                    continue
            save_rejected_profiles(rejected_profiles)        
            print(f"Всего профилей: {len(xfoil_PathList)}")
            print(f"Отклонено: {len(rejected_profiles)}")
            print(f"Сохранено: {len(xfoil_PathList) - len(rejected_profiles)}")
            
if __name__ == "__main__":
    main()