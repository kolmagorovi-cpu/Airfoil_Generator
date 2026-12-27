from pathlib import Path  # Работа с путями
import torch  # Загрузка весов и тензорные вычисления
from torch import Tensor  # Аннотация типов тензоров
from model import AirfoilNet  # Архитектура нейронной сети






def load_checkpoint(path: str | Path) -> dict:
    checkpoint = torch.load(
    path,
    map_location="cpu",  # Первоначальная загрузка в оперативную память
    weights_only=True  # Ограниченный режим десериализации
    )
    return checkpoint  # Возвращаем словарь контрольной точки

def load_model(checkpoint: dict, device) -> AirfoilNet:
    model = AirfoilNet(checkpoint["model_config"])
    model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True  # Требуем соответствия параметров архитектуре
    )
    model = model.to(device)  # Перенос параметров модели
    model.eval()  # Переключение в режим оценки

    return model  # Возвращаем восстановленную нейронную сеть

def predict(model: AirfoilNet, X: Tensor) -> Tensor:
    with torch.inference_mode():
        device = next(model.parameters()).device  # Устройство первого параметра сети
        X = X.to(device)  # Перенос входных данных на устройство модели
        prediction = model(X)  # Прямой проход без расчёта градиентов
    return prediction  # Возвращаем нормализованные предсказания