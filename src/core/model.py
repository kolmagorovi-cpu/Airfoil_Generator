from torch import Tensor, nn  # Тип тензора и компоненты нейронных сетей
import torch  # Создание тестовых тензоров и вычисления
import json  # Чтение конфигурации JSON
from pathlib import Path  # Работа с путями к файлам

ACTIVATIONS = {
    "relu": nn.ReLU,             # Rectified Linear Unit
    "leaky_relu": nn.LeakyReLU,  # ReLU с ненулевым наклоном для отрицательных значений
    "silu": nn.SiLU,             # Sigmoid Linear Unit
    "gelu": nn.GELU,             # Gaussian Error Linear Unit
    "tanh": nn.Tanh,             # Гиперболический тангенс
}





class AirfoilNet(nn.Module):
    """Конфигурируемая полносвязная нейронная сеть."""

    def __init__(self, config: dict) -> None:
        super().__init__()  # Инициализируем базовый класс PyTorch
        self.input_size = config["input_size"]  # Количество входных признаков
        self.output_size = config["output_size"]  # Количество выходных параметров
        self.hidden_layers = config["hidden_layers"]  # Список конфигураций скрытых слоёв
        if type(self.input_size) is not int or self.input_size <= 0:
            raise ValueError("input_size должен быть положительным целым числом")
        if type(self.output_size) is not int or self.output_size <= 0:
            raise ValueError("output_size должен быть положительным целым числом")
        if not isinstance(self.hidden_layers, list):
            raise TypeError("hidden_layers должен быть списком")

        layers = []  # Список модулей нейросети
        in_features = self.input_size  # Количество входных признаков первого слоя
        for layer_config in self.hidden_layers:  # Перебираем настройки скрытых слоёв
            neurons = layer_config["neurons"]  # Количество нейронов текущего слоя

            if type(neurons) is not int or neurons <= 0:  # Проверяем количество нейронов
                raise ValueError("Количество нейронов должно быть положительным целым числом")

            layers.append(nn.Linear(in_features, neurons))  # Создаём линейный слой
            normalization_name = layer_config.get("normalization", None)  # Получаем метод нормализации слоя
            if normalization_name == "layernorm":  # Проверяем, включён ли LayerNorm
                layers.append(nn.LayerNorm(neurons))  # Добавляем нормализацию текущего слоя
            elif normalization_name is not None:  # Проверяем неизвестные настройки
                raise ValueError(f"Неизвестный метод нормализации: {normalization_name}")
            activation_name = layer_config.get("activation", "relu")  # Получаем название активации из конфигурации

            if activation_name not in ACTIVATIONS:  # Проверяем наличие такой функции в словаре
                raise ValueError(f"Неизвестная функция активации: {activation_name}")

            activation_class = ACTIVATIONS[activation_name]  # Получаем класс функции активации
            layers.append(activation_class())  # Создаём экземпляр и добавляем его в список слоёв

            dropout = layer_config.get("dropout", 0.0)  # Получаем вероятность Dropout
            if type(dropout) not in (int, float) or not 0 <= dropout < 1:
                raise ValueError("dropout должен находиться в диапазоне [0, 1)")
            if dropout > 0:  # Проверяем, включён ли Dropout
                layers.append(nn.Dropout(p=dropout))  # Добавляем Dropout с заданной вероятностью

            in_features = neurons  # Обновляем размерность для следующего слоя

        layers.append(nn.Linear(in_features, self.output_size))  # Создаём выходной слой
        self.network = nn.Sequential(*layers)  # Объединяем слои в последовательную модель
        
    def forward(self, x: Tensor) -> Tensor:
        return self.network(x)  # Пропускаем входные данные через все слои сети

def main():
    ROOT_DIR = Path(__file__).resolve().parents[2]  # Корневая папка проекта
    CONFIG_PATH = ROOT_DIR /"ML"/ "configs" / "model.json"  # Путь к конфигурации
    with CONFIG_PATH.open("r", encoding="utf-8") as file:  # Открываем конфигурацию
        config = json.load(file)  # Преобразуем JSON в словарь Python
    model = AirfoilNet(config)  # Создаём модель по конфигурации
    print(model)  # Выводим полученную архитектуру

    x = torch.randn(4, model.input_size)  # Создаём 4 тестовых наблюдения
    y = model(x)  # Передаём данные через нейросеть

    assert y.shape == (4, model.output_size)  # Проверяем размерность выхода
    print("Forward: OK")

    loss = y.square().mean()  # Создаём тестовую скалярную функцию потерь
    loss.backward()  # Вычисляем градиенты параметров сети

    assert all(p.grad is not None for p in model.parameters())  # Проверяем наличие градиентов
    print("Backward: OK")

if __name__ == "__main__":  # Проверяем, запущен ли файл непосредственно
    main()  # Выполняем тестирование