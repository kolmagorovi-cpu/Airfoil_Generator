"""Полносвязная нейросеть для предсказания аэродинамических коэффициентов."""

from collections.abc import Callable, Sequence

from torch import Tensor, nn


class AirfoilNet(nn.Module):
    """MLP: 18 параметров CST, Re, alpha → CL, CD, CM.

    Входы и цели нормализуются снаружи, как в AirfoilDataset.
    Выход модели также нормализован; для физических значений нужно
    применить normalization.inverse_targets со статистиками обучения.

    hidden_sizes задаёт число нейронов в каждом скрытом слое.
    activation — фабрика, создающая отдельную активацию для каждого слоя:
    например, nn.ReLU, nn.Tanh или lambda: nn.LeakyReLU(0.1).

    Пример: AirfoilNet(hidden_sizes=(256, 128), activation=nn.SiLU).
    """

    def __init__(
        self,
        hidden_sizes: Sequence[int] = (128, 128, 64),
        activation: Callable[[], nn.Module] = nn.ReLU,
    ) -> None:
        super().__init__()
        if any(size <= 0 for size in hidden_sizes):
            raise ValueError("Число нейронов в скрытом слое должно быть положительным")

        layers: list[nn.Module] = []
        in_features = 20
        # Каждый скрытый слой: линейное преобразование, затем нелинейная активация.
        for size in hidden_sizes:
            layers.append(nn.Linear(in_features, size))
            layers.append(activation())
            in_features = size

        # Линейный выход допускает отрицательные нормализованные значения.
        layers.append(nn.Linear(in_features, 3))
        # Sequential вызывает слои по порядку, передавая результат следующему.
        self.network = nn.Sequential(*layers)

    def forward(self, X: Tensor) -> Tensor:
        """Преобразовать пакет формы (batch_size, 20) в (batch_size, 3)."""
        return self.network(X)
