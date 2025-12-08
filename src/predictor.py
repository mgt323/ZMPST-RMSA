import numpy as np
import pickle
import os
from sklearn.neighbors import KNeighborsRegressor


class TrafficPredictor:
    def __init__(self, n_neighbors=5, horizon=10):
        """
        Inicjalizuje regresor kNN.
        :param n_neighbors: Liczba sąsiadów brana pod uwagę.
        :param horizon: Horyzont czasowy predykcji (o ile kroków w przyszłość pytamy).
        """
        self.model = KNeighborsRegressor(n_neighbors=n_neighbors)
        self.horizon = horizon
        self.is_trained = False

    def train(self, X_train, y_train):
        """
        Trenuje (w przypadku kNN: zapamiętuje) dane.
        :param X_train: Macierz cech [n_samples, n_features]
        :param y_train: Wektor celów [n_samples]
        """
        print(f"Trenowanie modelu kNN na {len(X_train)} próbkach...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        print("Model wytrenowany.")

    def predict(self, link_features):
        """
        Przewiduje obciążenie dla pojedynczego łącza.
        :param link_features: Lista/tablica cech [czas, obciążenie, trend]
        """
        if not self.is_trained:
            # Fallback: jeśli model nie jest wytrenowany, zwróć obecne obciążenie
            # (zakładamy brak zmian)
            return link_features[1]

            # Reshape, bo sklearn oczekuje macierzy 2D dla pojedynczej próbki
        features_array = np.array(link_features).reshape(1, -1)
        return self.model.predict(features_array)[0]

    def save(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"Model zapisano do {filepath}")

    @staticmethod
    def load(filepath):
        with open(filepath, 'rb') as f:
            return pickle.load(f)


# Funkcja pomocnicza do ekstrakcji cech z obiektu łącza
def extract_link_features(link_obj, current_time, max_time=1000):
    """
    Zamienia stan łącza na wektor cech dla modelu ML.
    """
    # Cecha 1: Znormalizowany czas
    norm_time = current_time / max_time

    # Cecha 2: Obecne obciążenie (liczba zajętych slotów / 320)
    busy_slots = np.count_nonzero(link_obj.slots)
    current_load = busy_slots / len(link_obj.slots)

    # Cecha 3: Trend (uproszczony - różnica względem poprzedniego kroku, jeśli przechowujemy historię)
    # Tutaj dla uproszczenia przyjmijmy 0, jeśli nie mamy historii w obiekcie Link
    # W pełnej implementacji Link musiałby pamiętać `last_load`
    trend = 0.0

    return [norm_time, current_load, trend]
