import os
import numpy as np
from src.topology_loader import load_euro28_topology, pre_calculate_k_shortest_paths
from src.predictor import TrafficPredictor
from src.algorithms import run_first_fit, find_first_fit_spectrum
from src.model import Request, get_slots_needed

# KONFIGURACJA
TRAIN_DATA_FOLDER = os.path.join('data', 'traffic', '70000_0')
MODEL_OUTPUT_PATH = os.path.join('data', 'knn_model.pkl')
HORIZON = 10


def load_requests_for_iteration(folder_path, iteration_time):
    """
    Wczytuje żądania: SRC DST BITRATE DURATION
    """
    reqs = []
    file_path = os.path.join(folder_path, f"{iteration_time}.txt")

    if not os.path.exists(file_path):
        return []

    with open(file_path, 'r') as f:
        for line_idx, line in enumerate(f):
            parts = line.strip().split()
            if len(parts) >= 4:
                try:
                    # Parsowanie: indeks 0 i 1 to ID węzłów (0-27)
                    src_node = parts[0]
                    dst_node = parts[1]
                    bitrate = float(parts[2])
                    duration = int(parts[3])

                    # Unikalne ID żądania dla symulacji
                    req_id = int(f"{iteration_time}{line_idx}")

                    r = Request(req_id, src_node, dst_node, bitrate, duration)
                    r.arrival_time = iteration_time
                    reqs.append(r)
                except ValueError:
                    continue
    return reqs


def run_first_fit_training(request, G, k_paths_dict, current_time):
    """
    Uproszczona wersja First Fit dla skryptu treningowego.
    Bezpośrednio operuje na grafie G i ustawia expiry_time.
    """
    paths = k_paths_dict.get((request.start, request.end))
    if not paths: return False

    # Bierzemy tylko najkrótszą ścieżkę (indeks 0)
    path_nodes = paths[0]

    # Pobieramy obiekty Link
    path_links = []
    total_dist = 0
    for i in range(len(path_nodes) - 1):
        u, v = path_nodes[i], path_nodes[i + 1]
        link = G[u][v]['link']
        path_links.append(link)
        total_dist += link.length

    slots_needed = get_slots_needed(total_dist, request.bitrate)
    if slots_needed > 320: return False

    # Szukamy miejsca
    start_slot = find_first_fit_spectrum(path_links, slots_needed)

    if start_slot != -1:
        # Alokacja z czasem wygaśnięcia
        expiry = current_time + request.duration
        end_slot = start_slot + slots_needed
        for link in path_links:
            link.allocate(request.id, start_slot, end_slot, expiry)
        return True

    return False


def train_predictor():
    print(f"--- Start treningu na danych z: {TRAIN_DATA_FOLDER} ---")

    G = load_euro28_topology()
    # K=1 wystarczy, żeby "zapchać" sieć i wygenerować wzorce ruchu
    k_paths = pre_calculate_k_shortest_paths(G, k=1)

    history_loads = []
    X = []
    y = []

    print("Symulacja przebiegu ruchu (0-1000)...")
    for t in range(1, 1001):
        # 1. ZWOLNIJ ZASOBY (Kluczowa poprawka implementacji)
        # Iterujemy po wszystkich łączach i czyścimy stare żądania
        for u, v, data in G.edges(data=True):
            data['link'].cleanup_expired(t)

        # 2. DODAJ NOWE ŻĄDANIA
        new_requests = load_requests_for_iteration(TRAIN_DATA_FOLDER, t)
        for req in new_requests:
            # Używamy First Fit jako generatora "naturalnego" ruchu w sieci
            run_first_fit_training(req, G, k_paths, t)

        # 3. ZAPISZ STAN SIECI (Snapshot)
        current_loads = {}
        for u, v, data in G.edges(data=True):
            link = data['link']
            busy_slots = np.count_nonzero(link.slots)
            # Normalizacja do 0-1
            load = busy_slots / 320.0
            current_loads[(u, v)] = load

        history_loads.append(current_loads)

        # 4. GENERUJ DANE DO ML
        # Patrzymy wstecz: Jaki był stan w (t - HORIZON) i jaki jest TERAZ (t)
        if len(history_loads) > HORIZON:
            past_idx = len(history_loads) - 1 - HORIZON
            past_loads = history_loads[past_idx]
            past_time = t - HORIZON

            for edge_key, current_load_val in current_loads.items():
                past_load_val = past_loads[edge_key]

                # Cechy muszą być identyczne jak te używane potem w main.py!
                # [znormalizowany_czas, obciążenie_wtedy, trend(0)]
                features = [past_time / 1000.0, past_load_val, 0.0]

                X.append(features)
                y.append(current_load_val)

        if t % 100 == 0:
            print(f"Iteracja {t}, zebrano {len(X)} próbek...")

    # 5. TRENING
    if len(X) > 0:
        print(f"Trenowanie modelu na {len(X)} próbkach...")
        predictor = TrafficPredictor(n_neighbors=5, horizon=HORIZON)
        predictor.train(X, y)
        predictor.save(MODEL_OUTPUT_PATH)
    else:
        print("Błąd: Nie zebrano danych. Sprawdź czy pliki z żądaniami istnieją.")


if __name__ == "__main__":
    train_predictor()