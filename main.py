import os
import copy
import numpy as np
import networkx as nx
from src.topology_loader import load_euro28_topology, pre_calculate_k_shortest_paths
from src.model import Request, get_slots_needed, Link
from src.algorithms import run_first_fit, find_first_fit_spectrum
from src.predictor import TrafficPredictor, extract_link_features

# --- KONFIGURACJA SYMULACJI ---
SIMULATION_FOLDER = os.path.join('data', 'traffic', '70000_1')  # Wybierz folder testowy
KNN_MODEL_PATH = os.path.join('data', 'knn_model.pkl')
OUTPUT_FILE = os.path.join('results', 'simulation_results.csv')

# Parametry algorytmu proponowanego
PREDICTION_ALPHA = 0.5  # Waga predykcji (0 = tylko stan obecny, 1 = tylko przyszłość)
K_PATHS = 5  # Ile ścieżek sprawdzamy


class NetworkManager:
    """Klasa pomocnicza do zarządzania stanem całej sieci."""

    def __init__(self, topology_graph):
        self.G = copy.deepcopy(topology_graph)
        self.stats_total = 0
        self.stats_rejected = 0

    def release_expired(self, current_time):
        """Zwalnia zasoby we wszystkich łączach, używając wbudowanej metody."""
        for u, v, data in self.G.edges(data=True):
            # Teraz korzystamy z nowej metody w src/model.py
            data['link'].cleanup_expired(current_time)


def load_requests(folder, t):
    """Wczytuje żądania (Ta sama logika co w train_model)."""
    file_path = os.path.join(folder, f"{t}.txt")
    reqs = []
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            for i, line in enumerate(f):
                parts = line.strip().split()
                if len(parts) >= 4:
                    try:
                        r = Request(int(f"{t}{i}"), parts[0], parts[1], float(parts[2]), int(parts[3]))
                        reqs.append(r)
                    except ValueError:
                        pass
    return reqs


# --- ALGORYTM PROPONOWANY (Smart / Predictive RMSA) ---

def run_smart_algorithm(request, manager, k_paths_dict, predictor, current_time):
    """
    Ulepszona wersja: Sortuje kandydatów wg kosztu i sprawdza kolejno.
    """
    paths = k_paths_dict.get((request.start, request.end))
    if not paths:
        return False

    candidates = []

    # 1. Ocena wszystkich kandydatów (k ścieżek)
    for path_nodes in paths[:K_PATHS]:

        # A. Konwersja węzłów na obiekty łączy
        path_links = []
        path_len = 0
        valid_path = True

        try:
            for i in range(len(path_nodes) - 1):
                u, v = path_nodes[i], path_nodes[i + 1]
                link = manager.G[u][v]['link']
                path_links.append(link)
                path_len += link.length
        except KeyError:
            continue  # Błąd spójności grafu, pomiń ścieżkę

        # B. Sprawdź wymogi modulacji
        slots_needed = get_slots_needed(path_len, request.bitrate)
        if slots_needed > 320:
            continue

            # C. SZYBKI CHECK: Czy ścieżka FIZYCZNIE ma teraz miejsce?
        # To kluczowa optymalizacja. Jeśli nie ma miejsca teraz, nie ma sensu liczyć kosztu ML.
        # Sprawdzamy, czy istnieje ciągły blok slotów (nie rezerwujemy, tylko pytamy).
        if find_first_fit_spectrum(path_links, slots_needed) == -1:
            continue  # Ta ścieżka jest fizycznie niedostępna, pomiń ją

        # D. Oblicz KOSZT ŚCIEŻKI (Score)
        path_cost = 0
        for link in path_links:
            # Stan obecny
            busy = np.count_nonzero(link.slots)
            current_load = busy / 320.0

            # Funkcja kosztu (zabezpieczenie przed dzieleniem przez 0)
            # Im bliżej 100%, tym koszt rośnie wykładniczo
            if current_load >= 1.0:
                current_cost = 1000.0  # Kara max
            else:
                current_cost = 1.0 / (1.0 - current_load + 1e-4)

            # Predykcja
            if predictor and predictor.is_trained:
                features = [current_time / 1000.0, current_load, 0.0]
                predicted_load = predictor.predict(features)
                # Ograniczamy predykcję do 0.99, żeby nie wywalić math error
                pred_val = min(predicted_load, 0.99)
                pred_val = max(pred_val, 0.0)  # Nie może być ujemna
                pred_cost = 1.0 / (1.0 - pred_val + 1e-4)
            else:
                pred_cost = current_cost

            # Ważona suma
            link_score = (1 - PREDICTION_ALPHA) * current_cost + PREDICTION_ALPHA * pred_cost
            path_cost += link_score

        # E. Całkowity wynik kandydata
        # Mnożymy przez slots_needed, żeby promować krótsze trasy (lepsza modulacja)
        final_score = path_cost * slots_needed

        # Dodajemy do listy kandydatów: (KOSZT, LISTA_ŁĄCZY, WYMAGANE_SLOTY)
        candidates.append((final_score, path_links, slots_needed))

    # 2. Sortowanie kandydatów (od najmniejszego kosztu)
    # Wybieramy "najmądrzejszą" trasę, ale jeśli jest zajęta, bierzemy kolejną "mądrą".
    candidates.sort(key=lambda x: x[0])

    # 3. Próba alokacji (kolejno)
    for score, best_path_links, slots_required in candidates:
        start_slot = find_first_fit_spectrum(best_path_links, slots_required)

        if start_slot != -1:
            # SUKCES
            expiry_time = current_time + request.duration
            end_slot = start_slot + slots_required
            for link in best_path_links:
                link.allocate(request.id, start_slot, end_slot, expiry_time)
            return True

    # Jeśli pętla się skończyła, żaden kandydat nie pasuje
    return False

# --- GŁÓWNA PĘTLA ---

def main():
    print("--- Start Symulacji Optycznej Euro28 ---")

    # 1. Ładowanie zasobów
    print("Ładowanie topologii...")
    base_topology = load_euro28_topology()
    k_paths = pre_calculate_k_shortest_paths(base_topology, k=K_PATHS)

    print("Ładowanie modelu predykcyjnego...")
    try:
        predictor = TrafficPredictor.load(KNN_MODEL_PATH)
        print("Model załadowany.")
    except Exception:
        print("Ostrzeżenie: Brak modelu ML. Algorytm Smart zadziała jak Least Congested.")
        predictor = None

    # 2. Inicjalizacja dwóch środowisk (Reference vs Proposed)
    net_ff = NetworkManager(base_topology)  # Dla First Fit
    net_smart = NetworkManager(base_topology)  # Dla Proposed Algo

    print(f"Rozpoczynanie pętli czasu (1-1000) dla folderu: {SIMULATION_FOLDER}")

    for t in range(1, 1001):
        if t % 100 == 0:
            print(f"Iteracja {t}...")

        # A. Zwolnij zasoby (w obu sieciach niezależnie)
        net_ff.release_expired(t)
        net_smart.release_expired(t)

        # B. Pobierz nowe żądania
        requests = load_requests(SIMULATION_FOLDER, t)

        # C. Obsłuż żądania w obu sieciach
        for req in requests:
            # --- Symulacja 1: Referencja (First Fit) ---
            net_ff.stats_total += 1
            # First fit używa K=1 (tylko najkrótsza)
            # Musimy zmodyfikować wywołanie run_first_fit w algorithms.py
            # by przyjmowało expiry_time, albo zrobimy to "ręcznie" tutaj dla spójności

            # Logika First Fit inline dla pewności obsługi expiry:
            path_ff = k_paths.get((req.start, req.end))
            success_ff = False
            if path_ff:
                # Bierzemy najkrótszą [0]
                nodes = path_ff[0]
                links_ff = [net_ff.G[nodes[i]][nodes[i + 1]]['link'] for i in range(len(nodes) - 1)]
                dist = sum(l.length for l in links_ff)
                slots = get_slots_needed(dist, req.bitrate)

                if slots <= 320:
                    idx = find_first_fit_spectrum(links_ff, slots)
                    if idx != -1:
                        expiry = t + req.duration
                        for l in links_ff: l.allocate(req.id, idx, idx + slots, expiry)
                        success_ff = True

            if not success_ff:
                net_ff.stats_rejected += 1

            # --- Symulacja 2: Proposed (Smart) ---
            net_smart.stats_total += 1
            success_smart = run_smart_algorithm(req, net_smart, k_paths, predictor, t)
            if not success_smart:
                net_smart.stats_rejected += 1

    # 3. Raport końcowy
    bp_ff = (net_ff.stats_rejected / net_ff.stats_total) * 100 if net_ff.stats_total > 0 else 0
    bp_smart = (net_smart.stats_rejected / net_smart.stats_total) * 100 if net_smart.stats_total > 0 else 0

    print("\n--- WYNIKI SYMULACJI ---")
    print(f"Scenariusz: {SIMULATION_FOLDER}")
    print(f"Łącznie żądań: {net_ff.stats_total}")
    print("-" * 30)
    print(f"Referencja (First Fit):")
    print(f"  Odrzucone: {net_ff.stats_rejected}")
    print(f"  Blocking Probability: {bp_ff:.4f}%")
    print("-" * 30)
    print(f"Proponowany (Smart + Predykcja):")
    print(f"  Odrzucone: {net_smart.stats_rejected}")
    print(f"  Blocking Probability: {bp_smart:.4f}%")
    print("-" * 30)

    delta = bp_ff - bp_smart
    print(f"Poprawa: {delta:.4f} punktów procentowych")

    # Zapis do pliku
    if not os.path.exists('results'): os.makedirs('results')
    with open(OUTPUT_FILE, 'w') as f:
        f.write("Method,Total,Rejected,BlockingProbability\n")
        f.write(f"FirstFit,{net_ff.stats_total},{net_ff.stats_rejected},{bp_ff}\n")
        f.write(f"SmartPredictive,{net_smart.stats_total},{net_smart.stats_rejected},{bp_smart}\n")


if __name__ == "__main__":
    main()