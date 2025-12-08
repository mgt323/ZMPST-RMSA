import numpy as np
from src.model import get_slots_needed


def find_first_fit_spectrum(path_links, slots_needed):
    """
    Szuka pierwszego dostępnego ciągłego bloku slotów we wszystkich łączach ścieżki.
    Zwraca indeks startowy lub -1, jeśli nie znaleziono.
    """
    num_slots = 320

    # Tworzymy maskę dostępności dla całej ścieżki
    # 1 = wolne, 0 = zajęte
    # Startujemy od samych jedynek
    path_availability = np.ones(num_slots, dtype=int)

    for link in path_links:
        # Link.slots: 0=wolne, >0=zajęte.
        # Chcemy 1 tam gdzie Link.slots == 0
        link_free_mask = (link.slots == 0).astype(int)
        path_availability &= link_free_mask

    # Szukanie ciągu jedynek o długości slots_needed w path_availability
    # Używamy konwolucji do szybkiego znalezienia ciągu
    if slots_needed > num_slots:
        return -1

    # Kernel to same jedynki o długości wymaganego bloku
    kernel = np.ones(slots_needed, dtype=int)

    # Splot (convolution): wynik będzie równy slots_needed tam, gdzie jest ciąg jedynek
    convolved = np.convolve(path_availability, kernel, mode='valid')

    # Szukamy indeksów, gdzie wartość splotu == slots_needed
    candidates = np.where(convolved == slots_needed)[0]

    if len(candidates) > 0:
        return candidates[0]  # First Fit - bierzemy pierwszy wynik

    return -1


def run_first_fit(request, network_graph, k_paths_dict):
    """
    Próbuje obsłużyć żądanie algorytmem First Fit (Single Shortest Path).
    :return: True jeśli się udało, False jeśli odrzucono.
    """
    # 1. Pobierz najkrótszą ścieżkę (k=1)
    paths = k_paths_dict.get((request.start, request.end))
    if not paths:
        return False  # Brak fizycznej ścieżki

    shortest_path_nodes = paths[0]  # Pierwsza ścieżka to najkrótsza

    # 2. Pobierz obiekty łączy dla tej ścieżki
    path_links = []
    total_distance = 0.0

    for i in range(len(shortest_path_nodes) - 1):
        u, v = shortest_path_nodes[i], shortest_path_nodes[i + 1]
        edge_data = network_graph[u][v]
        link_obj = edge_data['link']
        path_links.append(link_obj)
        total_distance += link_obj.length

    # 3. Dobierz modulację i liczbę slotów
    slots_needed = get_slots_needed(total_distance, request.bitrate)

    # Jeśli ścieżka jest za długa nawet na BPSK (nieskończoność slotów) -> Odrzuć
    if slots_needed > 320:
        return False

    # 4. Znajdź widmo (Spectrum Allocation)
    start_slot = find_first_fit_spectrum(path_links, slots_needed)

    if start_slot != -1:
        # SUKCES - Alokacja zasobów
        end_slot = start_slot + slots_needed
        for link in path_links:
            link.allocate(request.id, start_slot, end_slot)
        return True

    # Porażka - brak zasobów widmowych na najkrótszej ścieżce
    return False