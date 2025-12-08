import numpy as np
import math

NUM_SLOTS = 320
MAX_SLOTS_PER_MODULATION = {
    # Max odległość (km): Max bitrate/3 sloty (Gbps)
    600: 200,   # 32QAM
    1200: 150,  # 16QAM
    3500: 100,  # QPSK
    6300: 50    # BPSK
}


# Funckja pomocnicza do określania modulacji
def get_slots_needed(distance: float, bitrate: float) -> int:
    """
    Oblicza minimalną liczbę slotów wymaganą do obsługi żądania
    na danej odległości, z uwzględnieniem adaptacyjnej modulacji.
    """
    selected_capacity = 0

    # Sortowanie po odległości malejąco i wybór najlepszej możliwej modulacji
    sorted_options = sorted(MAX_SLOTS_PER_MODULATION.items(), key=lambda item: item[0], reverse=True)

    for max_dist, cap in sorted_options:
        if distance <= max_dist:
            selected_capacity = cap
            break

    if selected_capacity == 0:
        # Odległość przekracza zasięg BPSK, co zgodnie z założeniami powinno prowadzić do odrzucenia
        return float('inf')

        # Wymagane 3-slotowe bloki * 3 sloty/blok
    slots_needed = math.ceil(bitrate / selected_capacity) * 3
    return int(slots_needed)


class Link:
    def __init__(self, source: str, target: str, length: float):
        self.source = source
        self.target = target
        self.length = length
        # Tablica int: 0 = wolny, ID_żądania = zajęty
        self.slots = np.zeros(NUM_SLOTS, dtype=int)
        # Słownik: {req_id: (start_slot, end_slot, expiry_time)}
        self.active_requests = {}

    def is_free(self, start_slot: int, end_slot: int) -> bool:
        """Sprawdza dostępność slotów."""
        # Wystarczy sprawdzić czy suma w tym zakresie wynosi 0 (dla numpy array int)
        return np.all(self.slots[start_slot:end_slot] == 0)

    def allocate(self, req_id: int, start_slot: int, end_slot: int, expiry_time: int):
        """
        Rezerwuje sloty.
        NOWOŚĆ: Przyjmuje expiry_time i zapisuje go w active_requests.
        """
        self.slots[start_slot:end_slot] = req_id
        self.active_requests[req_id] = (start_slot, end_slot, expiry_time)

    def release(self, req_id: int):
        """Zwalnia zasoby zajmowane przez żądanie."""
        if req_id in self.active_requests:
            start, end, _ = self.active_requests[req_id]
            # Zerujemy sloty
            self.slots[start:end] = 0
            # Usuwamy z rejestru
            del self.active_requests[req_id]

    def cleanup_expired(self, current_time: int):
        """
        Metoda pomocnicza: Zwalnia wszystkie żądania, które wygasły do chwili current_time.
        """
        # Musimy stworzyć listę ID do usunięcia, bo nie można modyfikować słownika podczas iteracji
        ids_to_remove = []
        for req_id, (start, end, expiry) in self.active_requests.items():
            if expiry <= current_time:
                ids_to_remove.append(req_id)

        for req_id in ids_to_remove:
            self.release(req_id)


class Request:
    """Reprezentuje żądanie ruchu."""

    def __init__(self, req_id: int, start_node: str, end_node: str, bitrate: float, duration: int):
        self.id = req_id
        self.start = start_node
        self.end = end_node
        self.bitrate = bitrate
        self.duration = duration
        self.arrival_time = -1  # Będzie ustawione w trakcie symulacji
        self.slots_required = 0  # Będzie obliczone
