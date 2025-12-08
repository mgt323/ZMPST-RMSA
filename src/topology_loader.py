import networkx as nx
import os
import numpy as np
from src.model import Link

TOPOLOGY_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'topology', 'ff.net')
NODES_NAME_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'topology', 'nodes.txt')


def load_node_names():
    """Pomocnicza funkcja do wczytania nazw miast (jeśli plik istnieje)."""
    mapping = {}
    if os.path.exists(NODES_NAME_PATH):
        try:
            with open(NODES_NAME_PATH, 'r') as f:
                for i, line in enumerate(f):
                    name = line.strip()
                    if name:
                        mapping[str(i)] = name
        except Exception as e:
            print(f"Nie udało się wczytać nazw węzłów: {e}")
    return mapping


def load_euro28_topology() -> nx.DiGraph:
    """
    Wczytuje topologię Euro28 z formatu MACIERZY SĄSIEDZTWA (.net).
    Węzły są identyfikowane jako STRINGI indeksów: '0', '1', '2'...
    """
    G = nx.DiGraph()
    node_labels = load_node_names()

    try:
        with open(TOPOLOGY_FILE_PATH, 'r') as f:
            lines = f.readlines()

            # Pomijamy nagłówki (liczba węzłów, liczba łączy)
            # Szukamy, gdzie zaczyna się macierz (zazwyczaj od 3 linii)
            start_line = 0
            for i, line in enumerate(lines):
                # Szukamy pierwszej linii, która ma wiele kolumn liczbowych
                parts = line.split()
                if len(parts) > 2:
                    start_line = i
                    break

            matrix_lines = lines[start_line:]

            # Iterujemy przez wiersze (Źródła)
            for row_idx, line in enumerate(matrix_lines):
                values = line.split()
                if not values: continue

                # Iterujemy przez kolumny (Cele)
                for col_idx, val_str in enumerate(values):
                    try:
                        length = float(val_str)
                    except ValueError:
                        continue  # Pomijamy dziwne wartości

                    # Jeśli wartość > 0, to istnieje łącze
                    if length > 0:
                        # KLUCZOWA POPRAWKA:
                        # ID węzła to zawsze string indeksu (np. "0", "14")
                        # Aby pasował do plików traffic.
                        source_id = str(row_idx)
                        target_id = str(col_idx)

                        # Nazwę miasta dodajemy tylko jako atrybut dla debugowania
                        src_label = node_labels.get(source_id, source_id)
                        dst_label = node_labels.get(target_id, target_id)

                        # Tworzenie obiektu Link
                        # Przekazujemy label do Linka tylko dla czytelności w logach,
                        # ale graf NetworkX używa ID.
                        link_obj = Link(src_label, dst_label, length)

                        # Dodajemy krawędź używając PROSTYCH ID
                        G.add_edge(source_id, target_id, link=link_obj, length=length)

    except FileNotFoundError:
        print(f"Błąd: Nie znaleziono pliku topologii: {TOPOLOGY_FILE_PATH}")
        return nx.DiGraph()

    print(f"Topologia załadowana pomyślnie.")
    print(f"Węzły: {G.number_of_nodes()} (ID typu: {[type(n) for n in list(G.nodes())[:1]]})")
    print(f"Łącza: {G.number_of_edges()}")

    return G


def pre_calculate_k_shortest_paths(G: nx.DiGraph, k: int = 4):
    """Oblicza k-najkrótszych ścieżek."""
    all_paths = {}
    nodes = list(G.nodes())

    print(f"Rozpoczęto pre-kalkulację {k}-najkrótszych ścieżek dla {len(nodes)} węzłów...")

    count = 0
    for source in nodes:
        for target in nodes:
            if source == target:
                continue
            try:
                # Ważne: weight='length' musi pasować do atrybutu dodanego w add_edge
                paths_generator = nx.shortest_simple_paths(G, source, target, weight='length')
                k_paths = []
                for _ in range(k):
                    k_paths.append(next(paths_generator))
                all_paths[(source, target)] = k_paths
                count += 1
            except (StopIteration, nx.NetworkXNoPath):
                pass

    print(f"Pre-kalkulacja zakończona. Znaleziono ścieżki dla {count} par.")
    return all_paths
