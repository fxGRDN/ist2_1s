"""
Szeregowanie zadań w środowisku Job Shop
Problem: Jm || Cmax  (minimalizacja długości harmonogramu)
Solver: PuLP (CBC)

Instalacja: pip install pulp
"""

import pulp

# =============================================================================
# DANE WEJŚCIOWE
# Każde zadanie to lista (maszyna, czas_przetwarzania) w kolejności operacji
# Maszyny numerowane od 0
# =============================================================================

# Przykład: 3 zadania, 3 maszyny
jobs_data = [
    [(0, 3), (1, 2), (2, 2)],  # Zadanie 0: M0->M1->M2
    [(0, 2), (2, 1), (1, 4)],  # Zadanie 1: M0->M2->M1
    [(1, 4), (2, 3)],  # Zadanie 2: M1->M2
]

n = len(jobs_data)  # liczba zadań
m = max(op[0] for job in jobs_data for op in job) + 1  # liczba maszyn

# Zbuduj zbiory
J = list(range(n))
M_set = list(range(m))

# Operacje: O[(j,k)] = (maszyna, czas)
O = {}
for j in J:
    for k, (mu, p) in enumerate(jobs_data[j]):
        O[(j, k)] = (mu, p)

# Dla każdej maszyny: lista operacji (j,k)
Oi = {i: [] for i in M_set}
for (j, k), (mu, p) in O.items():
    Oi[mu].append((j, k))

# Pary operacji na tej samej maszynie (porządek leksykograficzny)
Pi = {}
for i in M_set:
    Pi[i] = []
    ops = sorted(Oi[i])  # leksykograficznie
    for idx in range(len(ops)):
        for jdx in range(idx + 1, len(ops)):
            Pi[i].append((ops[idx], ops[jdx]))

# Stała M (Big-M) – suma wszystkich czasów
H = sum(p for (mu, p) in O.values())

# =============================================================================
# MODEL
# =============================================================================

model = pulp.LpProblem("JobShop_Cmax", pulp.LpMinimize)

# Zmienne: czas rozpoczęcia operacji S[j,k]
S = {(j, k): pulp.LpVariable(f"S_{j}_{k}", lowBound=0) for (j, k) in O}

# Zmienna: długość harmonogramu
Cmax = pulp.LpVariable("Cmax", lowBound=0)

# Zmienne binarne: x[u,v] = 1 jeśli u poprzedza v na maszynie
x = {}
for i in M_set:
    for u, v in Pi[i]:
        x[(u, v)] = pulp.LpVariable(f"x_{u[0]}_{u[1]}_{v[0]}_{v[1]}", cat="Binary")

# --- Funkcja celu ---
model += Cmax

# --- Ograniczenia kolejności operacji w zadaniach ---
for j in J:
    nj = len(jobs_data[j])
    for k in range(nj - 1):
        _, p_jk = O[(j, k)]
        model += S[(j, k + 1)] >= S[(j, k)] + p_jk, f"preceden_{j}_{k}"

# --- Ograniczenia maszynowe (disjunkcja) ---
for i in M_set:
    for u, v in Pi[i]:
        _, pu = O[u]
        _, pv = O[v]
        # u przed v
        model += S[u] + pu <= S[v] + H * (1 - x[(u, v)]), f"mach_{i}_{u}_{v}_a"
        # v przed u
        model += S[v] + pv <= S[u] + H * x[(u, v)], f"mach_{i}_{u}_{v}_b"

# --- Definicja Cmax ---
for j in J:
    nj = len(jobs_data[j])
    _, p_last = O[(j, nj - 1)]
    model += Cmax >= S[(j, nj - 1)] + p_last, f"Cmax_{j}"

# =============================================================================
# ROZWIĄZANIE
# =============================================================================

status = model.solve(pulp.PULP_CBC_CMD(msg=0))

print(f"Status: {pulp.LpStatus[status]}")
print(f"Cmax (długość harmonogramu) = {pulp.value(Cmax):.1f}\n")

print("Harmonogram:")
for j in J:
    nj = len(jobs_data[j])
    print(f"  Zadanie {j}:")
    for k in range(nj):
        mu, p = O[(j, k)]
        start = pulp.value(S[(j, k)])
        print(
            f"    Operacja {k}: maszyna M{mu}, "
            f"start={start:.1f}, koniec={start + p:.1f}, czas={p}"
        )
