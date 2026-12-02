"""Wczytanie sieci i przygotowanie jej do symulacji krokowej w EPANET."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import wntr

DEFAULT_PDD = {"minimum_pressure_m": 0.0, "required_pressure_m": 20.0, "exponent": 0.5}


def load_network(source: str | Path) -> wntr.network.WaterNetworkModel:
    """Sieć z pliku .inp albo z biblioteki WNTR (np. "Net1", "Net3", "ky4")."""
    path = Path(source)
    if path.suffix.lower() == ".inp":
        if not path.is_file():
            raise FileNotFoundError(f"Nie ma pliku sieci: {path}")
        return wntr.network.WaterNetworkModel(str(path))
    library = wntr.library.model_library
    if str(source) not in library.model_name_list:
        raise ValueError(
            f"Nieznana sieć '{source}'. Podaj ścieżkę do .inp albo jedną z: {library.model_name_list}"
        )
    return library.get_model(str(source))


def prepare_network(
    wn: wntr.network.WaterNetworkModel,
    *,
    step_s: int,
    horizon_h: int,
    pdd: Mapping[str, float] | None = None,
) -> wntr.network.WaterNetworkModel:
    """Ujednolica sieć tak samo dla wszystkich metod.

    - usuwa wbudowane reguły sterowania i wzorce prędkości pomp (pompami steruje agent),
    - włącza tryb PDD (popyt zależny od ciśnienia),
    - ustawia czas symulacji na horyzont epizodu, a krok hydrauliczny i raportowy na krok decyzji.
    """
    pdd = {**DEFAULT_PDD, **(pdd or {})}
    for name in list(wn.control_name_list):
        wn.remove_control(name)
    for name in wn.pump_name_list:
        wn.get_link(name).speed_pattern_name = None

    hyd = wn.options.hydraulic
    hyd.demand_model = "PDD"
    hyd.minimum_pressure = float(pdd["minimum_pressure_m"])
    hyd.required_pressure = float(pdd["required_pressure_m"])
    hyd.pressure_exponent = float(pdd["exponent"])

    time = wn.options.time
    time.duration = int(horizon_h * 3600)
    time.hydraulic_timestep = int(step_s)
    time.report_timestep = int(step_s)
    time.report_start = 0
    return wn


def expected_demand_lps(
    wn: wntr.network.WaterNetworkModel, node_ids: list[str], step_s: int, n_steps: int
) -> np.ndarray:
    """Nominalny popyt (L/s) na początku każdego kroku: tablica (n_steps, n_nodes) w kolejności node_ids."""
    demand = wntr.metrics.expected_demand(wn, start_time=0, end_time=(n_steps - 1) * step_s, timestep=step_s)
    out = np.zeros((n_steps, len(node_ids)), dtype=np.float64)
    for j, node_id in enumerate(node_ids):
        if node_id in demand.columns:
            out[:, j] = demand[node_id].to_numpy()[:n_steps] * 1000.0  # m3/s -> L/s
    return out
