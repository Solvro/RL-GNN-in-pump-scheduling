"""Środowisko Gymnasium do sterowania pompami: EPANET wywoływany krok po kroku.

Jeden krok środowiska to jeden krok decyzji (domyślnie 1 h). Akcja ustawia pompy na cały
ten krok i działa od razu. W trakcie kroku EPANET może policzyć hydraulikę kilka razy
(np. gdy zbiornik się zapełni), dlatego energię i ciśnienia zbieramy ze wszystkich obliczeń.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import wntr
from epanet_plus import EPyT
from epanet_plus import EpanetConstants as C
from gymnasium import spaces

from .network import expected_demand_lps, load_network, prepare_network

NODE_FEATURES = (
    "is_junction",
    "is_tank",
    "is_reservoir",
    "elevation",  # (wysokość - najniższa wysokość w sieci) / 100 m
    "pressure",  # ciśnienie / pressure_max, tylko złącza
    "tank_level",  # poziom zbiornika jako ułamek zakresu [min, max]
    "tank_capacity",  # pojemność użyteczna zbiornika / dobowy popyt sieci
    "demand_forecast",  # zaszumiona prognoza popytu na bieżący krok / największy popyt węzła
)
EDGE_FEATURES = (
    "is_pipe",
    "is_pump",
    "is_valve",
    "flow",  # przepływ / średni całkowity popyt sieci (ze znakiem: + zgodnie z edge_index)
    "status",  # rura i zawór: 1 otwarte, 0 zamknięte; pompa: prędkość (0 = wyłączona)
    "length",  # długość rury [km]
    "diameter",  # średnica rury [m]
    "pump_head",  # wysokość podnoszenia pompy w punkcie nominalnym / 100 m
    "pump_flow",  # przepływ pompy w punkcie nominalnym / średni całkowity popyt sieci
)
GLOBAL_FEATURES = ("hour_sin", "hour_cos", "price_now", "price_next", "time_left")

# Ostrzeżenia EPANET: wynik jest policzony, ale sytuacja jest nietypowa (1 = solver nie zbiegł,
# 2 = układ niestabilny, 3 = sieć rozłączona, 4 = pompa poza zakresem, 5 = zawór poza zakresem,
# 6 = ujemne ciśnienia).
EPANET_WARNINGS = range(1, 7)

DEFAULT_DEMAND = {"episode_scale_std": 0.0, "node_scale_std": 0.0, "forecast_noise_std": 0.0}
DEFAULT_REWARD_WEIGHTS = {"pressure": 10.0, "tank": 1.0, "switch": 0.05, "final_level": 10.0}


def _mean(x: np.ndarray) -> float:
    return float(x.mean()) if x.size else 0.0


class PumpSchedulingEnv(gym.Env):
    """Dobowe sterowanie pompami na dowolnej sieci EPANET.

    Obserwacja (Dict) to graf gotowy do GNN:
        nodes (N, len(NODE_FEATURES)), edges (E, len(EDGE_FEATURES)),
        edge_index (2, E) z krawędziami w kierunku z pliku .inp, globals (len(GLOBAL_FEATURES),).
    Akcja: jedna wartość na pompę w kolejności ``pump_ids``, czyli w kolejności krawędzi z is_pump=1.
        onoff -> MultiBinary(P); speed -> Box(0, speed_max), poniżej speed_min pompa jest wyłączona.
    Nagroda: -(znormalizowany koszt energii + ważone kary za ograniczenia).
    info["cost"]: suma naruszeń ograniczeń bez wag, do constrained RL (np. PPO-Lagrangian).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        network: str | Path,
        *,
        pressure_min_m: float = 20.0,
        pressure_max_m: float = 80.0,
        step_s: int = 3600,
        horizon_h: int = 24,
        action_type: str = "onoff",
        speed_range: Sequence[float] = (0.6, 1.0),
        tariff: Sequence[float] | None = None,
        pdd: Mapping[str, float] | None = None,
        demand: Mapping[str, float] | None = None,
        init_tank_level_frac: Sequence[float] | None = None,
        tank_bound_tol: float = 0.01,
        reward_weights: Mapping[str, float] | None = None,
    ):
        super().__init__()
        if (horizon_h * 3600) % step_s:
            raise ValueError("horizon_h * 3600 musi być wielokrotnością step_s")
        if action_type not in ("onoff", "speed"):
            raise ValueError("action_type musi być 'onoff' albo 'speed'")

        self.pressure_min = float(pressure_min_m)
        self.pressure_max = float(pressure_max_m)
        self.step_s = int(step_s)
        self.n_steps = int(horizon_h * 3600 // step_s)
        self.action_type = action_type
        self.speed_min, self.speed_max = (float(v) for v in speed_range)
        self.tariff = np.asarray(tariff if tariff is not None else [1.0], dtype=np.float64)
        self.demand_cfg = {**DEFAULT_DEMAND, **(demand or {})}
        self.init_tank_level_frac = None if init_tank_level_frac is None else tuple(init_tank_level_frac)
        self.tank_bound_tol = float(tank_bound_tol)
        self.weights = {**DEFAULT_REWARD_WEIGHTS, **(reward_weights or {})}

        wn = prepare_network(load_network(network), step_s=self.step_s, horizon_h=horizon_h, pdd=pdd)
        self._ep = None
        self._tmpdir = Path(tempfile.mkdtemp(prefix="pump_env_"))
        inp = self._tmpdir / "network.inp"
        wntr.network.write_inpfile(wn, str(inp), units="LPS")  # SI: m, L/s, kW
        self._ep = EPyT(
            str(inp),
            use_project=True,
            rpt_file_out=str(self._tmpdir / "report.rpt"),
            ignore_error_codes=list(EPANET_WARNINGS),  # ostrzeżenia liczymy w info, błędy (>100) przerywają
        )
        self._read_static(wn)
        self._ep.openH()
        self._probe_pumps()

        n, e, p = len(self.node_ids), len(self.link_ids), len(self.pump_ids)
        self.observation_space = spaces.Dict(
            {
                "nodes": spaces.Box(-np.inf, np.inf, (n, len(NODE_FEATURES)), np.float32),
                "edges": spaces.Box(-np.inf, np.inf, (e, len(EDGE_FEATURES)), np.float32),
                "edge_index": spaces.Box(0, n - 1, (2, e), np.int64),
                "globals": spaces.Box(-np.inf, np.inf, (len(GLOBAL_FEATURES),), np.float32),
            }
        )
        if action_type == "onoff":
            self.action_space = spaces.MultiBinary(p)
        else:
            self.action_space = spaces.Box(0.0, self.speed_max, (p,), np.float32)

    # ------------------------------------------------------------------ dane statyczne sieci

    def _read_static(self, wn: wntr.network.WaterNetworkModel) -> None:
        ep = self._ep

        def idx0(xs: list[int]) -> np.ndarray:  # EPANET numeruje od 1
            return np.asarray(xs, dtype=np.int64) - 1

        self.node_ids: list[str] = ep.get_all_nodes_id()
        self.link_ids: list[str] = ep.get_all_links_id()
        self._junc = idx0(ep.get_all_junctions_idx())
        self._tank = idx0(ep.get_all_tanks_idx())
        self._res = idx0(ep.get_all_reservoirs_idx())
        self._pipe = idx0(ep.get_all_pipes_idx())
        self._pump = idx0(ep.get_all_pumps_idx())
        self._valve = idx0(ep.get_all_valves_idx())
        if len(self._pump) == 0:
            raise ValueError("Sieć nie ma żadnej pompy")
        self.pump_ids = [self.link_ids[i] for i in self._pump]
        self.tank_ids = [self.node_ids[i] for i in self._tank]
        self.edge_index = (
            np.array([ep.getlinknodes(i + 1) for i in range(len(self.link_ids))], dtype=np.int64).T - 1
        )

        self._elevation = ep.getnodevalues_numpy(C.EN_ELEVATION).astype(np.float64)
        self._tank_min = np.array([ep.get_tank_min_level(i + 1) for i in self._tank])
        self._tank_max = np.array([ep.get_tank_max_level(i + 1) for i in self._tank])
        self._tank_init = np.array([ep.getnodevalue(i + 1, C.EN_TANKLEVEL) for i in self._tank])
        tank_volume = np.array([ep.get_tank_max_vol(i + 1) - ep.get_tank_min_vol(i + 1) for i in self._tank])
        self._pipe_length = ep.getlinkvalues_numpy(C.EN_LENGTH).astype(np.float64)
        self._pipe_diameter = ep.getlinkvalues_numpy(C.EN_DIAMETER).astype(np.float64) / 1000.0  # mm -> m
        self._pump_init_on = np.array([ep.getlinkvalue(i + 1, C.EN_INITSTATUS) > 0 for i in self._pump])

        # Popyt: wartości bazowe (do losowania scenariuszy) i nominalny przebieg w czasie.
        self._base_demands = {
            int(i): [ep.getbasedemand(i + 1, d) for d in range(1, ep.getnumdemands(i + 1) + 1)]
            for i in self._junc
        }
        self._demand_mult = ep.getoption(C.EN_DEMANDMULT)
        self._demand_nodes = np.array([i for i, b in self._base_demands.items() if sum(b) > 0], dtype=np.int64)
        self._expected = expected_demand_lps(wn, self.node_ids, self.step_s, self.n_steps)
        total = self._expected.sum(axis=1)
        self._demand_scale = max(float(total.mean()), 1e-6)  # L/s
        self._node_demand_scale = max(float(self._expected.max()), 1e-6)
        daily_m3 = float(total.sum()) * self.step_s / 1000.0
        self._tank_capacity = tank_volume / max(daily_m3, 1e-6)

    def _probe_pumps(self) -> None:
        """Punkt nominalny pomp: wszystkie włączone na starcie doby. Skaluje cechy i koszt energii."""
        ep = self._ep
        ep.initH(C.EN_INITFLOW)
        ones = np.ones(len(self._pump))
        self._apply(ones.astype(bool), ones)
        ep.runH()
        self._pump_power_nom = np.maximum(ep.getlinkvalues_numpy(C.EN_ENERGY)[self._pump], 1e-6)  # kW
        self._pump_flow_nom = np.abs(ep.getlinkvalues_numpy(C.EN_FLOW)[self._pump])  # L/s
        self._pump_head_nom = np.abs(ep.getlinkvalues_numpy(C.EN_HEADLOSS)[self._pump])  # m
        # koszt kroku, gdy wszystkie pompy pracują nominalnie przy najwyższej cenie
        self._energy_ref = float(self._pump_power_nom.sum()) * self.step_s / 3600.0 * float(self.tariff.max())

    # ------------------------------------------------------------------ API Gymnasium

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        rng = self.np_random
        ep = self._ep

        # Scenariusz popytu na tę dobę: wspólny mnożnik + mnożniki węzłów.
        self._episode_scale = max(0.0, 1.0 + rng.normal(0.0, self.demand_cfg["episode_scale_std"]))
        self._node_scale = np.clip(1.0 + rng.normal(0.0, self.demand_cfg["node_scale_std"], len(self.node_ids)), 0.0, None)
        for i, bases in self._base_demands.items():
            for d, base in enumerate(bases, start=1):
                ep.setbasedemand(i + 1, d, base * self._node_scale[i])
        ep.setoption(C.EN_DEMANDMULT, self._demand_mult * self._episode_scale)

        levels = self._tank_init
        if self.init_tank_level_frac is not None:
            lo, hi = self.init_tank_level_frac
            levels = self._tank_min + rng.uniform(lo, hi, len(self._tank)) * (self._tank_max - self._tank_min)
        for i, level in zip(self._tank, levels):
            ep.setnodevalue(i + 1, C.EN_TANKLEVEL, float(level))

        ep.initH(C.EN_INITFLOW)  # zeruje przepływy: ta sama doba daje identyczne wyniki
        self._k, self._t = 0, 0
        self._on = self._pump_init_on.copy()
        self._speed = self._on.astype(np.float64)
        self._apply(self._on, self._speed)
        ep.runH()  # stan na starcie przy pompach z pliku .inp; pierwszy krok przeliczy go z akcją agenta
        self._read_hydraulics()
        self._level0 = self._tank_frac()
        return self._observe(), {"time_h": 0.0, "tank_levels": self._level0.copy()}

    def step(self, action):
        on, speed = self._parse_action(action)
        switches = int(np.sum(on != self._on))
        self._on, self._speed = on, speed
        self._apply(on, speed)

        ep = self._ep
        dn = self._demand_nodes
        t_start, t_end = self._t, self._t + self.step_s
        energy_kwh = np.zeros(len(self._pump))
        p_low = np.full(len(dn), np.inf)
        p_high = np.full(len(dn), -np.inf)
        full_l = deficit_l = 0.0
        warning_codes: set[int] = set()
        while True:
            ep._reset_error()  # epanet-plus nie zeruje kodu ostrzeżenia po udanym wywołaniu
            t = ep.runH()
            if ep.get_last_error_code() in EPANET_WARNINGS:
                warning_codes.add(ep.get_last_error_code())
            self._read_hydraulics()
            p_low = np.minimum(p_low, self._pressure[dn])
            p_high = np.maximum(p_high, self._pressure[dn])
            power_kw = ep.getlinkvalues_numpy(C.EN_ENERGY)[self._pump]
            full = float(ep.getnodevalues_numpy(C.EN_FULLDEMAND)[dn].sum())
            deficit = float(ep.getnodevalues_numpy(C.EN_DEMANDDEFICIT)[dn].sum())
            dt = ep.nextH()  # przesuwa czas i aktualizuje poziomy zbiorników
            energy_kwh += power_kw * dt / 3600.0
            full_l += full * dt
            deficit_l += deficit * dt
            if dt <= 0 or t + dt >= t_end:
                break
        self._t = t_end
        self._k += 1
        terminated = self._k >= self.n_steps

        price = self._price(t_start)
        energy_cost = float(energy_kwh.sum()) * price
        energy_cost_norm = energy_cost / self._energy_ref
        pressure_deficit = _mean(np.clip(self.pressure_min - p_low, 0.0, None)) / self.pressure_min
        pressure_excess = _mean(np.clip(p_high - self.pressure_max, 0.0, None)) / self.pressure_max
        pressure_violations = int(np.sum((p_low < self.pressure_min) | (p_high > self.pressure_max)))
        levels = self._tank_frac()
        tol = self.tank_bound_tol
        tank_violations = int(np.sum((levels <= tol) | (levels >= 1.0 - tol)))
        tank_term = tank_violations / max(len(self._tank), 1)
        final_deficit = _mean(np.clip(self._level0 - levels, 0.0, None)) if terminated else 0.0

        w = self.weights
        reward = -(
            energy_cost_norm
            + w["pressure"] * (pressure_deficit + pressure_excess)
            + w["tank"] * tank_term
            + w["switch"] * switches / len(self._pump)
            + w["final_level"] * final_deficit
        )
        info = {
            "time_h": t_end / 3600.0,
            "price": price,
            "energy_kwh": float(energy_kwh.sum()),
            "energy_cost": energy_cost,
            "energy_cost_norm": energy_cost_norm,
            "pressure_violations": pressure_violations,  # węzło-kroki poza [pressure_min, pressure_max]
            "pressure_deficit": pressure_deficit,
            "pressure_excess": pressure_excess,
            "tank_violations": tank_violations,  # zbiorniki pusty/pełny na końcu kroku
            "switches": switches,
            "final_level_deficit": final_deficit,  # tylko w ostatnim kroku: spadek poziomów vs start doby
            "unmet_demand_frac": deficit_l / full_l if full_l > 0 else 0.0,
            "tank_levels": levels,
            "epanet_warnings": sorted(warning_codes),  # 1 = wynik niewiarygodny (solver nie zbiegł)
            "cost":pressure_deficit + pressure_excess + tank_term + final_deficit,
        }
        return self._observe(), float(reward), terminated, False, info

    def close(self) -> None:
        if self._ep is not None:
            try:
                self._ep.closeH()
                self._ep.close()
            finally:
                self._ep = None
                shutil.rmtree(self._tmpdir, ignore_errors=True)

    # ------------------------------------------------------------------ pomocnicze

    def _parse_action(self, action) -> tuple[np.ndarray, np.ndarray]:
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape != (len(self._pump),):
            raise ValueError(f"Akcja musi mieć {len(self._pump)} wartości (po jednej na pompę)")
        if self.action_type == "onoff":
            on = a > 0.5
            return on, on.astype(np.float64)
        speed = np.clip(a, 0.0, self.speed_max)
        on = speed >= self.speed_min
        return on, np.where(on, speed, 0.0)

    def _apply(self, on: np.ndarray, speed: np.ndarray) -> None:
        for i, is_on, s in zip(self._pump, on, speed):
            if is_on:
                self._ep.setlinkvalue(i + 1, C.EN_STATUS, C.EN_OPEN)
                self._ep.setlinkvalue(i + 1, C.EN_SETTING, float(s))
            else:
                self._ep.setlinkvalue(i + 1, C.EN_STATUS, C.EN_CLOSED)

    def _read_hydraulics(self) -> None:
        self._pressure = self._ep.getnodevalues_numpy(C.EN_PRESSURE).astype(np.float64)
        self._flow = self._ep.getlinkvalues_numpy(C.EN_FLOW).astype(np.float64)
        self._link_open = self._ep.getlinkvalues_numpy(C.EN_STATUS) > 0

    def _tank_frac(self) -> np.ndarray:
        level = self._ep.getnodevalues_numpy(C.EN_PRESSURE)[self._tank]  # w zbiorniku ciśnienie = poziom wody
        return (level - self._tank_min) / np.maximum(self._tank_max - self._tank_min, 1e-9)

    def _price(self, t: float) -> float:
        return float(self.tariff[int(t // 3600) % len(self.tariff)])

    def _forecast(self) -> np.ndarray:
        k = min(self._k, self.n_steps - 1)
        actual = self._expected[k] * self._node_scale * self._episode_scale
        noise = self.np_random.normal(0.0, self.demand_cfg["forecast_noise_std"], actual.shape)
        return np.clip(actual * (1.0 + noise), 0.0, None)

    def _observe(self) -> dict[str, np.ndarray]:
        nodes = np.zeros((len(self.node_ids), len(NODE_FEATURES)), np.float32)
        nodes[self._junc, 0] = 1.0
        nodes[self._tank, 1] = 1.0
        nodes[self._res, 2] = 1.0
        nodes[:, 3] = (self._elevation - self._elevation.min()) / 100.0
        nodes[self._junc, 4] = self._pressure[self._junc] / self.pressure_max
        nodes[self._tank, 5] = self._tank_frac()
        nodes[self._tank, 6] = self._tank_capacity
        nodes[:, 7] = self._forecast() / self._node_demand_scale

        edges = np.zeros((len(self.link_ids), len(EDGE_FEATURES)), np.float32)
        edges[self._pipe, 0] = 1.0
        edges[self._pump, 1] = 1.0
        edges[self._valve, 2] = 1.0
        edges[:, 3] = self._flow / self._demand_scale
        edges[:, 4] = self._link_open
        edges[self._pump, 4] = np.where(self._on, self._speed, 0.0)
        edges[self._pipe, 5] = self._pipe_length[self._pipe] / 1000.0
        edges[self._pipe, 6] = self._pipe_diameter[self._pipe]
        edges[self._pump, 7] = self._pump_head_nom / 100.0
        edges[self._pump, 8] = self._pump_flow_nom / self._demand_scale

        hour = self._t / 3600.0
        price_max = float(self.tariff.max())
        globals_ = np.array(
            [
                np.sin(2 * np.pi * hour / 24),
                np.cos(2 * np.pi * hour / 24),
                self._price(self._t) / price_max,
                self._price(self._t + self.step_s) / price_max,
                (self.n_steps - self._k) / self.n_steps,
            ],
            dtype=np.float32,
        )
        return {"nodes": nodes, "edges": edges, "edge_index": self.edge_index.copy(), "globals": globals_}


def make_env(network: Mapping[str, Any], env: Mapping[str, Any]) -> PumpSchedulingEnv:
    """Tworzy środowisko z configów Hydry: grupy ``network`` i ``env``."""
    from omegaconf import DictConfig, OmegaConf

    def to_dict(cfg: Mapping[str, Any]) -> dict[str, Any]:
        return OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else dict(cfg)

    network, env = to_dict(network), to_dict(env)
    return PumpSchedulingEnv(
        network["source"],
        pressure_min_m=network["pressure_min_m"],
        pressure_max_m=network["pressure_max_m"],
        **env,
    )
