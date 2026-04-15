#!/usr/bin/env python3
"""Interactive torque-free T-handle simulation based on physical geometry."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.gridspec import GridSpec
from matplotlib.widgets import Slider
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class Geometry:
    shaft_length: float
    handle_length: float
    shaft_radius: float
    handle_radius: float
    shaft_density: float
    handle_density: float


@dataclass(frozen=True)
class MassProperties:
    inertia: np.ndarray
    mass: float
    center_of_mass: np.ndarray
    shaft_segment: np.ndarray
    handle_segment: np.ndarray


@dataclass(frozen=True)
class SimulationConfig:
    geometry: Geometry
    omega0: np.ndarray
    duration: float
    fps: int
    samples: int
    save: str | None


def parse_args() -> SimulationConfig:
    parser = argparse.ArgumentParser(
        description="Simulate a torque-free T-handle spinning about its shaft axis."
    )
    parser.add_argument("--shaft-length", type=float, default=0.6, help="Shaft length.")
    parser.add_argument("--handle-length", type=float, default=1.6, help="Handle length.")
    parser.add_argument("--shaft-radius", type=float, default=0.08, help="Shaft radius.")
    parser.add_argument("--handle-radius", type=float, default=0.08, help="Handle radius.")
    parser.add_argument("--shaft-density", type=float, default=1.0, help="Shaft density.")
    parser.add_argument("--handle-density", type=float, default=1.0, help="Handle density.")
    parser.add_argument(
        "--spin-rate",
        type=float,
        default=10.0,
        help="Initial spin rate about the shaft axis [rad/s].",
    )
    parser.add_argument(
        "--perturbation",
        type=float,
        default=0.04,
        help="Small initial angular-rate perturbation on the non-shaft axes [rad/s].",
    )
    parser.add_argument("--duration", type=float, default=12.0, help="Simulation duration [s].")
    parser.add_argument("--fps", type=int, default=60, help="Animation frames per second.")
    parser.add_argument("--samples", type=int, default=1800, help="Number of integration samples.")
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Optional animation path. Save mode uses the current CLI parameters without sliders.",
    )

    args = parser.parse_args()
    geometry = Geometry(
        shaft_length=args.shaft_length,
        handle_length=args.handle_length,
        shaft_radius=args.shaft_radius,
        handle_radius=args.handle_radius,
        shaft_density=args.shaft_density,
        handle_density=args.handle_density,
    )
    validate_geometry(geometry)

    omega0 = np.array([args.spin_rate, args.perturbation, args.perturbation], dtype=float)
    return SimulationConfig(
        geometry=geometry,
        omega0=omega0,
        duration=args.duration,
        fps=args.fps,
        samples=args.samples,
        save=args.save,
    )


def validate_geometry(geometry: Geometry) -> None:
    values = np.array(
        [
            geometry.shaft_length,
            geometry.handle_length,
            geometry.shaft_radius,
            geometry.handle_radius,
            geometry.shaft_density,
            geometry.handle_density,
        ],
        dtype=float,
    )
    if np.any(values <= 0.0):
        raise ValueError("Shaft/handle lengths, radii, and densities must all be positive.")


def cylinder_mass(length: float, radius: float, density: float) -> float:
    return density * np.pi * radius**2 * length


def cylinder_inertia_about_centroid(mass: float, length: float, radius: float, axis: str) -> np.ndarray:
    longitudinal = 0.5 * mass * radius**2
    transverse = mass * (3.0 * radius**2 + length**2) / 12.0
    if axis == "x":
        return np.array([longitudinal, transverse, transverse], dtype=float)
    if axis == "y":
        return np.array([transverse, longitudinal, transverse], dtype=float)
    raise ValueError(f"Unsupported cylinder axis {axis!r}")


def shift_inertia(inertia_diag: np.ndarray, mass: float, offset: np.ndarray) -> np.ndarray:
    distance_sq = float(np.dot(offset, offset))
    return inertia_diag + mass * (distance_sq - offset**2)


def compute_mass_properties(geometry: Geometry) -> MassProperties:
    shaft_mass = cylinder_mass(geometry.shaft_length, geometry.shaft_radius, geometry.shaft_density)
    handle_mass = cylinder_mass(geometry.handle_length, geometry.handle_radius, geometry.handle_density)
    total_mass = shaft_mass + handle_mass

    shaft_center = np.array([0.0, 0.0, 0.0])
    handle_center = np.array([geometry.shaft_length / 2.0, 0.0, 0.0])
    center_of_mass = (shaft_mass * shaft_center + handle_mass * handle_center) / total_mass

    shaft_inertia = cylinder_inertia_about_centroid(
        shaft_mass, geometry.shaft_length, geometry.shaft_radius, axis="x"
    )
    handle_inertia = cylinder_inertia_about_centroid(
        handle_mass, geometry.handle_length, geometry.handle_radius, axis="y"
    )

    shaft_offset = shaft_center - center_of_mass
    handle_offset = handle_center - center_of_mass
    inertia = shift_inertia(shaft_inertia, shaft_mass, shaft_offset) + shift_inertia(
        handle_inertia, handle_mass, handle_offset
    )

    shaft_segment = np.array(
        [
            [-geometry.shaft_length / 2.0, 0.0, 0.0],
            [geometry.shaft_length / 2.0, 0.0, 0.0],
        ]
    ) - center_of_mass
    handle_segment = np.array(
        [
            [geometry.shaft_length / 2.0, -geometry.handle_length / 2.0, 0.0],
            [geometry.shaft_length / 2.0, geometry.handle_length / 2.0, 0.0],
        ]
    ) - center_of_mass

    return MassProperties(
        inertia=inertia,
        mass=total_mass,
        center_of_mass=center_of_mass,
        shaft_segment=shaft_segment,
        handle_segment=handle_segment,
    )


def skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def torque_free_dynamics(_: float, state: np.ndarray, inertia: np.ndarray) -> np.ndarray:
    omega = state[:3]
    rotation = state[3:].reshape(3, 3)

    i1, i2, i3 = inertia
    w1, w2, w3 = omega
    omega_dot = np.array(
        [
            ((i2 - i3) / i1) * w2 * w3,
            ((i3 - i1) / i2) * w3 * w1,
            ((i1 - i2) / i3) * w1 * w2,
        ],
        dtype=float,
    )
    rotation_dot = rotation @ skew(omega)
    return np.concatenate([omega_dot, rotation_dot.reshape(-1)])


def simulate(config: SimulationConfig, mass_props: MassProperties) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    times = np.linspace(0.0, config.duration, config.samples)
    state0 = np.concatenate([config.omega0, np.eye(3).reshape(-1)])
    solution = solve_ivp(
        torque_free_dynamics,
        (0.0, config.duration),
        state0,
        t_eval=times,
        args=(mass_props.inertia,),
        rtol=1e-9,
        atol=1e-9,
    )
    if not solution.success:
        raise RuntimeError(f"Integration failed: {solution.message}")

    omegas = solution.y[:3].T
    rotations = solution.y[3:].T.reshape(-1, 3, 3)
    for idx, rotation in enumerate(rotations):
        u, _, vh = np.linalg.svd(rotation)
        rotations[idx] = u @ vh
    return solution.t, omegas, rotations


def shaft_is_intermediate_axis(inertia: np.ndarray) -> bool:
    return int(np.argsort(inertia)[1]) == 0


def behavior_text(inertia: np.ndarray) -> str:
    if shaft_is_intermediate_axis(inertia):
        return "unstable shaft spin (dancing T-handle)"
    return "stable shaft spin"


def print_summary(config: SimulationConfig, mass_props: MassProperties) -> None:
    inertia = mass_props.inertia
    energy = 0.5 * np.sum(inertia * config.omega0**2)
    angular_momentum = inertia * config.omega0

    print("T-handle torque-free simulation")
    print(
        "Geometry: "
        f"shaft_length={config.geometry.shaft_length:.4f}, "
        f"handle_length={config.geometry.handle_length:.4f}, "
        f"shaft_radius={config.geometry.shaft_radius:.4f}, "
        f"handle_radius={config.geometry.handle_radius:.4f}, "
        f"shaft_density={config.geometry.shaft_density:.4f}, "
        f"handle_density={config.geometry.handle_density:.4f}"
    )
    print(f"Mass: {mass_props.mass:.6f}")
    print(f"Center of mass from shaft midpoint: {mass_props.center_of_mass}")
    print(f"Principal inertias about COM: Ix={inertia[0]:.6f}, Iy={inertia[1]:.6f}, Iz={inertia[2]:.6f}")
    print("Spin axis: shaft axis = x")
    print(f"Behavior: {behavior_text(inertia)}")
    print(f"Initial body angular velocity: {config.omega0}")
    print(f"Initial angular momentum components: {angular_momentum}")
    print(f"Initial rotational kinetic energy: {energy:.6f}")


class InteractiveTHandleApp:
    def __init__(self, config: SimulationConfig):
        self.config = config
        self.current_geometry = config.geometry
        self.mass_props = compute_mass_properties(self.current_geometry)
        self.times, self.omegas, self.rotations = simulate(config, self.mass_props)
        self.frame_count = min(len(self.times), max(2, int(config.duration * config.fps)))
        self.frame_indices = np.linspace(0, len(self.times) - 1, self.frame_count).astype(int)
        self.frame_number = 0
        self._updating_slider = False

        self.fig = plt.figure(figsize=(13, 9))
        self.fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.34, wspace=0.35, hspace=0.35)
        grid = GridSpec(2, 2, figure=self.fig, height_ratios=[1.15, 1.0])
        self.ax_3d = self.fig.add_subplot(grid[:, 0], projection="3d")
        self.ax_rates = self.fig.add_subplot(grid[0, 1])
        self.ax_inertia = self.fig.add_subplot(grid[1, 1])

        self.line_shaft, = self.ax_3d.plot([], [], [], lw=4, color="tab:blue", solid_capstyle="round")
        self.line_handle, = self.ax_3d.plot([], [], [], lw=6, color="tab:orange", solid_capstyle="round")
        self.history_lines = []
        self.full_lines = []
        colors = ["tab:red", "tab:green", "tab:purple"]
        labels = [r"$\omega_x$", r"$\omega_y$", r"$\omega_z$"]
        for axis in range(3):
            full_line, = self.ax_rates.plot([], [], color=colors[axis], alpha=0.18)
            history_line, = self.ax_rates.plot([], [], color=colors[axis], lw=2, label=labels[axis])
            self.full_lines.append(full_line)
            self.history_lines.append(history_line)
        self.time_text = self.ax_rates.text(0.02, 0.95, "", transform=self.ax_rates.transAxes, va="top")
        self.inertia_bars = self.ax_inertia.bar(["Ix", "Iy", "Iz"], [0.0, 0.0, 0.0], color=colors, alpha=0.85)
        self.inertia_text = self.ax_inertia.text(0.02, 0.95, "", transform=self.ax_inertia.transAxes, va="top")

        self.slider_defs = [
            ("shaft_length", "Shaft Length", self.current_geometry.shaft_length, 0.2, 3.5),
            ("handle_length", "Handle Length", self.current_geometry.handle_length, 0.2, 3.5),
            ("shaft_radius", "Shaft Radius", self.current_geometry.shaft_radius, 0.02, 0.5),
            ("handle_radius", "Handle Radius", self.current_geometry.handle_radius, 0.02, 0.5),
            ("shaft_density", "Shaft Density", self.current_geometry.shaft_density, 0.1, 5.0),
            ("handle_density", "Handle Density", self.current_geometry.handle_density, 0.1, 5.0),
        ]
        self.sliders: dict[str, Slider] = {}
        self._build_sliders()
        self._setup_static_axes()
        self.refresh_from_geometry(self.current_geometry)

        self.anim = animation.FuncAnimation(
            self.fig,
            self._animate,
            frames=self.frame_count,
            interval=1000 / config.fps,
            blit=False,
        )

    def _build_sliders(self) -> None:
        left_positions = [0.08, 0.55]
        width = 0.35
        start_y = 0.22
        step_y = 0.05

        for idx, (field, label, initial, valmin, valmax) in enumerate(self.slider_defs):
            column = idx % 2
            row = idx // 2
            bottom = start_y - row * step_y
            axis = self.fig.add_axes([left_positions[column], bottom, width, 0.025])
            slider = Slider(axis, label, valmin, valmax, valinit=initial)
            slider.on_changed(self._on_slider_change)
            self.sliders[field] = slider

    def _setup_static_axes(self) -> None:
        self.ax_3d.set_xlabel("Inertial X")
        self.ax_3d.set_ylabel("Inertial Y")
        self.ax_3d.set_zlabel("Inertial Z")
        self.ax_3d.set_title("T-Handle Motion")
        self.ax_3d.set_box_aspect((1.0, 1.0, 1.0))

        self.ax_rates.set_title("Body Angular Velocity")
        self.ax_rates.set_xlabel("Time [s]")
        self.ax_rates.set_ylabel("Angular rate [rad/s]")
        self.ax_rates.grid(True, alpha=0.3)
        self.ax_rates.legend(loc="upper right")

        self.ax_inertia.set_title("Principal Moments of Inertia")
        self.ax_inertia.set_ylabel("Moment of inertia")
        self.ax_inertia.grid(True, axis="y", alpha=0.3)

    def _on_slider_change(self, _: float) -> None:
        if self._updating_slider:
            return
        geometry = Geometry(
            shaft_length=self.sliders["shaft_length"].val,
            handle_length=self.sliders["handle_length"].val,
            shaft_radius=self.sliders["shaft_radius"].val,
            handle_radius=self.sliders["handle_radius"].val,
            shaft_density=self.sliders["shaft_density"].val,
            handle_density=self.sliders["handle_density"].val,
        )
        validate_geometry(geometry)
        self.refresh_from_geometry(geometry)
        self.fig.canvas.draw_idle()

    def refresh_from_geometry(self, geometry: Geometry) -> None:
        self.current_geometry = geometry
        self.mass_props = compute_mass_properties(geometry)
        updated_config = replace(self.config, geometry=geometry)
        self.times, self.omegas, self.rotations = simulate(updated_config, self.mass_props)
        self.frame_indices = np.linspace(0, len(self.times) - 1, self.frame_count).astype(int)
        self.frame_number = 0

        extent = 0.85 * max(geometry.shaft_length, geometry.handle_length)
        self.ax_3d.set_xlim(-extent, extent)
        self.ax_3d.set_ylim(-extent, extent)
        self.ax_3d.set_zlim(-extent, extent)
        self.ax_3d.cla()
        self.ax_3d.set_xlabel("Inertial X")
        self.ax_3d.set_ylabel("Inertial Y")
        self.ax_3d.set_zlabel("Inertial Z")
        self.ax_3d.set_title("T-Handle Motion")
        self.ax_3d.set_box_aspect((1.0, 1.0, 1.0))
        self.ax_3d.quiver(0, 0, 0, extent, 0, 0, color="0.75", linewidth=1)
        self.ax_3d.quiver(0, 0, 0, 0, extent, 0, color="0.75", linewidth=1)
        self.ax_3d.quiver(0, 0, 0, 0, 0, extent, color="0.75", linewidth=1)
        self.line_shaft, = self.ax_3d.plot([], [], [], lw=4, color="tab:blue", solid_capstyle="round")
        self.line_handle, = self.ax_3d.plot([], [], [], lw=6, color="tab:orange", solid_capstyle="round")

        for axis in range(3):
            self.full_lines[axis].set_data(self.times, self.omegas[:, axis])
            self.history_lines[axis].set_data([], [])
        self.ax_rates.set_xlim(self.times[0], self.times[-1])
        omega_margin = max(0.1, 0.15 * np.max(np.abs(self.omegas)))
        self.ax_rates.set_ylim(np.min(self.omegas) - omega_margin, np.max(self.omegas) + omega_margin)

        max_inertia = float(np.max(self.mass_props.inertia))
        self.ax_inertia.set_ylim(0.0, 1.15 * max_inertia if max_inertia > 0.0 else 1.0)
        for idx, bar in enumerate(self.inertia_bars):
            bar.set_height(float(self.mass_props.inertia[idx]))

        self.inertia_text.set_text(
            f"Ix={self.mass_props.inertia[0]:.4f}\n"
            f"Iy={self.mass_props.inertia[1]:.4f}\n"
            f"Iz={self.mass_props.inertia[2]:.4f}"
        )
        self.fig.suptitle(
            (
                f"shaft axis = x   {behavior_text(self.mass_props.inertia)}   "
                f"mass = {self.mass_props.mass:.3f}"
            ),
            fontsize=12,
        )

    def _animate(self, frame_number: int):
        self.frame_number = frame_number
        idx = self.frame_indices[frame_number]
        rotation = self.rotations[idx]

        shaft = self.mass_props.shaft_segment @ rotation.T
        handle = self.mass_props.handle_segment @ rotation.T
        self.line_shaft.set_data(shaft[:, 0], shaft[:, 1])
        self.line_shaft.set_3d_properties(shaft[:, 2])
        self.line_handle.set_data(handle[:, 0], handle[:, 1])
        self.line_handle.set_3d_properties(handle[:, 2])

        for axis, history_line in enumerate(self.history_lines):
            history_line.set_data(self.times[: idx + 1], self.omegas[: idx + 1, axis])
        self.time_text.set_text(f"t = {self.times[idx]:.2f} s")

        return [self.line_shaft, self.line_handle, self.time_text, self.inertia_text, *self.history_lines]

    def show(self) -> None:
        plt.show()


def save_animation(config: SimulationConfig) -> None:
    mass_props = compute_mass_properties(config.geometry)
    times, omegas, rotations = simulate(config, mass_props)
    print_summary(config, mass_props)

    fig = plt.figure(figsize=(12, 6))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.12, wspace=0.35)
    grid = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.0, 0.75])
    ax_3d = fig.add_subplot(grid[0, 0], projection="3d")
    ax_rates = fig.add_subplot(grid[0, 1])
    ax_inertia = fig.add_subplot(grid[0, 2])

    extent = 0.85 * max(config.geometry.shaft_length, config.geometry.handle_length)
    ax_3d.set_xlim(-extent, extent)
    ax_3d.set_ylim(-extent, extent)
    ax_3d.set_zlim(-extent, extent)
    ax_3d.set_box_aspect((1.0, 1.0, 1.0))
    ax_3d.set_xlabel("Inertial X")
    ax_3d.set_ylabel("Inertial Y")
    ax_3d.set_zlabel("Inertial Z")
    ax_3d.set_title("T-Handle Motion")
    ax_3d.quiver(0, 0, 0, extent, 0, 0, color="0.75", linewidth=1)
    ax_3d.quiver(0, 0, 0, 0, extent, 0, color="0.75", linewidth=1)
    ax_3d.quiver(0, 0, 0, 0, 0, extent, color="0.75", linewidth=1)
    line_shaft, = ax_3d.plot([], [], [], lw=4, color="tab:blue", solid_capstyle="round")
    line_handle, = ax_3d.plot([], [], [], lw=6, color="tab:orange", solid_capstyle="round")

    colors = ["tab:red", "tab:green", "tab:purple"]
    labels = [r"$\omega_x$", r"$\omega_y$", r"$\omega_z$"]
    history_lines = []
    for axis in range(3):
        ax_rates.plot(times, omegas[:, axis], color=colors[axis], alpha=0.18)
        history_line, = ax_rates.plot([], [], color=colors[axis], lw=2, label=labels[axis])
        history_lines.append(history_line)
    ax_rates.set_title("Body Angular Velocity")
    ax_rates.set_xlabel("Time [s]")
    ax_rates.set_ylabel("Angular rate [rad/s]")
    ax_rates.grid(True, alpha=0.3)
    ax_rates.legend(loc="upper right")
    ax_rates.set_xlim(times[0], times[-1])
    omega_margin = max(0.1, 0.15 * np.max(np.abs(omegas)))
    ax_rates.set_ylim(np.min(omegas) - omega_margin, np.max(omegas) + omega_margin)
    time_text = ax_rates.text(0.02, 0.95, "", transform=ax_rates.transAxes, va="top")

    bars = ax_inertia.bar(["Ix", "Iy", "Iz"], mass_props.inertia, color=colors, alpha=0.85)
    ax_inertia.set_title("Principal Moments of Inertia")
    ax_inertia.set_ylabel("Moment of inertia")
    ax_inertia.grid(True, axis="y", alpha=0.3)
    ax_inertia.set_ylim(0.0, 1.15 * np.max(mass_props.inertia))
    inertia_text = ax_inertia.text(
        0.02,
        0.95,
        f"Ix={mass_props.inertia[0]:.4f}\nIy={mass_props.inertia[1]:.4f}\nIz={mass_props.inertia[2]:.4f}",
        transform=ax_inertia.transAxes,
        va="top",
    )

    frame_count = min(len(times), max(2, int(config.duration * config.fps)))
    frame_indices = np.linspace(0, len(times) - 1, frame_count).astype(int)
    fig.suptitle(
        f"shaft axis = x   {behavior_text(mass_props.inertia)}   mass = {mass_props.mass:.3f}",
        fontsize=12,
    )

    def update(frame_number: int):
        idx = frame_indices[frame_number]
        rotation = rotations[idx]
        shaft = mass_props.shaft_segment @ rotation.T
        handle = mass_props.handle_segment @ rotation.T
        line_shaft.set_data(shaft[:, 0], shaft[:, 1])
        line_shaft.set_3d_properties(shaft[:, 2])
        line_handle.set_data(handle[:, 0], handle[:, 1])
        line_handle.set_3d_properties(handle[:, 2])
        for axis, history_line in enumerate(history_lines):
            history_line.set_data(times[: idx + 1], omegas[: idx + 1, axis])
        time_text.set_text(f"t = {times[idx]:.2f} s")
        return [line_shaft, line_handle, time_text, inertia_text, *bars, *history_lines]

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=len(frame_indices),
        interval=1000 / config.fps,
        blit=False,
    )
    anim.save(config.save, dpi=150)
    print(f"Saved animation to {config.save}")


def main() -> None:
    config = parse_args()
    if config.save:
        save_animation(config)
    else:
        mass_props = compute_mass_properties(config.geometry)
        print_summary(config, mass_props)
        app = InteractiveTHandleApp(config)
        app.show()


if __name__ == "__main__":
    main()
