# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Softbody Starfish
#
# This simulation demonstrates a hanging volumetric soft body shaped like a
# five-arm starfish. The starfish is built from five bar-like arms merged into
# a single tetrahedral mesh with a larger modular layout and tuned damping for
# softer settling after impact.
#
# Command: uv run -m newton.examples softbody_starfish
#
###########################################################################

import argparse
import colorsys
import math

import numpy as np
import warp as wp

import newton
import newton.examples


@wp.kernel
def _restore_particle_masses(
    indices: wp.array(dtype=int),
    masses: wp.array(dtype=float),
    inv_masses: wp.array(dtype=float),
    particle_mass: wp.array(dtype=float),
    particle_inv_mass: wp.array(dtype=float),
):
    tid = wp.tid()
    particle_index = indices[tid]
    particle_mass[particle_index] = masses[tid]
    particle_inv_mass[particle_index] = inv_masses[tid]


@wp.kernel
def _apply_radial_release_velocity(
    particle_q: wp.array(dtype=wp.vec3),
    particle_qd: wp.array(dtype=wp.vec3),
    center: wp.vec3,
    radial_speed: float,
    lift_speed: float,
):
    tid = wp.tid()
    rel = particle_q[tid] - center
    radial = wp.vec3(rel[0], 0.0, rel[2])
    radial_len = wp.length(radial)
    kick = wp.vec3(0.0, 0.0, lift_speed)
    if radial_len > 1.0e-6:
        kick += radial * (radial_speed / radial_len)
    particle_qd[tid] = particle_qd[tid] + kick


@wp.kernel
def _add_uniform_particle_force(
    particle_f: wp.array(dtype=wp.vec3),
    force: wp.vec3,
):
    tid = wp.tid()
    particle_f[tid] = particle_f[tid] + force


def _distance_to_segment_sq(point: np.ndarray, end: np.ndarray) -> float:
    """Return the squared distance from a 2D point to the segment [0, end]."""
    denom = float(np.dot(end, end))
    if denom <= 0.0:
        delta = point
    else:
        t = float(np.clip(np.dot(point, end) / denom, 0.0, 1.0))
        delta = point - t * end
    return float(np.dot(delta, delta))


def _create_starfish_mesh(
    arm_length_cells: int = 8,
    arm_half_width_cells: float = 1.35,
    hub_radius_cells: float = 2.2,
    thickness_cells: int = 2,
) -> tuple[newton.TetMesh, np.ndarray, np.ndarray]:
    """Build a starfish tet mesh and return the mesh, fixed vertex IDs, and module corners."""
    extent = arm_length_cells + 2
    xy_occupied: set[tuple[int, int]] = set()

    arm_dirs = [
        np.array([math.cos(math.pi / 2.0 + i * 2.0 * math.pi / 5.0), math.sin(math.pi / 2.0 + i * 2.0 * math.pi / 5.0)])
        for i in range(5)
    ]
    arm_ends = [direction * arm_length_cells for direction in arm_dirs]

    for ix in range(-extent, extent + 1):
        for iy in range(-extent, extent + 1):
            point = np.array([ix + 0.5, iy + 0.5], dtype=np.float32)
            inside_hub = float(np.linalg.norm(point)) <= hub_radius_cells
            inside_arm = any(_distance_to_segment_sq(point, end) <= arm_half_width_cells**2 for end in arm_ends)
            if inside_hub or inside_arm:
                xy_occupied.add((ix, iy))

    vertex_map: dict[tuple[int, int, int], int] = {}
    vertices: list[tuple[float, float, float]] = []
    tet_indices: list[int] = []
    module_corner_indices: list[list[int]] = []

    def add_vertex(coord: tuple[int, int, int]) -> int:
        index = vertex_map.get(coord)
        if index is None:
            index = len(vertices)
            vertex_map[coord] = index
            vertices.append((float(coord[0]), float(coord[1]), float(coord[2])))
        return index

    z_cells = range(-(thickness_cells // 2), -(thickness_cells // 2) + thickness_cells)
    corner_offsets = (
        (0, 0, 0),
        (1, 0, 0),
        (1, 0, 1),
        (0, 0, 1),
        (0, 1, 0),
        (1, 1, 0),
        (1, 1, 1),
        (0, 1, 1),
    )

    def add_tet(v0: int, v1: int, v2: int, v3: int) -> None:
        tet_indices.extend((v0, v1, v2, v3))

    for iz in z_cells:
        for ix, iy in sorted(xy_occupied):
            cell_vertices = [add_vertex((ix + dx, iy + dy, iz + dz)) for dx, dy, dz in corner_offsets]
            module_corner_indices.append(cell_vertices)
            v0, v1, v2, v3, v4, v5, v6, v7 = cell_vertices

            if (ix & 1) ^ (iy & 1) ^ (iz & 1):
                add_tet(v0, v1, v4, v3)
                add_tet(v2, v3, v6, v1)
                add_tet(v5, v4, v1, v6)
                add_tet(v7, v6, v3, v4)
                add_tet(v4, v1, v6, v3)
            else:
                add_tet(v1, v2, v5, v0)
                add_tet(v3, v0, v7, v2)
                add_tet(v4, v7, v0, v5)
                add_tet(v6, v5, v2, v7)
                add_tet(v5, v2, v7, v0)

    mesh = newton.TetMesh(
        vertices=np.asarray(vertices, dtype=np.float32),
        tet_indices=np.asarray(tet_indices, dtype=np.int32),
    )

    top_y = float(mesh.vertices[:, 1].max())
    fixed_vertex_ids = np.flatnonzero(
        (mesh.vertices[:, 1] >= top_y - 1.0) & (np.abs(mesh.vertices[:, 0]) <= arm_half_width_cells + 1.0)
    ).astype(np.int32)

    return mesh, fixed_vertex_ids, np.asarray(module_corner_indices, dtype=np.int32)


def _create_module_colors(module_count: int) -> np.ndarray:
    """Create a deterministic color palette for module markers."""
    colors = np.empty((module_count, 3), dtype=np.float32)
    for module_index in range(module_count):
        hue = (0.61803398875 * module_index) % 1.0
        saturation = 0.55 + 0.15 * ((module_index % 3) / 2.0)
        value = 0.85 + 0.1 * ((module_index % 2) / 1.0)
        colors[module_index] = colorsys.hsv_to_rgb(hue, saturation, value)
    return colors


def _normalize_vector(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Return a normalized vector or the fallback direction if degenerate."""
    norm = float(np.linalg.norm(vector))
    if norm <= 1.0e-6:
        return fallback.copy()
    return vector / norm


def _quat_from_rotation_matrix(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 rotation matrix to an (x, y, z, w) quaternion."""
    trace = float(np.trace(rotation))
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        return (
            (rotation[2, 1] - rotation[1, 2]) / s,
            (rotation[0, 2] - rotation[2, 0]) / s,
            (rotation[1, 0] - rotation[0, 1]) / s,
            0.25 * s,
        )
    if rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        s = 2.0 * math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2])
        return (
            0.25 * s,
            (rotation[0, 1] + rotation[1, 0]) / s,
            (rotation[0, 2] + rotation[2, 0]) / s,
            (rotation[2, 1] - rotation[1, 2]) / s,
        )
    if rotation[1, 1] > rotation[2, 2]:
        s = 2.0 * math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2])
        return (
            (rotation[0, 1] + rotation[1, 0]) / s,
            0.25 * s,
            (rotation[1, 2] + rotation[2, 1]) / s,
            (rotation[0, 2] - rotation[2, 0]) / s,
        )
    s = 2.0 * math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1])
    return (
        (rotation[0, 2] + rotation[2, 0]) / s,
        (rotation[1, 2] + rotation[2, 1]) / s,
        0.25 * s,
        (rotation[1, 0] - rotation[0, 1]) / s,
    )


def _compute_module_box_instances(
    module_corners: np.ndarray,
    module_world_indices: np.ndarray | None = None,
    world_offsets: np.ndarray | None = None,
    fixed_scale: float | None = None,
) -> tuple[list[wp.transform], list[wp.vec3]]:
    """Approximate each deformed module with an oriented box instance."""
    xforms: list[wp.transform] = []
    scales: list[wp.vec3] = []
    fallback_x = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    fallback_y = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    fallback_z = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    for module_index, corners in enumerate(module_corners):
        ex = np.mean(
            (corners[1] - corners[0], corners[2] - corners[3], corners[5] - corners[4], corners[6] - corners[7]), axis=0
        )
        ey = np.mean(
            (corners[4] - corners[0], corners[5] - corners[1], corners[7] - corners[3], corners[6] - corners[2]), axis=0
        )
        ez = np.mean(
            (corners[3] - corners[0], corners[2] - corners[1], corners[7] - corners[4], corners[6] - corners[5]), axis=0
        )

        sx = float(np.linalg.norm(ex))
        sy = float(np.linalg.norm(ey))
        sz = float(np.linalg.norm(ez))

        ux = _normalize_vector(ex, fallback_x)
        uy = ey - ux * float(np.dot(ey, ux))
        if np.linalg.norm(uy) <= 1.0e-6:
            uy = ez - ux * float(np.dot(ez, ux))
        uy = _normalize_vector(uy, fallback_y)
        uz = _normalize_vector(np.cross(ux, uy), fallback_z)
        if float(np.dot(uz, ez)) < 0.0:
            uz = -uz
        uy = _normalize_vector(np.cross(uz, ux), fallback_y)

        rotation = np.column_stack((ux, uy, uz)).astype(np.float32)
        quat = _quat_from_rotation_matrix(rotation)
        center = np.mean(corners, axis=0)
        if module_world_indices is not None and world_offsets is not None:
            world_index = int(module_world_indices[module_index])
            if 0 <= world_index < len(world_offsets):
                center = center + world_offsets[world_index]

        xforms.append(
            wp.transform(
                wp.vec3(float(center[0]), float(center[1]), float(center[2])),
                wp.quat(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
            )
        )
        if fixed_scale is None:
            scales.append(wp.vec3(sx, sy, sz))
        else:
            scales.append(wp.vec3(fixed_scale, fixed_scale, fixed_scale))

    return xforms, scales


def _build_starfish_world_builder(
    *,
    cell_size: float,
    density: float,
    k_mu: float,
    k_lambda: float,
    k_damp: float,
    particle_radius: float,
    arm_length_cells: int,
    arm_half_width_cells: float,
    hub_radius_cells: float,
    thickness_cells: int,
    spawn_height: float = 2.0,
    pin_particles: bool = True,
    initial_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[newton.ModelBuilder, np.ndarray, np.ndarray, np.ndarray]:
    """Build one starfish world and return local fixed-particle and module metadata."""
    world_builder = newton.ModelBuilder()
    mesh, fixed_vertex_ids, module_corner_indices = _create_starfish_mesh(
        arm_length_cells=arm_length_cells,
        arm_half_width_cells=arm_half_width_cells,
        hub_radius_cells=hub_radius_cells,
        thickness_cells=thickness_cells,
    )

    world_builder.add_soft_mesh(
        pos=wp.vec3(0.0, 0.0, spawn_height),
        rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.pi / 2.0),
        scale=cell_size,
        vel=wp.vec3(*initial_velocity),
        mesh=mesh,
        density=density,
        k_mu=k_mu,
        k_lambda=k_lambda,
        k_damp=k_damp,
        particle_radius=particle_radius,
    )

    if pin_particles:
        fixed_particle_indices = fixed_vertex_ids.astype(np.int32, copy=False)
        fixed_particle_masses = np.array(
            [world_builder.particle_mass[int(particle_index)] for particle_index in fixed_particle_indices],
            dtype=np.float32,
        )
        for particle_index in fixed_particle_indices:
            world_builder.particle_mass[int(particle_index)] = 0.0
    else:
        fixed_particle_indices = np.empty(0, dtype=np.int32)
        fixed_particle_masses = np.empty(0, dtype=np.float32)

    return world_builder, fixed_particle_indices, fixed_particle_masses, module_corner_indices


def _create_heterogeneous_variant_specs(
    arm_length_modules: int,
    arm_half_width_modules: float,
    hub_radius_modules: float,
    thickness_modules: int,
) -> list[tuple[int, float, float, int]]:
    """Create a small set of visibly different starfish variants for multi-world visualization."""
    return [
        (
            max(6, arm_length_modules - 6),
            max(1.1, arm_half_width_modules - 0.35),
            max(1.8, hub_radius_modules - 0.5),
            max(2, thickness_modules - 1),
        ),
        (
            max(7, arm_length_modules - 2),
            arm_half_width_modules,
            hub_radius_modules,
            thickness_modules,
        ),
        (
            arm_length_modules + 2,
            arm_half_width_modules + 0.2,
            hub_radius_modules + 0.35,
            thickness_modules,
        ),
        (
            arm_length_modules + 5,
            arm_half_width_modules + 0.45,
            hub_radius_modules + 0.7,
            thickness_modules + 1,
        ),
    ]


_BASELINE_STARFISH_PARTICLE_COUNT = _create_starfish_mesh()[0].vertices.shape[0]


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.solver_type = args.solver
        self.arm_length_modules = args.arm_length_modules
        self.arm_half_width_modules = args.arm_half_width_modules
        self.hub_radius_modules = args.hub_radius_modules
        self.thickness_modules = args.thickness_modules
        self.material_damping = args.material_damping
        self.contact_damping = args.contact_damping
        self.release_time = args.release_time
        self.release_kick_speed = 0.0 if args.heterogeneous_worlds_demo else args.release_kick_speed
        self.push_force = args.push_force
        self.push_duration = args.push_duration
        self.show_push_force = args.show_push_force
        self.show_module_colors = args.show_module_colors
        self.heterogeneous_worlds_demo = args.heterogeneous_worlds_demo
        self.world_offset_spacing = args.world_offset_spacing
        self.push_floor_height = 0.35
        self.released = False
        self.push_started = False
        self.push_end_time = 0.0
        self.push_visual_end_time = 0.0
        self.sim_time = 0.0
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = 10
        self.iterations = 10
        self.sim_dt = self.frame_dt / self.sim_substeps

        if self.solver_type != "vbd":
            raise ValueError("The starfish softbody example only supports the VBD solver.")

        builder = newton.ModelBuilder()
        builder.add_ground_plane()

        cell_size = 0.08
        particle_radius = 0.02
        density = 1.0e3
        k_mu = 1.0e5
        k_lambda = 1.0e5
        k_damp = self.material_damping
        spawn_height = 2.0
        pin_particles = not self.heterogeneous_worlds_demo
        initial_velocity = (0.0, 0.0, -0.75) if self.heterogeneous_worlds_demo else (0.0, 0.0, 0.0)

        if self.heterogeneous_worlds_demo:
            variant_specs = _create_heterogeneous_variant_specs(
                arm_length_modules=self.arm_length_modules,
                arm_half_width_modules=self.arm_half_width_modules,
                hub_radius_modules=self.hub_radius_modules,
                thickness_modules=self.thickness_modules,
            )
        else:
            variant_specs = [
                (
                    self.arm_length_modules,
                    self.arm_half_width_modules,
                    self.hub_radius_modules,
                    self.thickness_modules,
                )
            ]

        fixed_particle_index_parts: list[np.ndarray] = []
        fixed_particle_mass_parts: list[np.ndarray] = []
        module_corner_parts: list[np.ndarray] = []
        module_world_index_parts: list[np.ndarray] = []

        for world_index, (arm_length, arm_half_width, hub_radius, thickness) in enumerate(variant_specs):
            world_builder, local_fixed_particle_indices, local_fixed_particle_masses, local_module_corner_indices = (
                _build_starfish_world_builder(
                    cell_size=cell_size,
                    density=density,
                    k_mu=k_mu,
                    k_lambda=k_lambda,
                    k_damp=k_damp,
                    particle_radius=particle_radius,
                    arm_length_cells=arm_length,
                    arm_half_width_cells=arm_half_width,
                    hub_radius_cells=hub_radius,
                    thickness_cells=thickness,
                    spawn_height=spawn_height,
                    pin_particles=pin_particles,
                    initial_velocity=initial_velocity,
                )
            )

            start_vertex = len(builder.particle_q)
            builder.add_world(world_builder)
            fixed_particle_index_parts.append(start_vertex + local_fixed_particle_indices)
            fixed_particle_mass_parts.append(local_fixed_particle_masses)
            module_corner_parts.append(start_vertex + local_module_corner_indices)
            module_world_index_parts.append(np.full(local_module_corner_indices.shape[0], world_index, dtype=np.int32))

        self.fixed_particle_indices = np.concatenate(fixed_particle_index_parts).astype(np.int32, copy=False)
        fixed_particle_masses = np.concatenate(fixed_particle_mass_parts).astype(np.float32, copy=False)
        self.module_corner_indices = np.concatenate(module_corner_parts, axis=0).astype(np.int32, copy=False)
        self.module_world_indices = np.concatenate(module_world_index_parts).astype(np.int32, copy=False)
        builder.color()

        self.model = builder.finalize()
        self.fixed_particle_indices_wp = wp.array(self.fixed_particle_indices, dtype=int, device=self.model.device)
        self.fixed_particle_masses = wp.array(fixed_particle_masses, dtype=float, device=self.model.device)
        self.fixed_particle_inv_masses = wp.array(1.0 / fixed_particle_masses, dtype=float, device=self.model.device)
        self.model.soft_contact_ke = 1.0e2
        self.model.soft_contact_kd = self.contact_damping
        self.model.soft_contact_mu = 1.0

        self.solver = newton.solvers.SolverVBD(
            model=self.model,
            iterations=self.iterations,
            particle_enable_self_contact=True,
            particle_self_contact_radius=0.03,
            particle_self_contact_margin=0.05,
            particle_topological_contact_filter_threshold=1,
            particle_enable_tile_solve=True,
        )

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.contacts = self.model.contacts()
        self.released = self.fixed_particle_indices.size == 0

        initial_particle_q = self.state_0.particle_q.numpy()
        self.fixed_particle_positions = initial_particle_q[self.fixed_particle_indices].copy()
        self.initial_center_x = float(np.mean(initial_particle_q[:, 0]))
        self.max_extent_limit = np.maximum(
            np.array([3.0, 1.0, 3.0], dtype=np.float32),
            np.ptp(initial_particle_q, axis=0) + np.array([1.5, 1.8, 1.5], dtype=np.float32),
        )
        push_force_scale = self.model.particle_count / _BASELINE_STARFISH_PARTICLE_COUNT
        self.push_force_per_particle = wp.vec3(
            self.push_force * push_force_scale / self.model.particle_count,
            0.0,
            0.0,
        )
        self.module_colors = wp.array(
            _create_module_colors(len(self.module_corner_indices)),
            dtype=wp.vec3,
            device=self.model.device,
        )
        self.module_box_scale = 0.92 * cell_size
        self.module_box_mesh = "/starfish_module_box"

        self.viewer.set_model(self.model)
        if self.model.world_count > 1:
            self.viewer.set_world_offsets((self.world_offset_spacing, self.world_offset_spacing, 0.0))
        self.viewer.show_triangles = not self.show_module_colors
        self.viewer.log_geo(
            self.module_box_mesh,
            newton.GeoType.BOX,
            (0.5, 0.5, 0.5),
            0.0,
            True,
            hidden=True,
        )
        camera_distance = max(2.4, 0.85 * math.sqrt(max(1, self.model.world_count)) * self.world_offset_spacing + 1.0)
        self.viewer.set_camera(
            pos=wp.vec3(0.0, -camera_distance, 2.0 + 0.12 * camera_distance),
            pitch=0.0,
            yaw=-270.0,
        )
        self.capture()

    def capture(self):
        if self.release_time <= 0.0 and not self.released:
            self.release_starfish()

        # Timed release changes particle mass buffers, so only pre-capture the always-released case.
        if wp.get_device().is_cuda and self.released:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def release_starfish(self):
        if self.fixed_particle_indices.size == 0:
            self.released = True
            return

        wp.launch(
            _restore_particle_masses,
            dim=len(self.fixed_particle_indices),
            inputs=[
                self.fixed_particle_indices_wp,
                self.fixed_particle_masses,
                self.fixed_particle_inv_masses,
                self.model.particle_mass,
                self.model.particle_inv_mass,
            ],
        )
        release_center = wp.vec3(*np.mean(self.state_0.particle_q.numpy(), axis=0).tolist())
        wp.launch(
            _apply_radial_release_velocity,
            dim=self.model.particle_count,
            inputs=[
                self.state_0.particle_q,
                self.state_0.particle_qd,
                release_center,
                self.release_kick_speed,
                0.15 * self.release_kick_speed,
            ],
        )
        self.released = True

    def start_floor_push(self):
        self.push_started = True
        self.push_end_time = self.sim_time + self.push_duration
        self.push_visual_end_time = self.push_end_time + 1.5

    def should_apply_push(self) -> bool:
        return self.push_started and self.sim_time < self.push_end_time

    def should_render_push(self) -> bool:
        return self.push_started and self.sim_time < self.push_visual_end_time

    def is_on_floor(self) -> bool:
        return float(np.min(self.state_0.particle_q.numpy()[:, 2])) < self.push_floor_height

    def simulate(self):
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()

            self.viewer.apply_forces(self.state_0)
            if self.should_apply_push():
                wp.launch(
                    _add_uniform_particle_force,
                    dim=self.model.particle_count,
                    inputs=[self.state_0.particle_f, self.push_force_per_particle],
                )

            self.model.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)

            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if not self.released and self.sim_time >= self.release_time:
            self.release_starfish()
        if self.model.world_count == 1 and self.released and not self.push_started and self.is_on_floor():
            self.start_floor_push()

        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()

        self.sim_time += self.frame_dt

    def test_final(self):
        particle_q = self.state_0.particle_q.numpy()
        min_pos = np.min(particle_q, axis=0)
        max_pos = np.max(particle_q, axis=0)

        assert min_pos[2] > -0.2, f"Starfish penetrated too far below the ground: z_min={min_pos[2]:.4f}"
        assert max_pos[2] < 3.0, f"Starfish moved too high: z_max={max_pos[2]:.4f}"
        assert np.all(max_pos - min_pos < self.max_extent_limit), "Starfish bounding box exploded unexpectedly"

        fixed_positions = particle_q[self.fixed_particle_indices]
        if self.fixed_particle_indices.size == 0:
            assert min_pos[2] < 0.8, "Unpinned starfish worlds did not settle toward the floor"
        elif self.release_time > 0.0 and self.sim_time >= self.release_time:
            displacement = np.linalg.norm(fixed_positions - self.fixed_particle_positions, axis=1)
            assert self.released, "Starfish was not released"
            assert min_pos[2] < 0.5, "Starfish did not drop close to the floor after release"
            assert np.max(displacement) > 0.05, "Released starfish vertices did not move after the drop"
            assert self.push_started, "Floor push did not start after the starfish landed"
            assert np.mean(particle_q[:, 0]) > self.initial_center_x + 0.01, "Push did not move the starfish in +x"
        else:
            assert np.allclose(
                fixed_positions,
                self.fixed_particle_positions,
                atol=1.0e-5,
            ), "Pinned starfish vertices drifted from their initial positions"

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        if self.show_module_colors:
            particle_q = self.state_0.particle_q.numpy()
            module_corners = particle_q[self.module_corner_indices]
            world_offsets = self.viewer.world_offsets.numpy() if self.viewer.world_offsets is not None else None
            module_xforms, module_scales = _compute_module_box_instances(
                module_corners,
                module_world_indices=self.module_world_indices,
                world_offsets=world_offsets,
                fixed_scale=self.module_box_scale,
            )
            self.viewer.log_instances(
                "/starfish_modules",
                self.module_box_mesh,
                xforms=wp.array(module_xforms, dtype=wp.transform, device=self.model.device),
                scales=wp.array(module_scales, dtype=wp.vec3, device=self.model.device),
                colors=self.module_colors,
                materials=None,
            )
        else:
            self.viewer.log_instances("/starfish_modules", self.module_box_mesh, None, None, None, None, hidden=True)
        if self.show_push_force and self.model.world_count == 1 and self.should_render_push():
            center = np.mean(self.state_0.particle_q.numpy(), axis=0)
            arrow_root = wp.vec3(center[0] - 0.25, center[1], center[2] + 0.35)
            arrow_mid = wp.vec3(center[0] + 0.35, center[1], center[2] + 0.35)
            arrow_tip = wp.vec3(center[0] + 0.55, center[1], center[2] + 0.35)
            arrow_head_up = wp.vec3(center[0] + 0.47, center[1], center[2] + 0.42)
            arrow_head_down = wp.vec3(center[0] + 0.47, center[1], center[2] + 0.28)
            self.viewer.log_lines(
                "/starfish_push_force",
                wp.array([arrow_root, arrow_mid, arrow_head_up, arrow_head_down], dtype=wp.vec3),
                wp.array([arrow_mid, arrow_tip, arrow_tip, arrow_tip], dtype=wp.vec3),
                colors=(1.0, 0.45, 0.1),
                width=0.05,
            )
        else:
            self.viewer.log_lines("/starfish_push_force", None, None, None)
        self.viewer.end_frame()

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.add_argument(
            "--solver",
            help="Type of solver (only 'vbd' supports volumetric soft bodies)",
            type=str,
            choices=["vbd"],
            default="vbd",
        )
        parser.add_argument(
            "--arm-length-modules",
            help="Number of cube modules from the starfish center toward each arm tip.",
            type=int,
            default=20,
        )
        parser.add_argument(
            "--arm-half-width-modules",
            help="Half-width of each arm in cube modules.",
            type=float,
            default=1.6,
        )
        parser.add_argument(
            "--hub-radius-modules",
            help="Radius of the central hub in cube modules.",
            type=float,
            default=2.8,
        )
        parser.add_argument(
            "--thickness-modules",
            help="Number of cube modules through the starfish thickness.",
            type=int,
            default=3,
        )
        parser.add_argument(
            "--material-damping",
            help="Volumetric damping coefficient applied to the starfish material.",
            type=float,
            default=5.0e-3,
        )
        parser.add_argument(
            "--contact-damping",
            help="Soft-contact damping coefficient used when the starfish hits the ground.",
            type=float,
            default=1.0e-3,
        )
        parser.add_argument(
            "--release-time",
            help="Time in seconds before the starfish is released and drops to the floor.",
            type=float,
            default=3.0,
        )
        parser.add_argument(
            "--release-kick-speed",
            help="Initial outward velocity applied when releasing the starfish to help it unfold.",
            type=float,
            default=0.4,
        )
        parser.add_argument(
            "--push-force",
            help="Total external force magnitude [N] applied in +x after the starfish lands.",
            type=float,
            default=80.0,
        )
        parser.add_argument(
            "--push-duration",
            help="Duration in seconds for the post-landing external push.",
            type=float,
            default=1.0,
        )
        parser.add_argument(
            "--show-push-force",
            help="Whether to render the post-landing push-force arrow.",
            action=argparse.BooleanOptionalAction,
            default=True,
        )
        parser.add_argument(
            "--show-module-colors",
            help="Whether to render one colored box overlay for each cube module.",
            action=argparse.BooleanOptionalAction,
            default=True,
        )
        parser.add_argument(
            "--heterogeneous-worlds-demo",
            help="Build several starfish variants as separate worlds and separate them visually in the viewer.",
            action=argparse.BooleanOptionalAction,
            default=False,
        )
        parser.add_argument(
            "--world-offset-spacing",
            help="Viewer-only spacing [m] used to separate multiple starfish worlds.",
            type=float,
            default=3.0,
        )
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    example = Example(viewer, args)
    newton.examples.run(example, args)
