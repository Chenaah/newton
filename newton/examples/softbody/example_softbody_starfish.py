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
) -> tuple[newton.TetMesh, np.ndarray]:
    """Build a starfish tet mesh and return the mesh plus fixed vertex IDs."""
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

    return mesh, fixed_vertex_ids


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
        self.release_kick_speed = args.release_kick_speed
        self.push_force = args.push_force
        self.push_duration = args.push_duration
        self.show_push_force = args.show_push_force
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

        mesh, fixed_vertex_ids = _create_starfish_mesh(
            arm_length_cells=self.arm_length_modules,
            arm_half_width_cells=self.arm_half_width_modules,
            hub_radius_cells=self.hub_radius_modules,
            thickness_cells=self.thickness_modules,
        )
        start_vertex = len(builder.particle_q)
        fixed_particle_indices = start_vertex + fixed_vertex_ids

        builder.add_soft_mesh(
            pos=wp.vec3(0.0, 0.0, 2.0),
            rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.pi / 2.0),
            scale=cell_size,
            vel=wp.vec3(0.0, 0.0, 0.0),
            mesh=mesh,
            density=density,
            k_mu=k_mu,
            k_lambda=k_lambda,
            k_damp=k_damp,
            particle_radius=particle_radius,
        )

        fixed_particle_masses = np.array(
            [builder.particle_mass[int(particle_index)] for particle_index in fixed_particle_indices],
            dtype=np.float32,
        )

        self.fixed_particle_indices = fixed_particle_indices
        self.fixed_particle_indices_wp = wp.array(self.fixed_particle_indices, dtype=int)
        self.fixed_particle_masses = wp.array(fixed_particle_masses, dtype=float)
        self.fixed_particle_inv_masses = wp.array(1.0 / fixed_particle_masses, dtype=float)

        for particle_index in self.fixed_particle_indices:
            builder.particle_mass[int(particle_index)] = 0.0

        builder.color()

        self.model = builder.finalize()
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

        self.fixed_particle_positions = self.state_0.particle_q.numpy()[self.fixed_particle_indices].copy()
        self.initial_center_x = float(np.mean(self.state_0.particle_q.numpy()[:, 0]))
        push_force_scale = self.model.particle_count / _BASELINE_STARFISH_PARTICLE_COUNT
        self.push_force_per_particle = wp.vec3(
            self.push_force * push_force_scale / self.model.particle_count,
            0.0,
            0.0,
        )

        self.viewer.set_model(self.model)
        self.viewer.set_camera(
            pos=wp.vec3(0.0, -2.4, 2.0),
            pitch=0.0,
            yaw=-270.0,
        )
        self.capture()

    def capture(self):
        # Timed release changes particle mass buffers, so keep stepping explicit.
        if wp.get_device().is_cuda and self.release_time <= 0.0:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def release_starfish(self):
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
        if self.released and not self.push_started and self.is_on_floor():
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
        assert np.all(max_pos - min_pos < np.array([3.0, 1.0, 3.0])), "Starfish bounding box exploded unexpectedly"

        fixed_positions = particle_q[self.fixed_particle_indices]
        if self.release_time > 0.0 and self.sim_time >= self.release_time:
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
        if self.show_push_force and self.should_render_push():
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
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    example = Example(viewer, args)
    newton.examples.run(example, args)
