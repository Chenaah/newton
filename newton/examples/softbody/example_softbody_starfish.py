# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Softbody Starfish
#
# This simulation demonstrates a hanging volumetric soft body shaped like a
# five-arm starfish. The starfish is built from five bar-like arms merged into
# a single tetrahedral mesh and uses a single damping value of 1e-4.
#
# Command: uv run -m newton.examples softbody_starfish
#
###########################################################################

import math

import numpy as np
import warp as wp

import newton
import newton.examples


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


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.solver_type = args.solver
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
        k_damp = 1.0e-4

        mesh, fixed_vertex_ids = _create_starfish_mesh()
        start_vertex = len(builder.particle_q)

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

        self.fixed_particle_indices = start_vertex + fixed_vertex_ids
        for particle_index in self.fixed_particle_indices:
            builder.particle_mass[int(particle_index)] = 0.0

        builder.color()

        self.model = builder.finalize()
        self.model.soft_contact_ke = 1.0e2
        self.model.soft_contact_kd = 0.0
        self.model.soft_contact_mu = 1.0

        self.solver = newton.solvers.SolverVBD(
            model=self.model,
            iterations=self.iterations,
            particle_enable_self_contact=False,
            particle_enable_tile_solve=False,
        )

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.contacts = self.model.contacts()

        self.fixed_particle_positions = self.state_0.particle_q.numpy()[self.fixed_particle_indices].copy()

        self.viewer.set_model(self.model)
        self.viewer.set_camera(
            pos=wp.vec3(0.0, -2.4, 2.0),
            pitch=0.0,
            yaw=-270.0,
        )
        self.capture()

    def capture(self):
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self):
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()

            self.viewer.apply_forces(self.state_0)

            self.model.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)

            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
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
        assert np.allclose(
            fixed_positions,
            self.fixed_particle_positions,
            atol=1.0e-5,
        ), "Pinned starfish vertices drifted from their initial positions"

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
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
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    example = Example(viewer, args)
    newton.examples.run(example, args)
