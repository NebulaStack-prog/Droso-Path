"""Regression tests for the NS-024 simulation model (no GUI required)."""
import math
import unittest
from dataclasses import replace
from types import SimpleNamespace

from DrosoPath import Agent, Maze, OdorField, STRATEGIES, SIZES, summarize, heat


class MazeTests(unittest.TestCase):
    def test_invalid_dimensions(self):
        for dims in [(6, 15), (21, 14), (5, 5)]:
            with self.subTest(dims=dims), self.assertRaises(ValueError):
                Maze(*dims)

    def test_invalid_loop_fraction(self):
        for loops in (-0.1, 1.1):
            with self.subTest(loops=loops), self.assertRaises(ValueError):
                Maze(21, 15, loops=loops)

    def test_same_seed_same_maze(self):
        a, b = Maze(21, 15, 24), Maze(21, 15, 24)
        self.assertEqual(a.cells, b.cells)
        self.assertEqual(a.adj, b.adj)
        self.assertEqual(a.distance, b.distance)

    def test_all_sizes_connected(self):
        for size in SIZES.values():
            with self.subTest(size=size):
                m = Maze(*size)
                self.assertEqual(set(m.distance), m.cells)
                self.assertIn(m.start, m.cells)
                self.assertIn(m.goal, m.cells)
                self.assertGreater(m.shortest, 0)
                self.assertEqual(m.distance[m.goal], 0)

    def test_adjacency_and_boundaries(self):
        m = Maze(21, 15)
        for x, y in m.cells:
            self.assertTrue(0 < x < m.width - 1 and 0 < y < m.height - 1)
            for q in m.adj[(x, y)]:
                self.assertIn(q, m.cells)
                self.assertEqual(abs(x - q[0]) + abs(y - q[1]), 1)
                self.assertIn((x, y), m.adj[q])


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.maze = Maze(21, 15, 24)
        cls.field = OdorField(cls.maze)

    def agent(self, strategy, **kwargs):
        return Agent(self.maze, self.field, strategy, **kwargs)

    def test_source_concentration(self):
        self.assertEqual(self.field.values[self.maze.goal], 1.0)

    def test_field_excludes_walls(self):
        self.assertEqual(set(self.field.values), self.maze.cells)
        self.assertTrue(all(0 < v <= 1 for v in self.field.values.values()))

    def test_diffusion_convergence(self):
        self.assertLess(self.field.residual, 1e-7)
        for p in self.maze.cells - {self.maze.goal}:
            expected = self.field.retention * sum(
                self.field.values[q] for q in self.maze.adj[p]
            ) / len(self.maze.adj[p])
            self.assertTrue(math.isclose(self.field.values[p], expected, rel_tol=1e-6))

    def test_invalid_retention(self):
        for value in (0, 1, -0.1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                OdorField(self.maze, retention=value)

    def test_heatmap_normalization(self):
        self.assertAlmostEqual(self.field.level(self.maze.goal), 1.0)
        self.assertTrue(all(0 <= self.field.level(p) <= 1 for p in self.maze.cells))
        self.assertEqual(heat(0), "#122333")
        self.assertEqual(heat(1), "#f4bd60")

    def test_invalid_agent_parameters(self):
        for kwargs in ({"noise": -1}, {"memory": -1}, {"limit": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.agent("Random walk", **kwargs)
        with self.assertRaises(ValueError):
            self.agent("unknown")

    def test_bfs_is_optimal(self):
        for size in SIZES.values():
            with self.subTest(size=size):
                m = Maze(*size, seed=17)
                field = OdorField(m)
                r = Agent(m, field, "BFS oracle").run()
                self.assertTrue(r.success)
                self.assertEqual(r.steps, m.shortest)
                self.assertEqual(r.efficiency, 1.0)
                self.assertEqual(r.revisits, 0)

    def test_noise_free_gradient_reaches_source(self):
        r = self.agent("Odor gradient", noise=0).run()
        self.assertTrue(r.success)
        self.assertGreaterEqual(r.steps, r.shortest)

    def test_seed_reproducibility(self):
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                a, b = (self.agent(strategy, seed=19) for _ in range(2))
                self.assertEqual(a.run(), b.run())
                self.assertEqual(a.path, b.path)

    def test_zero_memory_matches_gradient(self):
        a = self.agent("Odor gradient", seed=33, noise=0.2)
        b = self.agent("Gradient + memory", seed=33, noise=0.2, memory=0)
        a.run()
        b.run()
        self.assertEqual(a.path, b.path)

    def test_memory_changes_local_choice(self):
        start, a, b = (0, 0), (1, 0), (0, 1)
        maze = SimpleNamespace(start=start, goal=(9, 9), adj={
            start: (a, b), a: (start,), b: (start,)
        })
        field = SimpleNamespace(log={start: -2.0, a: -0.1, b: -0.5})
        gradient = Agent(maze, field, "Odor gradient", noise=0)
        memory = Agent(maze, field, "Gradient + memory", noise=0, memory=1)
        gradient.visits[a] = memory.visits[a] = 10
        gradient.step()
        memory.step()
        self.assertEqual(gradient.pos, a)
        self.assertEqual(memory.pos, b)

    def test_all_strategies_valid_steps_and_metrics(self):
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                a = self.agent(strategy, seed=17, limit=500)
                r = a.run()
                self.assertTrue(a.done)
                self.assertLessEqual(r.steps, 500)
                self.assertEqual(len(a.path), r.steps + 1)
                self.assertEqual(sum(a.visits.values()), len(a.path))
                self.assertEqual(r.unique, len(set(a.path)))
                self.assertEqual(r.revisits, len(a.path) - r.unique)
                self.assertEqual(len(a.odor_history), len(a.path))
                self.assertEqual(r.dead_ends, sum(
                    len(self.maze.adj[p]) == 1 and p != self.maze.goal
                    for p in a.path[1:]
                ))
                for p, q in zip(a.path, a.path[1:]):
                    self.assertIn(q, self.maze.adj[p])
                if r.success:
                    self.assertEqual(a.pos, self.maze.goal)
                    self.assertAlmostEqual(r.efficiency, r.shortest / r.steps)
                else:
                    self.assertEqual(r.steps, 500)
                    self.assertEqual(r.efficiency, 0)
                self.assertTrue(0 <= r.efficiency <= 1)

    def test_step_limit_and_terminal_state(self):
        a = self.agent("BFS oracle", limit=1)
        r = a.run()
        self.assertFalse(r.success)
        self.assertEqual(r.steps, 1)
        self.assertEqual(r.efficiency, 0)
        a.step()
        self.assertEqual(a.result(), r)

    def test_success_terminal_state(self):
        a = self.agent("BFS oracle")
        r = a.run()
        a.step()
        self.assertEqual(a.result(), r)

    def test_benchmark_summary(self):
        good = self.agent("BFS oracle").run()
        failed = replace(good, success=False, steps=2000, efficiency=0.0)
        row = summarize([good, failed])[0]
        self.assertEqual(row[:3], ("BFS oracle", 2, 50.0))
        self.assertEqual(row[3], good.steps)
        self.assertEqual(row[5], 50.0)

    def test_benchmark_no_success(self):
        failed = self.agent("Random walk", limit=1).run()
        row = summarize([failed])[0]
        self.assertEqual(row[2], 0)
        self.assertIsNone(row[3])
        self.assertEqual(row[5], 0)

    def test_empty_benchmark(self):
        self.assertEqual(summarize([]), [])


if __name__ == "__main__":
    unittest.main()
