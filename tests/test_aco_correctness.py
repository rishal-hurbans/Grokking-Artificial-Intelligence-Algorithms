import contextlib
import io
import math
import random
import tempfile
import unittest
from unittest import mock

from test_helpers import load_module, temporary_cwd


ACO_PATH = "ch06-swarm_intelligence-ants/carnival_aco.py"


class AntColonyCorrectnessTests(unittest.TestCase):
    def setUp(self):
        self.aco = load_module("carnival_aco", ACO_PATH)
        self.aco.random = random.Random(1)

    def make_ant_problem(self, count=4, visited=(0,)):
        self.aco.ATTRACTION_COUNT = count
        self.aco.attraction_distances = [
            [0 if start == end else 1 for end in range(count)]
            for start in range(count)
        ]
        ant = self.aco.Ant()
        ant.visited_attractions = list(visited)
        pheromones = [[1.0] * count for _ in range(count)]
        return ant, pheromones

    def test_carnival_aco_import_is_cwd_independent_and_does_not_solve(self):
        with tempfile.TemporaryDirectory() as directory:
            with temporary_cwd(directory):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    module = load_module(
                        "carnival_aco_import_check",
                        ACO_PATH,
                    )

        self.assertTrue(hasattr(module, "ACO"))
        self.assertNotIn("Best distance", output.getvalue())

    def test_random_fallback_selects_unvisited_attraction_id(self):
        aco = self.aco
        aco.ATTRACTION_COUNT = 5
        ant = aco.Ant()
        ant.visited_attractions = [0, 1, 2]

        with mock.patch.object(aco.random, "randint", return_value=1):
            selected = ant.visit_random_attraction()

        self.assertEqual(4, selected)

    def test_pheromone_update_only_reinforces_traversed_edges(self):
        aco = self.aco
        aco.ATTRACTION_COUNT = 4
        aco.attraction_distances = [
            [0, 1, 1, 1],
            [1, 0, 1, 1],
            [1, 1, 0, 1],
            [1, 1, 1, 0],
        ]
        colony = aco.ACO(number_of_ants_factor=0)
        colony.pheromone_trails = [[1.0 for _ in range(4)] for _ in range(4)]
        ant = aco.Ant()
        ant.visited_attractions = [0, 1, 2, 3]
        colony.ant_colony = [ant]

        colony.update_pheromones(evaporation_rate=0.5)

        self.assertGreater(colony.pheromone_trails[0][1], 0.5)
        self.assertGreater(colony.pheromone_trails[1][2], 0.5)
        self.assertGreater(colony.pheromone_trails[2][3], 0.5)
        self.assertGreater(colony.pheromone_trails[3][0], 0.5)
        self.assertEqual(0.5, colony.pheromone_trails[0][2])

    def test_probabilities_match_the_aco_formula_for_ordinary_values(self):
        ant, pheromones = self.make_ant_problem()
        pheromones[0] = [1, 1, 2, 3]
        self.aco.attraction_distances[0] = [0, 2, 4, 8]

        indexes, probabilities, count = ant.visit_probabilistic_attraction(pheromones)

        self.assertEqual([1, 2, 3], indexes)
        self.assertEqual(3, count)
        weights = [
            pheromones[0][index] ** self.aco.ALPHA
            * (1 / self.aco.attraction_distances[0][index]) ** self.aco.BETA
            for index in indexes
        ]
        for probability, weight in zip(probabilities, weights):
            self.assertAlmostEqual(weight / math.fsum(weights), probability)
        self.assertAlmostEqual(1.0, math.fsum(probabilities))

    def test_extreme_pheromones_preserve_relative_probabilities(self):
        for scale in (1e-100, 1e100):
            with self.subTest(scale=scale):
                ant, pheromones = self.make_ant_problem(count=3)
                pheromones[0] = [1, scale, 2 * scale]

                indexes, probabilities, count = ant.visit_probabilistic_attraction(pheromones)

                self.assertEqual([1, 2], indexes)
                self.assertEqual(2, count)
                self.assertAlmostEqual(1 / 17, probabilities[0])
                self.assertAlmostEqual(16 / 17, probabilities[1])

    def test_extreme_distances_preserve_relative_probabilities(self):
        for scale in (1e-100, 1e100):
            with self.subTest(scale=scale):
                ant, pheromones = self.make_ant_problem(count=3)
                self.aco.attraction_distances[0] = [0, scale, 2 * scale]

                _, probabilities, _ = ant.visit_probabilistic_attraction(pheromones)

                self.assertAlmostEqual(128 / 129, probabilities[0])
                self.assertAlmostEqual(1 / 129, probabilities[1])

    def test_zero_pheromones_fall_back_uniformly_only_among_unvisited_attractions(self):
        ant, pheromones = self.make_ant_problem(count=5, visited=(0, 2))
        pheromones[2] = [1, 0, 1, 0, 0]
        self.aco.attraction_distances[2] = [1, 2, 0, 4, 8]

        indexes, probabilities, count = ant.visit_probabilistic_attraction(pheromones)

        self.assertEqual([1, 3, 4], indexes)
        self.assertEqual([1 / 3] * 3, probabilities)
        self.assertEqual(3, count)

    def test_zero_pheromone_edges_stay_impossible_when_a_positive_edge_remains(self):
        ant, pheromones = self.make_ant_problem()
        pheromones[0] = [1, 0, 1e-100, 0]

        indexes, probabilities, _ = ant.visit_probabilistic_attraction(pheromones)

        self.assertEqual([1, 2, 3], indexes)
        self.assertEqual([0.0, 1.0, 0.0], probabilities)

    def test_alpha_zero_uses_distance_even_with_zero_pheromones(self):
        ant, pheromones = self.make_ant_problem(count=3)
        self.aco.ALPHA = 0
        pheromones[0] = [1, 0, 0]
        self.aco.attraction_distances[0] = [0, 1, 2]

        _, probabilities, _ = ant.visit_probabilistic_attraction(pheromones)

        self.assertAlmostEqual(128 / 129, probabilities[0])
        self.assertAlmostEqual(1 / 129, probabilities[1])

    def test_single_remaining_attraction_has_probability_one(self):
        for pheromone in (0.0, 1e-100):
            with self.subTest(pheromone=pheromone):
                ant, pheromones = self.make_ant_problem(visited=(0, 2, 1))
                pheromones[1][3] = pheromone

                distribution = ant.visit_probabilistic_attraction(pheromones)

                self.assertEqual([[3], [1.0], 1], distribution)
                with mock.patch.object(self.aco.random, "random", return_value=0.0):
                    self.assertEqual(3, ant.roulette_wheel_selection(distribution))

    def test_completed_tour_has_no_next_attraction(self):
        ant, pheromones = self.make_ant_problem(visited=(0, 1, 2, 3))

        with self.assertRaisesRegex(ValueError, "unvisited"):
            ant.visit_probabilistic_attraction(pheromones)

    def test_roulette_handles_zero_and_internal_boundaries_without_selecting_zero_weights(self):
        distribution = [[10, 20, 30, 40, 50], [0.0, 0.25, 0.0, 0.75, 0.0], 5]
        for spin, expected in (
            (0.0, 20),
            (math.nextafter(0.25, 0.0), 20),
            (0.25, 40),
            (math.nextafter(1.0, 0.0), 40),
        ):
            with self.subTest(spin=spin):
                with mock.patch.object(self.aco.random, "random", return_value=spin):
                    self.assertEqual(expected, self.aco.Ant.roulette_wheel_selection(distribution))

    def test_roulette_handles_rounding_gap_without_selecting_a_trailing_zero_weight(self):
        distribution = [list(range(10, 18)), [1 / 7] * 7 + [0.0], 8]
        with mock.patch.object(self.aco.random, "random", return_value=math.nextafter(1.0, 0.0)):
            self.assertEqual(16, self.aco.Ant.roulette_wheel_selection(distribution))

    def test_roulette_rejects_an_empty_or_zero_total_distribution(self):
        for distribution in ([[], [], 0], [[1, 2], [0.0, 0.0], 2]):
            with self.subTest(distribution=distribution):
                with self.assertRaises(ValueError):
                    self.aco.Ant.roulette_wheel_selection(distribution)

    def test_uniform_fallback_can_complete_a_tour_without_revisiting_attractions(self):
        ant, _ = self.make_ant_problem(count=8, visited=(5,))
        pheromones = [[0.0] * 8 for _ in range(8)]

        for _ in range(7):
            ant.visit_attraction(pheromones)

        self.assertEqual(8, len(ant.visited_attractions))
        self.assertEqual(set(range(8)), set(ant.visited_attractions))

    def test_seeded_default_problem_survives_the_original_underflow_failure(self):
        colony = self.aco.ACO(self.aco.NUMBER_OF_ANTS_FACTOR)
        with contextlib.redirect_stdout(io.StringIO()):
            colony.solve(total_iterations=400, evaporation_rate=self.aco.EVAPORATION_RATE)

        for ant in colony.ant_colony + [colony.best_ant]:
            self.assertEqual(48, len(ant.visited_attractions))
            self.assertEqual(set(range(48)), set(ant.visited_attractions))
        self.assertTrue(math.isfinite(colony.best_distance))


if __name__ == "__main__":
    unittest.main()
