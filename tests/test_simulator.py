import unittest

from inference_factory.models import SimulationConfig, WorkloadConfig
from inference_factory.simulator import compare, simulate


class SimulatorTests(unittest.TestCase):
    def test_factory_reduces_gpu_seconds(self) -> None:
        config = SimulationConfig(workload=WorkloadConfig(requests=750, seed=3))
        result = compare(config)
        self.assertGreater(result.decode_throughput_gain, 1)
        self.assertGreater(result.gpu_seconds_reduction, 0)
        self.assertGreater(result.factory.gross_margin, result.baseline.gross_margin)

    def test_simulation_is_deterministic(self) -> None:
        config = SimulationConfig(workload=WorkloadConfig(requests=200, seed=23))
        first = simulate(config)
        second = simulate(config)
        self.assertEqual(first.input_tokens, second.input_tokens)
        self.assertEqual(first.cache_hit_tokens, second.cache_hit_tokens)
        self.assertAlmostEqual(first.required_gpu_seconds, second.required_gpu_seconds)


if __name__ == "__main__":
    unittest.main()

