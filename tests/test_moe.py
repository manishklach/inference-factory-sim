import unittest

from inference_factory.models import WorkloadConfig
from inference_factory.moe import estimate_expert_balance
from inference_factory.workload import generate_trace


class ExpertBalanceTests(unittest.TestCase):
    def test_hot_expert_replication_does_not_hurt_balance(self) -> None:
        trace = generate_trace(WorkloadConfig(requests=500, seed=19))
        plain = estimate_expert_balance(trace, 64, 64, 8, 0)
        replicated = estimate_expert_balance(trace, 64, 64, 8, 16)
        self.assertGreaterEqual(replicated.efficiency, plain.efficiency)
        self.assertLessEqual(replicated.imbalance_ratio, plain.imbalance_ratio)


if __name__ == "__main__":
    unittest.main()

