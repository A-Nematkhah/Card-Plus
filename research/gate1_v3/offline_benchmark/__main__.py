"""Entry point for the offline benchmark and its development-only CPS adapter."""

import sys

from research.gate1_v3.offline_benchmark import benchmark

if __name__ == "__main__":
    if sys.argv[1:2] == ["counterfactual"]:
        from research.gate1_v3.offline_benchmark.counterfactual import main

        main(sys.argv[2:])
    else:
        benchmark.main()
