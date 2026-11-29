from contextual_memory.retrieval import ABLATION

from experiments.plot_results import plot_ablation
from experiments.runner import arguments, run_trials


def main() -> None:
    args = arguments("Sweep the four semantic weights for M1.")
    metrics = run_trials(args, ABLATION, "ablation", "ablation_metrics")
    plot_ablation(metrics, args.output_dir / "figures" / "context_weight_delta_margin.png")


if __name__ == "__main__":
    main()
