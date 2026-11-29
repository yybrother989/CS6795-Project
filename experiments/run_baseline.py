from contextual_memory.retrieval import M0

from experiments.runner import arguments, run_trials


def main() -> None:
    args = arguments("Run the semantic-only baseline.", "outputs/baseline")
    run_trials(args, (M0,), "results", "metrics")


if __name__ == "__main__":
    main()
