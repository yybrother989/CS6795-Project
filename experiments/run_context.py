from contextual_memory.embeddings import encode_texts
from contextual_memory.evaluation import evaluate
from contextual_memory.retrieval import ABLATION, M0, M1, M2, experiment_texts
from contextual_memory.schema import load_cases

from experiments.plot_results import plot_ablation, plot_condition_margins, plot_model_comparison
from experiments.runner import arguments, write_results


def main() -> None:
    args = arguments("Run the full retrieval experiment and generate figures.")
    cases = load_cases(args.cases)
    models = (M0, M1, M2)
    embeddings = encode_texts(experiment_texts(cases, models))

    results = evaluate(cases, models, embeddings)
    metrics = write_results(results, args.output_dir, "results", "metrics")
    ablation = evaluate(cases, ABLATION, embeddings)
    ablation_metrics = write_results(ablation, args.output_dir, "ablation", "ablation_metrics")

    figures = args.output_dir / "figures"
    plot_condition_margins(metrics, figures / "condition_mean_margin.png")
    plot_ablation(ablation_metrics, figures / "context_weight_delta_margin.png")
    plot_model_comparison(metrics, figures / "model_comparison.png")


if __name__ == "__main__":
    main()
