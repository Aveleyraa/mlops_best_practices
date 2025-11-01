from __future__ import annotations

import typer

from .etl import run_etl
from .training import train_evaluate
from .utils import ensure_dirs, load_config, set_seeds, to_paths

app = typer.Typer(no_args_is_help=True)


@app.command()
def etl(cfg: str = typer.Option("config/config.yaml", "--cfg", help="Path to config YAML")) -> None:
    """Run ETL and write Parquet features."""
    conf = load_config(cfg)
    paths = to_paths(conf)
    ensure_dirs(paths)
    target = conf["training"]["target"]
    run_etl(str(paths.raw_csv), str(paths.processed_parquet), target=target)
    typer.echo(f"✅ ETL complete -> {paths.processed_parquet}")


@app.command()
def train(
    cfg: str = typer.Option("config/config.yaml", "--cfg", help="Path to config YAML"),
) -> None:
    """Train model and save artifact."""
    conf = load_config(cfg)
    paths = to_paths(conf)
    ensure_dirs(paths)
    set_seeds(conf["training"]["random_state"])
    res = train_evaluate(
        features_parquet=str(paths.processed_parquet),
        model_path=str(paths.model_path),
        target=conf["training"]["target"],
        test_size=float(conf["training"]["test_size"]),
        random_state=int(conf["training"]["random_state"]),
        model_name=str(conf["training"]["model"]),
        cfg=conf["training"],
    )
    typer.echo(f"✅ Model saved at: {res.model_path} | acc={res.acc:.3f} f1={res.f1:.3f}")


@app.command()
def evaluate(
    cfg: str = typer.Option("config/config.yaml", "--cfg", help="Path to config YAML"),
) -> None:
    """(Placeholder) Evaluate current model on hold-out or new data."""
    conf = load_config(cfg)
    paths = to_paths(conf)
    # In a real project, you'd load new data and compute metrics.
    typer.echo(f"ℹ️  Evaluation stub. Model at: {paths.model_path}")


if __name__ == "__main__":
    app()
