"""Запуск четырёх SASRec-голов на Amazon и MovieLens 1M.

Пример: python run_all_4_ablation_sasrec_experiments.py --dataset movielens
Интерпретатор для прогонов ищется в ../../.venv относительно этого файла.
Для каждой комбинации модели, датасета и размера выборки пишутся JSON-история,
лог и NPZ с геометрией лучших по валидации весов (Z, D и метрики качества).
"""

import argparse
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
SEED = 1
MAXLEN = 30
DIM = 32


@dataclass(frozen=True)
class Model:
    name: str
    script: str
    needs_curvature: bool


@dataclass(frozen=True)
class Dataset:
    label: str
    dataset_type: str
    dir_name: str
    category: str
    curvatures: tuple      # по одному значению на каждый размер выборки


@dataclass(frozen=True)
class Sample:
    users: int
    items: int


MODELS = [
    Model("euclidean_distance_sasrec", "run_euclidean_distance_sasrec.py",
          needs_curvature=False),
    Model("poincare_distance_sasrec", "run_poincare_distance_sasrec.py",
          needs_curvature=True),
    Model("euclidean_on_ball_sasrec", "run_euclidean_on_ball_sasrec.py",
          needs_curvature=True),
    Model("euclidean_mlr_bce_sasrec", "run_euclidean_mlr_bce_sasrec.py",
          needs_curvature=False),
]

DATASETS = [
    Dataset("amazon_beauty", "amazon", "amazon", "Beauty_and_Personal_Care",
            (0.0107, 0.0120, 0.0145)),
    Dataset("amazon_arts_crafts_and_sewing", "amazon", "amazon", "Arts_Crafts_and_Sewing",
            (0.0108, 0.0124, 0.0189)),
    Dataset("amazon_grocery_and_gourmet_food", "amazon", "amazon", "Grocery_and_Gourmet_Food",
            (0.0087, 0.0116, 0.0222)),
    Dataset("amazon_office_products", "amazon", "amazon", "Office_Products",
            (0.0096, 0.0176, 0.0398)),
    Dataset("movielens_1m", "movielens", "ml-1m", "",
            (0.0053, 0.0063, 0.0074)),
]

SAMPLES = [
    Sample(300, 800),
    Sample(1000, 1200),
    Sample(3000, 2500),
]

def find_python(base_dir: Path) -> Path:
    venv = (base_dir / ".." / ".." / ".venv").resolve()
    for candidate in (venv / "Scripts" / "python.exe", venv / "bin" / "python"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Не найден интерпретатор Python в {venv}")


def get_help(python: Path, script: str) -> str:
    result = subprocess.run(
        [str(python), script, "--help"],
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(f"Не удалось получить --help от {script}:\n{result.stderr}")
    return result.stdout + result.stderr


def require_option(help_text: str, option: str, script: str) -> None:
    if not re.search(re.escape(option) + r"(?![\w-])", help_text):
        raise RuntimeError(f"В --help файла {script} нет параметра {option}")


def build_command(python: Path, model: Model, dataset: Dataset,
                  sample: Sample, curvature: float, history: Path) -> list:
    cmd = [
        str(python), model.script,
        "--dataset-type", dataset.dataset_type,
        "--dataset-dir-name", dataset.dir_name,
        "--max-users", str(sample.users),
        "--max-items", str(sample.items),
        "--maxlen", str(MAXLEN),
        "--hidden-units", str(DIM),
        "--head-dim", str(DIM),
        "--seed", str(SEED),
        "--history-path", str(history),
        "--geometry-path", str(history.with_suffix(".npz")),
    ]
    if dataset.category:
        cmd += ["--category", dataset.category]
    if model.needs_curvature:
        cmd += ["--curvature", str(curvature)]
    return cmd


def run_one(python: Path, model: Model, dataset: Dataset,
            sample: Sample, curvature: float, out_dir: Path, dry_run: bool) -> None:
    stem = (f"{model.name}_history_{sample.users}x{sample.items}"
            f"_maxlen{MAXLEN}_hidden{DIM}_head{DIM}_seed{SEED}_for_geom")
    if model.needs_curvature:
        stem += f"_c{curvature:.4f}"
    history = out_dir / f"{stem}.json"
    log = out_dir / f"{stem}.log"

    cmd = build_command(python, model, dataset, sample, curvature, history)
    if dry_run:
        print(subprocess.list2cmdline(cmd))
        return

    print(f"START {dataset.label} {sample.users}/{sample.items} {model.name}", flush=True)
    with log.open("w", encoding="utf-8") as log_file:
        result = subprocess.run(cmd, cwd=BASE_DIR, stdout=log_file, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f"Прогон завершился с ошибкой. Лог: {log}")
    geometry = history.with_suffix(".npz")
    if not geometry.is_file():
        raise RuntimeError(f"Прогон не сохранил геометрию: {geometry}. Лог: {log}")
    print(f"DONE  {history}", flush=True)
    print(f"NPZ   {geometry}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", default="all",
        choices=("all", "amazon", "movielens", *(dataset.label for dataset in DATASETS)),
        help="Набор датасетов или один конкретный датасет (по умолчанию: all)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Показать команды без запуска")
    args = parser.parse_args()
    python = find_python(BASE_DIR)
    datasets = [dataset for dataset in DATASETS if args.dataset in
                ("all", dataset.dataset_type, dataset.label)]

    for model in MODELS:
        help_text = get_help(python, model.script)
        for option in ("--dataset-type", "--dataset-dir-name", "--maxlen",
                       "--hidden-units", "--head-dim", "--history-path",
                       "--geometry-path"):
            require_option(help_text, option, model.script)
        if model.needs_curvature:
            require_option(help_text, "--curvature", model.script)

        for dataset in datasets:
            out_dir = BASE_DIR / f"{model.name}_results" / dataset.label
            if not args.dry_run:
                out_dir.mkdir(parents=True, exist_ok=True)

            for sample, curvature in zip(SAMPLES, dataset.curvatures):
                run_one(python, model, dataset, sample, curvature, out_dir, args.dry_run)


if __name__ == "__main__":
    main()
