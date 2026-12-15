# predict_async_limited.py
import argparse
import asyncio
import random
import zipfile
import zlib
from asyncio import to_thread
from pathlib import Path
from typing import Union

import numpy as np
import yaml

# Control how many files to load in parallel (tune for HPC)
MAX_CONCURRENT_FILE_LOADS = 50


async def async_iterdir(path: Path):
    """Run Path.iterdir() in a separate thread to avoid blocking."""
    return await to_thread(list, path.iterdir())


async def load_model(model_filename: Union[str, Path]):
    """Load a model from a pickle file in a thread."""
    return "mock_model"  # placeholder for actual model loading
    # try:
    #     return await asyncio.to_thread(
    #         lambda: pickle.load(open(model_filename, 'rb'))
    #     )
    # except (OSError, pickle.UnpicklingError) as e:
    #     print(f"⚠ Unable to load model from {model_filename}: {e}")
    #     return None


async def evaluate_npz_file(file: Path, model) -> float:
    """Evaluate a single .npz file and return its MSE."""
    try:
        data = await asyncio.to_thread(np.load, file)
        y_eval = data["y"]
    except (
        OSError,
        KeyError,
        EOFError,
        UnicodeDecodeError,
        zipfile.BadZipFile,
        zlib.error,
    ):
        # print(f" Skipping corrupt file {file}: {e}")
        return None

    if len(y_eval) == 0:
        return None

    # Uncomment for real model prediction
    # y_pred_eval = await asyncio.to_thread(model.predict, x_eval)
    # mse_eval = mean_squared_error(y_eval, y_pred_eval)
    mse_eval = random.random()  # placeholder
    return mse_eval


async def evaluate_simulation(sim_dir: Path, model):
    """Evaluate a single simulation directory; None when it has no output to score.

    A running sim's files may have been moved to train/ and val/ by train.py:
    with nothing to evaluate it is left unscored, not scored 0 (which is below
    any threshold and got the sim cancelled).
    """
    # tasks = []
    mses = []
    for file in sim_dir.iterdir():
        if file.is_file() and file.suffix == ".npz":
            # tasks.append(evaluate_npz_file(file, model, sem))
            mse = await evaluate_npz_file(file, model)
            mses.append(mse)

    # mses = await asyncio.gather(*tasks)
    mses = [m for m in mses if m is not None]
    return float(np.mean(mses)) if mses else None


async def predict(model_filename: str, sim_output_dir: str, output_file: str) -> None:
    """Run prediction on all available simulations asynchronously."""
    model = await load_model(model_filename)

    sim_output_dir = Path(sim_output_dir)
    results: dict[str, float] = {}

    # sem = None  #asyncio.Semaphore(MAX_CONCURRENT_FILE_LOADS)  # limit concurrency

    # tasks = []
    # eval_results = []
    for sim_dir in await async_iterdir(sim_output_dir):
        if not sim_dir.is_dir():
            continue

        files = [f.name for f in await async_iterdir(sim_dir)]
        if not files:
            continue
        sim_tag = sim_dir.name
        sim_dir = sim_output_dir / sim_tag
        if sim_dir.is_dir():
            # tasks.append((sim_tag, evaluate_simulation(sim_dir, model, sem)))
            score = await evaluate_simulation(sim_dir, model)
            if score is not None:  # unscored sims are not cancelled
                results[sim_tag] = score
    #
    #         eval_results.append(eval)

    # eval_results = [e for e in eval_results if e is not None]
    # # Run simulations concurrently
    # #eval_results = await asyncio.gather(*(task for _, task in tasks))
    # for (sim_tag, _), mse in zip(tasks, eval_results):
    #     results[sim_tag] = mse

    print(f"\nPrediction completed. Saving results to {output_file}")

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        yaml.dump(results, f, sort_keys=True)

    # await asyncio.to_thread(_write)
    # await asyncio.sleep(10)
    # print("\nExiting Prediction ...")
    # return


def main():
    global MAX_CONCURRENT_FILE_LOADS

    parser = argparse.ArgumentParser(
        description="Run predictions on simulation data (async + concurrency limit)."
    )
    parser.add_argument(
        "--model_filename", required=True, help="Path to model weights (pickle file)"
    )
    parser.add_argument(
        "--sim_output_dir", required=True, help="Path to simulation output data"
    )
    parser.add_argument(
        "--output_file", required=True, help="Path to save prediction results"
    )
    parser.add_argument(
        "--max_concurrent",
        type=int,
        default=MAX_CONCURRENT_FILE_LOADS,
        help="Max concurrent file loads",
    )
    args = parser.parse_args()

    MAX_CONCURRENT_FILE_LOADS = args.max_concurrent

    asyncio.run(predict(args.model_filename, args.sim_output_dir, args.output_file))


if __name__ == "__main__":
    main()
