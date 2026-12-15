# train_async.py
import argparse
import asyncio
import pickle
import random
import shutil
from asyncio import to_thread
from pathlib import Path

import numpy as np

VAL_SPLIT = 0.5
MIN_TRAIN_SIZE = 1  # sim directories with output needed before training
MAX_TRAIN_FILES = 10  # training files loaded per run, to keep it short
MIN_NUM_TO_PREDICT = 1


async def async_iterdir(path: Path):
    """Run Path.iterdir() in a separate thread to avoid blocking."""
    return await to_thread(list, path.iterdir())


async def check_sim_dir(sim_output_dir: Path):
    """True once at least MIN_TRAIN_SIZE sim directories hold an output file."""
    count = 0
    for sim_dir in await async_iterdir(sim_output_dir):
        if not sim_dir.is_dir():
            continue
        if any(f.suffix == ".npz" for f in await async_iterdir(sim_dir)):
            count += 1
            if count >= MIN_TRAIN_SIZE:
                return True
    return False


async def data_loading(sim_output_dir: Path, train_dir: Path, val_dir: Path):
    await asyncio.to_thread(train_dir.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(val_dir.mkdir, parents=True, exist_ok=True)

    for sim_dir in await async_iterdir(sim_output_dir):
        if not sim_dir.is_dir():
            continue

        files = [f.name for f in await async_iterdir(sim_dir) if f.suffix == ".npz"]
        if not files:
            continue

        random.shuffle(files)
        val_subset = int(len(files) * VAL_SPLIT)
        train_files = files[val_subset:]
        val_files = files[:val_subset]

        # Move files asynchronously (threaded because shutil is blocking)
        for filename in train_files:
            try:
                await to_thread(shutil.move, sim_dir / filename, train_dir / filename)
            except FileNotFoundError:
                pass
        for filename in val_files:
            try:
                await to_thread(shutil.move, sim_dir / filename, val_dir / filename)
            except FileNotFoundError:
                pass


async def train(
    model_filename="model.pkl",
    sim_output_dir="sim_output",
    train_dir="train_data",
    val_dir="val_data",
):

    train_dir = Path(train_dir)
    print(f"Training directory: {train_dir} {val_dir}")
    val_dir = Path(val_dir)
    sim_output_dir = Path(sim_output_dir)

    while True:
        data_ready = await check_sim_dir(sim_output_dir)
        if data_ready:
            break
        # If sim_output_dir is empty but train_dir or val_dir already has data
        # from a previous training iteration, proceed rather than waiting forever
        # for new simulation outputs that may never arrive.
        existing_train = await to_thread(list, train_dir.glob("*.npz"))
        existing_val = await to_thread(list, val_dir.glob("*.npz"))
        if existing_train or existing_val:
            break
        await asyncio.sleep(1)

    await data_loading(sim_output_dir, train_dir, val_dir)

    try:
        model = await to_thread(pickle.load, open(model_filename, "rb"))
    except Exception:
        try:
            from sklearn.linear_model import LinearRegression

            model = LinearRegression()
        except Exception:
            return "No model could be created"

    X_all, y_all = [], []

    for file in await async_iterdir(train_dir):
        # Avoid long iteration when there are many files: stop once enough
        # files are loaded (the check used to run before the first load, so
        # with MIN_TRAIN_SIZE = 1 nothing was ever loaded and no model fitted).
        if len(X_all) >= MAX_TRAIN_FILES:
            break
        if file.is_file() and file.suffix == ".npz":
            print(f"Using data from {file} for training")
            try:
                data = await to_thread(np.load, file)
                X_labeled = data["x"]
                y_labeled = data["y"]
                X_all.append(X_labeled)
                y_all.append(y_labeled)
            except Exception as e:
                print(f"Skipping {file}: {e}")

    if y_all:
        X_combined = np.concatenate(X_all, axis=0)
        y_combined = np.concatenate(y_all, axis=0)
        if len(y_combined) > MIN_NUM_TO_PREDICT:
            try:
                await to_thread(model.fit, X_combined, y_combined)
                await to_thread(pickle.dump, model, open(model_filename, "wb"))
                print(f"Model saved to {model_filename}")
            except Exception:
                pass

    # Run this to extend execution time
    i = 0
    for _ in range(1000):
        i += 1
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Async Training Script")
    parser.add_argument(
        "--model_filename", type=str, help="Path to store model weights"
    )
    parser.add_argument("--train_dir", type=str, help="Path to training data")
    parser.add_argument(
        "--sim_output_dir", type=str, help="Path to simulation output data"
    )
    parser.add_argument("--val_dir", type=str, help="Path to validation data")

    args = parser.parse_args()
    asyncio.run(
        train(args.model_filename, args.sim_output_dir, args.train_dir, args.val_dir)
    )
