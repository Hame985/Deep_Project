"""Generic Keras training loop: best epoch chosen on VALIDATION loss only."""
import time

from tensorflow.keras.callbacks import CSVLogger, ModelCheckpoint
from tensorflow.keras.models import load_model


def fit_and_load_best(model, x_train, y_train, x_val, y_val, cfg, run_dir):
    """Trains, writes run_dir/history.csv, keeps best (lowest val_loss) run_dir/model.keras.
    Returns (best_model, seconds)."""
    model_path = run_dir / "model.keras"
    callbacks = [
        ModelCheckpoint(model_path, monitor="val_loss", save_best_only=True, verbose=0),
        CSVLogger(run_dir / "history.csv"),
    ]
    start = time.perf_counter()
    model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=cfg.epochs,
              batch_size=cfg.batch_size, callbacks=callbacks, shuffle=True, verbose=cfg.verbose)
    seconds = time.perf_counter() - start
    return load_model(model_path), seconds
