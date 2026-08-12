import pdb
import itertools
from sklearn import ensemble
from sklearn.metrics import r2_score
import numpy as np


def random_forest(x, y, n_estimators, max_depth, min_samples_split, min_samples_leaf, max_features, n_jobs=50):
    regr = ensemble.RandomForestRegressor(n_estimators=n_estimators, verbose=1, n_jobs=n_jobs, oob_score=True, max_depth=max_depth, min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf, max_features=max_features)
    regr.fit(x, y)
    return regr


# Define a custom activation function with a name
def custom_leaky_relu(x):
    from tensorflow import keras
    return keras.activations.leaky_relu(x, negative_slope=0.01)

def neural_network(x, y, hidden_units=(512, 256, 128, 64), dropout_rate=0., learning_rate=1e-3, batch_size=128, epochs=50, validation_split=0.1, output_layer='relu', verbose=1):
    from tensorflow.keras.models import Sequential
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers

    normalizer = layers.Normalization()
    normalizer.adapt(x)

    model = keras.Sequential()
    model.add(layers.Input(shape=(x.shape[1],)))
    model.add(normalizer)

    for units in hidden_units:
        model.add(layers.Dense(units, activation=custom_leaky_relu))
        model.add(layers.Dropout(dropout_rate))

    if output_layer == 'relu':
        # Output layer with ReLU to enforce non-negative predictions
        model.add(layers.Dense(1, activation='relu'))
    elif output_layer == 'linear':
        # Output layer with linear activation for regression
        model.add(layers.Dense(1, activation='linear'))
    else:
        raise ValueError("output_layer must be either 'relu' or 'linear'")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='mean_squared_error',  # Use 'mean_absolute_error' for robustness to outliers
        metrics=['mean_absolute_error']
    )

    # Define callbacks
    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_loss', # val_loss or loss
        patience=30,
        restore_best_weights=True,
        verbose=verbose
    )

    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='loss',  # quantity to track
        factor=0.9,  # multiply lr by this factor
        patience=5,  # epochs with no improvement before reducing
        verbose=verbose,  # prints a message whenever LR is reduced
        min_lr=5e-6  # (optional) floor on the learning rate
    )

    history = model.fit(
        x,
        y,
        batch_size=batch_size,
        epochs=epochs,
        validation_split=validation_split,
        callbacks=[early_stop, reduce_lr],
        verbose=verbose  # Shows progress bar with metrics each epoch
    )

    return model, history


def tune_neural_network(x, y, epochs: int = 200, validation_split: float = 0.1, verbose: int = 0, r2_good_enough=.99, output_layer='relu'):

    param_grid = {
        "hidden_units": [
            (32, 16, 8),
            (32, 16, 8, 4),
            (64, 32, 16, 8),
            (128, 64, 32, 16),
            (256, 128, 64),
            (512, 256, 128),
            (512, 256, 128, 64),
            (1024, 512, 256, 128),
            (1024, 512, 256, 128, 64),
            (2048, 1024, 512, 256, 128),
        ],
        "dropout_rate": [0, 0.1],
        "learning_rate": [1e-3],
        "batch_size": [512],
    }

    keys = list(param_grid.keys())

    combinations = list(itertools.product(*(param_grid[k] for k in keys)))

    best_val = float("inf")
    best_model = None
    best_params = None

    for idx, combo in enumerate(combinations, start=1):
        params = dict(zip(keys, combo))
        params['output_layer'] = output_layer
        print(f"[{idx}/{len(combinations)}] Testing {params}")

        model, history = neural_network(x, y, hidden_units=params.get("hidden_units"), dropout_rate=params.get("dropout_rate", 0.0), learning_rate=params.get("learning_rate", 1e-3), batch_size=params.get("batch_size", 128), epochs=epochs, validation_split=validation_split, output_layer=output_layer, verbose=verbose)
        current_val_loss = min(history.history['val_loss'])

        if not np.isfinite(current_val_loss):
            continue

        predicted = model.predict(x, verbose=0)
        r2 = r2_score(y, predicted)

        if current_val_loss < best_val and np.sum(predicted)>0.1:
            best_val = current_val_loss
            best_model = model
            best_params = params
            print(f"New best model found with val_loss: {best_val}")

        if r2 >= r2_good_enough:
            best_model = model
            print(f"Stopping early as r2 is above the threshold")
            break

    if best_model is None and output_layer=='relu':
        # try again with linear output layer
        return tune_neural_network(x, y, epochs, validation_split, verbose, r2_good_enough, output_layer='linear')

    print (f"Best parameters: {best_params}")
    print (f"Best validation loss: {best_val}")

    return best_model