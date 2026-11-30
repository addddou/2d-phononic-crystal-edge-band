"""Stage 2: Constraint-preserving ResMLP surrogate and derivative-aware loss (Keras 3 / TF 2)."""

from __future__ import annotations

import keras
from keras import layers
import tensorflow as tf


@keras.saving.register_keras_serializable(package="band2d")
class MonotonicReconstruction(layers.Layer):
    """Reconstruct strictly increasing 25-point dispersion from (z_0, z_1..z_24) (Eqs. 9-11)."""

    def __init__(self, f_off: float, f_scale: float, eps_f: float = 1e-6, **kwargs):
        super().__init__(**kwargs)
        self.f_off = float(f_off)
        self.f_scale = float(f_scale)
        self.eps_f = float(eps_f)

    def call(self, z: tf.Tensor) -> tf.Tensor:
        z0 = z[:, :1]
        z_inc = z[:, 1:]
        f1 = self.f_off + self.f_scale * z0
        df = self.f_scale * tf.nn.softplus(z_inc) + self.eps_f
        f_rest = f1 + tf.cumsum(df, axis=1)
        return tf.concat([f1, f_rest], axis=1)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update(
            {
                "f_off": self.f_off,
                "f_scale": self.f_scale,
                "eps_f": self.eps_f,
            }
        )
        return config


@keras.saving.register_keras_serializable(package="band2d")
class DerivativeAwareLoss(keras.losses.Loss):
    """Composite loss L = L_f + 0.5 * L_df + 0.2 * L_d2f (Eqs. 12-15)."""

    def __init__(
        self,
        sigma_f: float,
        sigma_df: float,
        sigma_d2f: float,
        w_df: float = 0.5,
        w_d2f: float = 0.2,
        name: str = "derivative_aware_loss",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.sigma_f = float(sigma_f)
        self.sigma_df = float(sigma_df)
        self.sigma_d2f = float(sigma_d2f)
        self.w_df = float(w_df)
        self.w_d2f = float(w_d2f)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)

        l_f = tf.reduce_mean(tf.square((y_pred - y_true) / self.sigma_f), axis=-1)

        dy_true = y_true[:, 1:] - y_true[:, :-1]
        dy_pred = y_pred[:, 1:] - y_pred[:, :-1]
        l_df = tf.reduce_mean(tf.square((dy_pred - dy_true) / self.sigma_df), axis=-1)

        d2y_true = dy_true[:, 1:] - dy_true[:, :-1]
        d2y_pred = dy_pred[:, 1:] - dy_pred[:, :-1]
        l_d2f = tf.reduce_mean(tf.square((d2y_pred - d2y_true) / self.sigma_d2f), axis=-1)

        return l_f + self.w_df * l_df + self.w_d2f * l_d2f

    def get_config(self) -> dict:
        config = super().get_config()
        config.update(
            {
                "sigma_f": self.sigma_f,
                "sigma_df": self.sigma_df,
                "sigma_d2f": self.sigma_d2f,
                "w_df": self.w_df,
                "w_d2f": self.w_d2f,
            }
        )
        return config


def build_resmlp_surrogate(
    n_inputs: int = 21,
    n_outputs: int = 25,
    width: int = 256,
    num_blocks: int = 6,
    f_off: float = 0.0,
    f_scale: float = 1.0,
    eps_f: float = 1e-6,
    name: str = "constraint_preserving_resmlp",
) -> keras.Model:
    """Build the constraint-preserving 6-block pre-norm ResMLP (Section 3.1-3.2, Fig. 2)."""
    inputs = keras.Input(shape=(n_inputs,), name="s_norm")

    h = layers.Dense(width, name="in_proj")(inputs)
    h = layers.LayerNormalization(epsilon=1e-6, name="in_ln")(h)
    h = layers.Activation("silu", name="in_silu")(h)

    for idx in range(num_blocks):
        x = layers.LayerNormalization(epsilon=1e-6, name=f"block_{idx}_ln")(h)
        x = layers.Dense(width, name=f"block_{idx}_fc1")(x)
        x = layers.Activation("silu", name=f"block_{idx}_silu")(x)
        x = layers.Dense(width, name=f"block_{idx}_fc2")(x)
        h = layers.Add(name=f"block_{idx}_add")([h, x])

    h = layers.LayerNormalization(epsilon=1e-6, name="out_ln")(h)
    h = layers.Activation("silu", name="out_silu")(h)
    z = layers.Dense(n_outputs, name="out_head")(h)

    outputs = MonotonicReconstruction(f_off=f_off, f_scale=f_scale, eps_f=eps_f, name="monotonic_f")(z)
    return keras.Model(inputs=inputs, outputs=outputs, name=name)
