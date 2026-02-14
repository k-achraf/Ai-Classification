import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from typing import Tuple, Optional


class SleepDetectionCNN:
    """
    Custom CNN model for binary sleep/awake classification.
    Built from scratch without pretrained models.
    """

    def __init__(
        self,
        input_shape: Tuple[int, int, int] = (128, 128, 3),
        dropout_rate: float = 0.5,
        l2_reg: float = 0.001
    ):
        """
        Initialize the Sleep Detection CNN model.

        Args:
            input_shape: Input tensor shape (height, width, channels)
            dropout_rate: Dropout rate for regularization
            l2_reg: L2 regularization factor
        """
        self.input_shape = input_shape
        self.dropout_rate = dropout_rate
        self.l2_reg = l2_reg
        self.model = self._build_model()

    def _build_model(self) -> keras.Model:
        """
        Build the CNN architecture from scratch.

        Architecture:
        - 4 convolutional blocks with increasing filter depth
        - Each block: Conv2D -> BatchNorm -> ReLU -> MaxPool -> Dropout
        - Dense layers with dropout for classification
        - Sigmoid activation for binary classification
        """
        inputs = keras.Input(shape=self.input_shape, name='input_layer')

        x = inputs

        x = self._conv_block(
            x,
            filters=32,
            kernel_size=3,
            pool_size=2,
            dropout_rate=self.dropout_rate * 0.5,
            block_name='block1'
        )

        x = self._conv_block(
            x,
            filters=64,
            kernel_size=3,
            pool_size=2,
            dropout_rate=self.dropout_rate * 0.6,
            block_name='block2'
        )

        x = self._conv_block(
            x,
            filters=128,
            kernel_size=3,
            pool_size=2,
            dropout_rate=self.dropout_rate * 0.7,
            block_name='block3'
        )

        x = self._conv_block(
            x,
            filters=256,
            kernel_size=3,
            pool_size=2,
            dropout_rate=self.dropout_rate,
            block_name='block4'
        )

        x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)

        x = layers.Dense(
            512,
            activation='relu',
            kernel_regularizer=keras.regularizers.l2(self.l2_reg),
            name='dense_1'
        )(x)
        x = layers.BatchNormalization(name='batchnorm_dense_1')(x)
        x = layers.Dropout(self.dropout_rate, name='dropout_dense_1')(x)

        x = layers.Dense(
            256,
            activation='relu',
            kernel_regularizer=keras.regularizers.l2(self.l2_reg),
            name='dense_2'
        )(x)
        x = layers.BatchNormalization(name='batchnorm_dense_2')(x)
        x = layers.Dropout(self.dropout_rate * 0.5, name='dropout_dense_2')(x)

        outputs = layers.Dense(
            1,
            activation='sigmoid',
            name='output'
        )(x)

        model = keras.Model(inputs=inputs, outputs=outputs, name='SleepDetectionCNN')
        return model

    def _conv_block(
        self,
        x: keras.layers.Layer,
        filters: int,
        kernel_size: int,
        pool_size: int,
        dropout_rate: float,
        block_name: str
    ) -> keras.layers.Layer:
        """
        Build a convolutional block.

        Args:
            x: Input tensor
            filters: Number of filters in Conv2D
            kernel_size: Size of convolution kernel
            pool_size: Size of pooling window
            dropout_rate: Dropout rate
            block_name: Name prefix for layers

        Returns:
            Output tensor after conv block
        """
        x = layers.Conv2D(
            filters=filters,
            kernel_size=kernel_size,
            padding='same',
            kernel_regularizer=keras.regularizers.l2(self.l2_reg),
            name=f'{block_name}_conv'
        )(x)
        x = layers.BatchNormalization(name=f'{block_name}_batchnorm')(x)
        x = layers.ReLU(name=f'{block_name}_relu')(x)
        x = layers.MaxPooling2D(pool_size=pool_size, name=f'{block_name}_maxpool')(x)
        x = layers.Dropout(dropout_rate, name=f'{block_name}_dropout')(x)

        return x

    def compile_model(
        self,
        learning_rate: float = 0.001,
        optimizer: Optional[keras.optimizers.Optimizer] = None
    ):
        """
        Compile the model with optimizer, loss function, and metrics.

        Args:
            learning_rate: Learning rate for optimizer
            optimizer: Custom optimizer (optional)
        """
        if optimizer is None:
            optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

        self.model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall'),
                keras.metrics.AUC(name='auc')
            ]
        )

    def summary(self) -> str:
        """
        Get model summary as string.

        Returns:
            Model summary
        """
        self.model.summary()
        return str(self.model.summary())

    def get_model(self) -> keras.Model:
        """
        Get the compiled Keras model.

        Returns:
            Compiled Keras model
        """
        return self.model

    def count_parameters(self) -> Tuple[int, int]:
        """
        Count total and trainable parameters.

        Returns:
            Tuple of (total_params, trainable_params)
        """
        total_params = self.model.count_params()
        trainable_params = sum(
            [tf.size(w).numpy() for w in self.model.trainable_weights]
        )
        return total_params, trainable_params


def create_sleep_detection_model(
    input_shape: Tuple[int, int, int] = (128, 128, 3),
    dropout_rate: float = 0.5,
    l2_reg: float = 0.001,
    learning_rate: float = 0.001
) -> keras.Model:
    """
    Factory function to create and compile the sleep detection model.

    Args:
        input_shape: Input tensor shape
        dropout_rate: Dropout rate for regularization
        l2_reg: L2 regularization factor
        learning_rate: Learning rate for optimizer

    Returns:
        Compiled Keras model ready for training
    """
    model_builder = SleepDetectionCNN(
        input_shape=input_shape,
        dropout_rate=dropout_rate,
        l2_reg=l2_reg
    )
    model_builder.compile_model(learning_rate=learning_rate)
    return model_builder.get_model()


if __name__ == '__main__':
    model = create_sleep_detection_model()
    model.summary()
    total_params, trainable_params = SleepDetectionCNN().count_parameters()
    print(f'\nTotal Parameters: {total_params:,}')
    print(f'Trainable Parameters: {trainable_params:,}')
