import tensorflow as tf
import numpy as np
from typing import Tuple, Optional, Dict, List


class DataAugmentation:
    
    def __init__(
        self,
        rotation_range: float = 15.0,
        zoom_range: Tuple[float, float] = (0.9, 1.1),
        width_shift_range: float = 0.1,
        height_shift_range: float = 0.1,
        horizontal_flip: bool = True,
        vertical_flip: bool = False,
        brightness_range: Tuple[float, float] = (0.8, 1.2),
        contrast_range: Tuple[float, float] = (0.8, 1.2),
        saturation_range: Tuple[float, float] = (0.8, 1.2),
        hue_range: float = 0.05,
        gaussian_noise: bool = False,
        noise_std: float = 0.01,
        cutout: bool = False,
        cutout_size: int = 16,
        mixup: bool = False,
        mixup_alpha: float = 0.2,
        random_seed: int = 42
    ):
        self.rotation_range = rotation_range
        self.zoom_range = zoom_range
        self.width_shift_range = width_shift_range
        self.height_shift_range = height_shift_range
        self.horizontal_flip = horizontal_flip
        self.vertical_flip = vertical_flip
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.saturation_range = saturation_range
        self.hue_range = hue_range
        self.gaussian_noise = gaussian_noise
        self.noise_std = noise_std
        self.cutout = cutout
        self.cutout_size = cutout_size
        self.mixup = mixup
        self.mixup_alpha = mixup_alpha
        self.random_seed = random_seed
        
        tf.random.set_seed(random_seed)
    
    def rotate(self, image: tf.Tensor) -> tf.Tensor:
        angle = tf.random.uniform([], -self.rotation_range, self.rotation_range)
        angle_rad = angle * np.pi / 180.0
        
        image_shape = tf.shape(image)
        height = tf.cast(image_shape[0], tf.float32)
        width = tf.cast(image_shape[1], tf.float32)
        
        center_x = width / 2.0
        center_y = height / 2.0
        
        cos_theta = tf.cos(angle_rad)
        sin_theta = tf.sin(angle_rad)
        
        x_coords = tf.range(width) - center_x
        y_coords = tf.range(height) - center_y
        
        x_mesh, y_mesh = tf.meshgrid(x_coords, y_coords)
        
        x_new = cos_theta * x_mesh - sin_theta * y_mesh + center_x
        y_new = sin_theta * x_mesh + cos_theta * y_mesh + center_y
        
        x_new = tf.clip_by_value(x_new, 0.0, width - 1.0)
        y_new = tf.clip_by_value(y_new, 0.0, height - 1.0)
        
        x0 = tf.cast(tf.floor(x_new), tf.int32)
        x1 = tf.cast(tf.math.ceil(x_new), tf.int32)
        y0 = tf.cast(tf.floor(y_new), tf.int32)
        y1 = tf.cast(tf.math.ceil(y_new), tf.int32)
        
        x0 = tf.clip_by_value(x0, 0, tf.cast(width, tf.int32) - 1)
        x1 = tf.clip_by_value(x1, 0, tf.cast(width, tf.int32) - 1)
        y0 = tf.clip_by_value(y0, 0, tf.cast(height, tf.int32) - 1)
        y1 = tf.clip_by_value(y1, 0, tf.cast(height, tf.int32) - 1)
        
        x_alpha = x_new - tf.cast(x0, tf.float32)
        y_alpha = y_new - tf.cast(y0, tf.float32)
        
        indices_y0_x0 = tf.stack([y0, x0], axis=-1)
        indices_y0_x1 = tf.stack([y0, x1], axis=-1)
        indices_y1_x0 = tf.stack([y1, x0], axis=-1)
        indices_y1_x1 = tf.stack([y1, x1], axis=-1)
        
        image_y0_x0 = tf.gather_nd(image, indices_y0_x0)
        image_y0_x1 = tf.gather_nd(image, indices_y0_x1)
        image_y1_x0 = tf.gather_nd(image, indices_y1_x0)
        image_y1_x1 = tf.gather_nd(image, indices_y1_x1)
        
        image_interp_x0 = image_y0_x0 * (1.0 - x_alpha) + image_y0_x1 * x_alpha
        image_interp_x1 = image_y1_x0 * (1.0 - x_alpha) + image_y1_x1 * x_alpha
        image_final = image_interp_x0 * (1.0 - y_alpha) + image_interp_x1 * y_alpha
        
        return image_final
    
    def zoom(self, image: tf.Tensor) -> tf.Tensor:
        zoom_factor = tf.random.uniform([], self.zoom_range[0], self.zoom_range[1])
        
        image_shape = tf.shape(image)
        height = tf.cast(image_shape[0], tf.int32)
        width = tf.cast(image_shape[1], tf.int32)
        
        new_height = tf.cast(tf.cast(height, tf.float32) / zoom_factor, tf.int32)
        new_width = tf.cast(tf.cast(width, tf.float32) / zoom_factor, tf.int32)
        
        new_height = tf.maximum(new_height, 1)
        new_width = tf.maximum(new_width, 1)
        
        image_cropped = tf.image.crop_to_bounding_box(
            image,
            (height - new_height) // 2,
            (width - new_width) // 2,
            new_height,
            new_width
        )
        
        image_zoomed = tf.image.resize(image_cropped, [height, width], method='bilinear')
        
        return image_zoomed
    
    def shift(self, image: tf.Tensor) -> tf.Tensor:
        image_shape = tf.shape(image)
        height = tf.cast(image_shape[0], tf.float32)
        width = tf.cast(image_shape[1], tf.float32)
        
        dx = tf.random.uniform([], -self.width_shift_range, self.width_shift_range) * width
        dy = tf.random.uniform([], -self.height_shift_range, self.height_shift_range) * height
        
        dx_int = tf.cast(tf.round(dx), tf.int32)
        dy_int = tf.cast(tf.round(dy), tf.int32)
        
        padding_top = tf.maximum(dy_int, 0)
        padding_bottom = tf.maximum(-dy_int, 0)
        padding_left = tf.maximum(dx_int, 0)
        padding_right = tf.maximum(-dx_int, 0)
        
        padded_image = tf.pad(
            image,
            [[padding_top, padding_bottom], [padding_left, padding_right], [0, 0]],
            mode='REFLECT'
        )
        
        cropped_image = tf.image.crop_to_bounding_box(
            padded_image,
            padding_top,
            padding_left,
            image_shape[0],
            image_shape[1]
        )
        
        return cropped_image
    
    def flip(self, image: tf.Tensor) -> tf.Tensor:
        if self.horizontal_flip and tf.random.uniform([]) > 0.5:
            image = tf.image.flip_left_right(image)
        
        if self.vertical_flip and tf.random.uniform([]) > 0.5:
            image = tf.image.flip_up_down(image)
        
        return image
    
    def color_jitter(self, image: tf.Tensor) -> tf.Tensor:
        image = tf.image.random_brightness(image, max_delta=self.brightness_range[1] - 1.0)
        image = tf.clip_by_value(image, 0.0, 1.0)
        
        if self.contrast_range != (1.0, 1.0):
            image = tf.image.random_contrast(
                image,
                lower=self.contrast_range[0],
                upper=self.contrast_range[1]
            )
            image = tf.clip_by_value(image, 0.0, 1.0)
        
        if self.saturation_range != (1.0, 1.0):
            image = tf.image.random_saturation(
                image,
                lower=self.saturation_range[0],
                upper=self.saturation_range[1]
            )
            image = tf.clip_by_value(image, 0.0, 1.0)
        
        if self.hue_range > 0:
            image = tf.image.random_hue(image, max_delta=self.hue_range)
            image = tf.clip_by_value(image, 0.0, 1.0)
        
        return image
    
    def add_gaussian_noise(self, image: tf.Tensor) -> tf.Tensor:
        noise = tf.random.normal(tf.shape(image), mean=0.0, stddev=self.noise_std)
        noisy_image = image + noise
        noisy_image = tf.clip_by_value(noisy_image, 0.0, 1.0)
        return noisy_image
    
    def cutout_augment(self, image: tf.Tensor) -> tf.Tensor:
        image_shape = tf.shape(image)
        height = image_shape[0]
        width = image_shape[1]
        
        cutout_h = tf.minimum(self.cutout_size, height)
        cutout_w = tf.minimum(self.cutout_size, width)
        
        y = tf.random.uniform([], 0, height - cutout_h, dtype=tf.int32)
        x = tf.random.uniform([], 0, width - cutout_w, dtype=tf.int32)
        
        mask = tf.ones_like(image)
        mask = tf.tensor_scatter_nd_update(
            mask,
            [[y, x, c] for y in range(y, y + cutout_h) 
                   for x in range(x, x + cutout_w) 
                   for c in range(3)],
            tf.zeros([cutout_h, cutout_w, 3])
        )
        
        cutout_image = image * mask
        return cutout_image
    
    def mixup_augment(
        self,
        image: tf.Tensor,
        label: tf.Tensor,
        image2: tf.Tensor,
        label2: tf.Tensor
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        lam = tf.random.beta(self.mixup_alpha, self.mixup_alpha)
        
        mixed_image = lam * image + (1 - lam) * image2
        mixed_label = lam * label + (1 - lam) * label2
        
        return mixed_image, mixed_label
    
    def __call__(self, image: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        augment_order = []
        
        if self.rotation_range > 0:
            augment_order.append(self.rotate)
        if self.zoom_range != (1.0, 1.0):
            augment_order.append(self.zoom)
        if self.width_shift_range > 0 or self.height_shift_range > 0:
            augment_order.append(self.shift)
        if self.horizontal_flip or self.vertical_flip:
            augment_order.append(self.flip)
        
        if tf.random.uniform([]) > 0.5:
            augment_order.reverse()
        
        for augment_fn in augment_order:
            image = augment_fn(image)
        
        image = self.color_jitter(image)
        
        if self.gaussian_noise:
            image = self.add_gaussian_noise(image)
        
        if self.cutout:
            image = self.cutout_augment(image)
        
        image = tf.clip_by_value(image, 0.0, 1.0)
        
        return image, label


class AdvancedAugmentationPipeline:
    
    def __init__(
        self,
        augmentation_config: Optional[Dict] = None,
        random_seed: int = 42
    ):
        if augmentation_config is None:
            augmentation_config = {
                'rotation_range': 15.0,
                'zoom_range': (0.9, 1.1),
                'width_shift_range': 0.1,
                'height_shift_range': 0.1,
                'horizontal_flip': True,
                'brightness_range': (0.8, 1.2),
                'contrast_range': (0.8, 1.2),
                'saturation_range': (0.8, 1.2),
                'hue_range': 0.05,
                'gaussian_noise': False,
                'cutout': False,
                'mixup': False
            }
        
        self.augmentor = DataAugmentation(**augmentation_config, random_seed=random_seed)
        self.random_seed = random_seed
    
    def get_augmented_dataset(
        self,
        dataset: tf.data.Dataset,
        mixup: bool = False
    ) -> tf.data.Dataset:
        if mixup:
            return self._apply_mixup(dataset)
        else:
            return dataset.map(
                self.augmentor,
                num_parallel_calls=tf.data.AUTOTUNE
            )
    
    def _apply_mixup(self, dataset: tf.data.Dataset) -> tf.data.Dataset:
        dataset_1 = dataset
        dataset_2 = dataset.shuffle(buffer_size=10000, seed=self.random_seed + 1)
        
        zipped_dataset = tf.data.Dataset.zip((dataset_1, dataset_2))
        
        def mixup_wrapper(data1, data2):
            image1, label1 = data1
            image2, label2 = data2
            return self.augmentor.mixup_augment(image1, label1, image2, label2)
        
        mixed_dataset = zipped_dataset.map(
            mixup_wrapper,
            num_parallel_calls=tf.data.AUTOTUNE
        )
        
        return mixed_dataset
    
    def visualize_augmentations(
        self,
        image: np.ndarray,
        num_examples: int = 8
    ) -> np.ndarray:
        image_tensor = tf.convert_to_tensor(image, dtype=tf.float32)
        if image_tensor.max() > 1.0:
            image_tensor = image_tensor / 255.0
        label = tf.constant(0.0)
        
        augmented_images = []
        augmented_images.append(image_tensor.numpy())
        
        for _ in range(num_examples - 1):
            aug_image, _ = self.augmentor(image_tensor, label)
            augmented_images.append(aug_image.numpy())
        
        return np.array(augmented_images)


def get_training_augmentation() -> DataAugmentation:
    return DataAugmentation(
        rotation_range=15.0,
        zoom_range=(0.9, 1.1),
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        brightness_range=(0.8, 1.2),
        contrast_range=(0.8, 1.2),
        saturation_range=(0.8, 1.2),
        hue_range=0.05,
        gaussian_noise=False,
        cutout=False,
        random_seed=42
    )


def get_light_augmentation() -> DataAugmentation:
    return DataAugmentation(
        rotation_range=5.0,
        zoom_range=(0.95, 1.05),
        width_shift_range=0.05,
        height_shift_range=0.05,
        horizontal_flip=True,
        brightness_range=(0.9, 1.1),
        contrast_range=(0.9, 1.1),
        saturation_range=(0.9, 1.1),
        hue_range=0.02,
        gaussian_noise=False,
        cutout=False,
        random_seed=42
    )


def get_heavy_augmentation() -> DataAugmentation:
    return DataAugmentation(
        rotation_range=30.0,
        zoom_range=(0.8, 1.2),
        width_shift_range=0.15,
        height_shift_range=0.15,
        horizontal_flip=True,
        brightness_range=(0.7, 1.3),
        contrast_range=(0.7, 1.3),
        saturation_range=(0.7, 1.3),
        hue_range=0.1,
        gaussian_noise=True,
        noise_std=0.01,
        cutout=True,
        cutout_size=16,
        random_seed=42
    )
