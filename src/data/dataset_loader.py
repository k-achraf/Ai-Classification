import os
import numpy as np
import tensorflow as tf
from pathlib import Path
from typing import Tuple, Dict, Optional, List
from sklearn.model_selection import train_test_split
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetLoader:
    
    def __init__(
        self,
        data_dir: str,
        image_size: Tuple[int, int] = (128, 128),
        train_split: float = 0.8,
        val_split: float = 0.2,
        test_split: Optional[float] = None,
        random_seed: int = 42,
        normalize: bool = True,
        augment: bool = True
    ):
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        self.random_seed = random_seed
        self.normalize = normalize
        self.augment = augment
        self.class_names = ['awake', 'sleeping']
        self.class_to_label = {name: idx for idx, name in enumerate(self.class_names)}
        
        self.train_paths = []
        self.val_paths = []
        self.test_paths = []
        self.train_labels = []
        self.val_labels = []
        self.test_labels = []
        
    def load_image_paths(self) -> Dict[str, List[str]]:
        paths = {'awake': [], 'sleeping': []}
        
        for class_name in self.class_names:
            class_dir = self.data_dir / class_name
            if not class_dir.exists():
                raise FileNotFoundError(f"Class directory not found: {class_dir}")
            
            valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
            for ext in valid_extensions:
                paths[class_name].extend(class_dir.glob(f"*{ext}"))
            
            logger.info(f"Found {len(paths[class_name])} images in {class_name}")
        
        return {k: [str(p) for p in v] for k, v in paths.items()}
    
    def split_dataset(
        self,
        paths: Dict[str, List[str]],
        handle_imbalance: str = 'oversample'
    ) -> None:
        all_paths = []
        all_labels = []
        
        for class_name, class_paths in paths.items():
            label = self.class_to_label[class_name]
            all_paths.extend(class_paths)
            all_labels.extend([label] * len(class_paths))
        
        if self.test_split is None:
            train_paths, val_paths, train_labels, val_labels = train_test_split(
                all_paths,
                all_labels,
                test_size=self.val_split,
                random_state=self.random_seed,
                stratify=all_labels
            )
            self.train_paths = train_paths
            self.val_paths = val_paths
            self.train_labels = np.array(train_labels)
            self.val_labels = np.array(val_labels)
        else:
            train_paths, temp_paths, train_labels, temp_labels = train_test_split(
                all_paths,
                all_labels,
                test_size=(self.val_split + self.test_split),
                random_state=self.random_seed,
                stratify=all_labels
            )
            
            val_size = self.val_split / (self.val_split + self.test_split)
            val_paths, test_paths, val_labels, test_labels = train_test_split(
                temp_paths,
                temp_labels,
                test_size=(1 - val_size),
                random_state=self.random_seed,
                stratify=temp_labels
            )
            
            self.train_paths = train_paths
            self.val_paths = val_paths
            self.test_paths = test_paths
            self.train_labels = np.array(train_labels)
            self.val_labels = np.array(val_labels)
            self.test_labels = np.array(test_labels)
        
        logger.info(f"Train samples: {len(self.train_paths)}")
        logger.info(f"Validation samples: {len(self.val_paths)}")
        if self.test_split is not None:
            logger.info(f"Test samples: {len(self.test_paths)}")
        
        self._log_class_distribution('Train', self.train_labels)
        self._log_class_distribution('Validation', self.val_labels)
        if self.test_split is not None:
            self._log_class_distribution('Test', self.test_labels)
    
    def _log_class_distribution(self, split_name: str, labels: np.ndarray) -> None:
        unique, counts = np.unique(labels, return_counts=True)
        logger.info(f"{split_name} class distribution:")
        for cls, count in zip(unique, counts):
            logger.info(f"  {self.class_names[cls]}: {count} ({count/len(labels)*100:.1f}%)")
    
    def _load_and_preprocess_image(self, path: str) -> tf.Tensor:
        image = tf.io.read_file(path)
        image = tf.image.decode_image(image, channels=3, expand_animations=False)
        image = tf.image.resize(image, self.image_size)
        image = tf.cast(image, tf.float32)
        
        if self.normalize:
            image = image / 255.0
        
        return image
    
    def _augment_image(self, image: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        if not self.augment:
            return image, label
        
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_brightness(image, max_delta=0.2)
        image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
        image = tf.image.random_saturation(image, lower=0.8, upper=1.2)
        
        image = tf.clip_by_value(image, 0.0, 1.0)
        
        return image, label
    
    def create_dataset(
        self,
        paths: List[str],
        labels: np.ndarray,
        augment: bool = False,
        shuffle: bool = True,
        batch_size: int = 32
    ) -> tf.data.Dataset:
        dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
        
        if shuffle:
            dataset = dataset.shuffle(buffer_size=len(paths), seed=self.random_seed)
        
        def load_wrapper(path, label):
            image = self._load_and_preprocess_image(path)
            return image, label
        
        dataset = dataset.map(
            load_wrapper,
            num_parallel_calls=tf.data.AUTOTUNE
        )
        
        if augment:
            dataset = dataset.map(
                self._augment_image,
                num_parallel_calls=tf.data.AUTOTUNE
            )
        
        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset
    
    def get_class_weights(self) -> Dict[int, float]:
        unique, counts = np.unique(self.train_labels, return_counts=True)
        total_samples = len(self.train_labels)
        n_classes = len(unique)
        
        class_weights = {}
        for cls, count in zip(unique, counts):
            class_weights[cls] = (total_samples / (n_classes * count))
        
        logger.info(f"Class weights: {class_weights}")
        return class_weights
    
    def prepare_datasets(
        self,
        batch_size: int = 32,
        handle_imbalance: str = 'oversample'
    ) -> Tuple[tf.data.Dataset, tf.data.Dataset, Optional[tf.data.Dataset], Dict[int, float]]:
        paths = self.load_image_paths()
        self.split_dataset(paths, handle_imbalance=handle_imbalance)
        
        train_dataset = self.create_dataset(
            self.train_paths,
            self.train_labels,
            augment=True,
            shuffle=True,
            batch_size=batch_size
        )
        
        val_dataset = self.create_dataset(
            self.val_paths,
            self.val_paths,
            augment=False,
            shuffle=False,
            batch_size=batch_size
        )
        
        test_dataset = None
        if self.test_split is not None:
            test_dataset = self.create_dataset(
                self.test_paths,
                self.test_labels,
                augment=False,
                shuffle=False,
                batch_size=batch_size
            )
        
        class_weights = self.get_class_weights()
        
        return train_dataset, val_dataset, test_dataset, class_weights
    
    def get_dataset_info(self) -> Dict:
        return {
            'image_size': self.image_size,
            'num_classes': len(self.class_names),
            'class_names': self.class_names,
            'train_samples': len(self.train_paths),
            'val_samples': len(self.val_paths),
            'test_samples': len(self.test_paths) if self.test_paths else 0,
            'train_class_distribution': {
                self.class_names[cls]: int(count)
                for cls, count in zip(*np.unique(self.train_labels, return_counts=True))
            },
            'val_class_distribution': {
                self.class_names[cls]: int(count)
                for cls, count in zip(*np.unique(self.val_labels, return_counts=True))
            },
            'augmentation': self.augment,
            'normalization': self.normalize
        }


def main():
    loader = DatasetLoader(
        data_dir='data/raw',
        image_size=(128, 128),
        train_split=0.8,
        val_split=0.2,
        random_seed=42,
        normalize=True,
        augment=True
    )
    
    train_ds, val_ds, test_ds, class_weights = loader.prepare_datasets(batch_size=32)
    
    logger.info("Datasets prepared successfully!")
    logger.info(f"Class weights: {class_weights}")
    
    for images, labels in train_ds.take(1):
        logger.info(f"Batch shape: {images.shape}, Labels shape: {labels.shape}")
        logger.info(f"Image range: [{images.numpy().min():.3f}, {images.numpy().max():.3f}]")


if __name__ == '__main__':
    main()
