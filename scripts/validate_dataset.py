import os
import numpy as np
import tensorflow as tf
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from PIL import Image
import cv2

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetValidator:
    
    def __init__(self, data_dir: str, image_size: Tuple[int, int] = (128, 128)):
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        self.class_names = ['awake', 'sleeping']
        
        self.issues = {
            'corrupted_files': [],
            'invalid_sizes': [],
            'low_quality': [],
            'missing_labels': [],
            'duplicate_files': [],
            'class_imbalance': None,
            'normalization_issues': []
        }
    
    def check_directory_structure(self) -> bool:
        logger.info("Checking directory structure...")
        
        if not self.data_dir.exists():
            logger.error(f"Data directory not found: {self.data_dir}")
            return False
        
        required_dirs = [self.data_dir / name for name in self.class_names]
        
        for dir_path in required_dirs:
            if not dir_path.exists():
                logger.error(f"Missing directory: {dir_path}")
                return False
        
        logger.info("Directory structure is valid")
        return True
    
    def check_file_integrity(self) -> Dict[str, List[str]]:
        logger.info("Checking file integrity...")
        
        for class_name in self.class_names:
            class_dir = self.data_dir / class_name
            
            for ext in self.valid_extensions:
                files = list(class_dir.glob(f"*{ext}"))
                
                for file_path in files:
                    try:
                        with Image.open(file_path) as img:
                            img.verify()
                        
                        img = Image.open(file_path)
                        img.load()
                        
                        if img.size[0] < 32 or img.size[1] < 32:
                            self.issues['invalid_sizes'].append(str(file_path))
                            logger.warning(f"Small image size: {file_path} - {img.size}")
                        
                        if img.mode not in ['RGB', 'L']:
                            logger.info(f"Converting {img.mode} to RGB: {file_path}")
                        
                    except Exception as e:
                        self.issues['corrupted_files'].append(str(file_path))
                        logger.error(f"Corrupted file: {file_path} - {str(e)}")
        
        return self.issues
    
    def check_image_quality(self) -> Dict[str, List[str]]:
        logger.info("Checking image quality...")
        
        quality_thresholds = {
            'min_brightness': 10,
            'max_brightness': 245,
            'min_contrast': 20,
            'max_blur_score': 100
        }
        
        for class_name in self.class_names:
            class_dir = self.data_dir / class_name
            
            for ext in self.valid_extensions:
                files = list(class_dir.glob(f"*{ext}"))
                
                for file_path in files:
                    try:
                        img = cv2.imread(str(file_path))
                        if img is None:
                            continue
                        
                        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        
                        brightness = np.mean(gray)
                        contrast = np.std(gray)
                        
                        if brightness < quality_thresholds['min_brightness']:
                            self.issues['low_quality'].append({
                                'file': str(file_path),
                                'issue': 'too_dark',
                                'brightness': brightness
                            })
                            logger.warning(f"Too dark: {file_path} (brightness: {brightness:.1f})")
                        
                        elif brightness > quality_thresholds['max_brightness']:
                            self.issues['low_quality'].append({
                                'file': str(file_path),
                                'issue': 'too_bright',
                                'brightness': brightness
                            })
                            logger.warning(f"Too bright: {file_path} (brightness: {brightness:.1f})")
                        
                        if contrast < quality_thresholds['min_contrast']:
                            self.issues['low_quality'].append({
                                'file': str(file_path),
                                'issue': 'low_contrast',
                                'contrast': contrast
                            })
                            logger.warning(f"Low contrast: {file_path} (contrast: {contrast:.1f})")
                        
                        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
                        if laplacian_var < quality_thresholds['max_blur_score']:
                            self.issues['low_quality'].append({
                                'file': str(file_path),
                                'issue': 'blurry',
                                'blur_score': laplacian_var
                            })
                            logger.warning(f"Blurry image: {file_path} (score: {laplacian_var:.1f})")
                    
                    except Exception as e:
                        logger.error(f"Error checking quality: {file_path} - {str(e)}")
        
        return self.issues
    
    def check_duplicates(self) -> Dict[str, List[str]]:
        logger.info("Checking for duplicate files...")
        
        file_hashes = {}
        
        for class_name in self.class_names:
            class_dir = self.data_dir / class_name
            
            for ext in self.valid_extensions:
                files = list(class_dir.glob(f"*{ext}"))
                
                for file_path in files:
                    try:
                        import hashlib
                        with open(file_path, 'rb') as f:
                            file_hash = hashlib.md5(f.read()).hexdigest()
                        
                        if file_hash in file_hashes:
                            self.issues['duplicate_files'].append({
                                'original': file_hashes[file_hash],
                                'duplicate': str(file_path)
                            })
                            logger.warning(f"Duplicate found: {file_path}")
                        else:
                            file_hashes[file_hash] = str(file_path)
                    
                    except Exception as e:
                        logger.error(f"Error checking duplicate: {file_path} - {str(e)}")
        
        return self.issues
    
    def check_class_balance(self) -> Dict[str, int]:
        logger.info("Checking class balance...")
        
        class_counts = {}
        
        for class_name in self.class_names:
            class_dir = self.data_dir / class_name
            count = 0
            
            for ext in self.valid_extensions:
                count += len(list(class_dir.glob(f"*{ext}")))
            
            class_counts[class_name] = count
        
        total = sum(class_counts.values())
        
        for class_name, count in class_counts.items():
            percentage = (count / total * 100) if total > 0 else 0
            logger.info(f"{class_name}: {count} images ({percentage:.1f}%)")
        
        if len(class_counts) > 0:
            max_count = max(class_counts.values())
            min_count = min(class_counts.values())
            imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
            
            self.issues['class_imbalance'] = {
                'counts': class_counts,
                'ratio': imbalance_ratio,
                'is_balanced': imbalance_ratio < 2.0
            }
            
            if imbalance_ratio >= 2.0:
                logger.warning(f"Class imbalance detected (ratio: {imbalance_ratio:.2f})")
            else:
                logger.info("Classes are balanced")
        
        return class_counts
    
    def check_normalization(self, sample_size: int = 100) -> Dict[str, List[str]]:
        logger.info(f"Checking normalization on {sample_size} samples...")
        
        all_images = []
        
        for class_name in self.class_names:
            class_dir = self.data_dir / class_name
            
            for ext in self.valid_extensions:
                files = list(class_dir.glob(f"*{ext}"))
                all_images.extend(files)
        
        np.random.shuffle(all_images)
        sample_images = all_images[:sample_size]
        
        for file_path in sample_images:
            try:
                img = cv2.imread(str(file_path))
                if img is None:
                    continue
                
                img_resized = cv2.resize(img, self.image_size)
                img_normalized = img_resized.astype(np.float32) / 255.0
                
                if img_normalized.min() < 0 or img_normalized.max() > 1:
                    self.issues['normalization_issues'].append({
                        'file': str(file_path),
                        'min': float(img_normalized.min()),
                        'max': float(img_normalized.max())
                    })
                    logger.warning(f"Normalization issue: {file_path}")
            
            except Exception as e:
                logger.error(f"Error checking normalization: {file_path} - {str(e)}")
        
        return self.issues
    
    def run_full_validation(self) -> Dict:
        logger.info("=" * 60)
        logger.info("Starting full dataset validation")
        logger.info("=" * 60)
        
        results = {
            'directory_structure': self.check_directory_structure(),
            'file_integrity': self.check_file_integrity(),
            'image_quality': self.check_image_quality(),
            'duplicates': self.check_duplicates(),
            'class_balance': self.check_class_balance(),
            'normalization': self.check_normalization()
        }
        
        self._print_summary(results)
        
        return results
    
    def _print_summary(self, results: Dict) -> None:
        logger.info("=" * 60)
        logger.info("VALIDATION SUMMARY")
        logger.info("=" * 60)
        
        logger.info(f"Directory Structure: {'✓' if results['directory_structure'] else '✗'}")
        logger.info(f"Corrupted Files: {len(self.issues['corrupted_files'])}")
        logger.info(f"Invalid Sizes: {len(self.issues['invalid_sizes'])}")
        logger.info(f"Low Quality: {len(self.issues['low_quality'])}")
        logger.info(f"Duplicates: {len(self.issues['duplicate_files'])}")
        
        if self.issues['class_imbalance']:
            logger.info(f"Class Imbalance Ratio: {self.issues['class_imbalance']['ratio']:.2f}")
            logger.info(f"Classes Balanced: {'✓' if self.issues['class_imbalance']['is_balanced'] else '✗'}")
        
        logger.info(f"Normalization Issues: {len(self.issues['normalization_issues'])}")
        
        total_issues = (
            len(self.issues['corrupted_files']) +
            len(self.issues['invalid_sizes']) +
            len(self.issues['low_quality']) +
            len(self.issues['duplicate_files']) +
            len(self.issues['normalization_issues'])
        )
        
        logger.info("=" * 60)
        if total_issues == 0:
            logger.info("✓ Dataset validation PASSED - No issues found!")
        else:
            logger.warning(f"✗ Dataset validation FAILED - {total_issues} issues found")
        logger.info("=" * 60)
    
    def get_validation_report(self) -> str:
        report = []
        report.append("Dataset Validation Report")
        report.append("=" * 60)
        
        report.append(f"\nCorrupted Files ({len(self.issues['corrupted_files'])}):")
        for file in self.issues['corrupted_files'][:10]:
            report.append(f"  - {file}")
        
        report.append(f"\nInvalid Sizes ({len(self.issues['invalid_sizes'])}):")
        for file in self.issues['invalid_sizes'][:10]:
            report.append(f"  - {file}")
        
        report.append(f"\nLow Quality ({len(self.issues['low_quality'])}):")
        for item in self.issues['low_quality'][:10]:
            report.append(f"  - {item['file']}: {item['issue']}")
        
        report.append(f"\nDuplicates ({len(self.issues['duplicate_files'])}):")
        for dup in self.issues['duplicate_files'][:10]:
            report.append(f"  - {dup['duplicate']} (duplicate of {dup['original']})")
        
        if self.issues['class_imbalance']:
            report.append(f"\nClass Balance:")
            for cls, count in self.issues['class_imbalance']['counts'].items():
                report.append(f"  - {cls}: {count}")
            report.append(f"  - Ratio: {self.issues['class_imbalance']['ratio']:.2f}")
        
        return "\n".join(report)


def validate_dataset(
    data_dir: str,
    image_size: Tuple[int, int] = (128, 128),
    save_report: bool = True
) -> Dict:
    validator = DatasetValidator(data_dir, image_size)
    results = validator.run_full_validation()
    
    if save_report:
        report_path = Path(data_dir) / 'validation_report.txt'
        with open(report_path, 'w') as f:
            f.write(validator.get_validation_report())
        logger.info(f"Validation report saved to: {report_path}")
    
    return results


def main():
    data_dir = 'data/raw'
    
    logger.info("Starting dataset validation...")
    results = validate_dataset(
        data_dir=data_dir,
        image_size=(128, 128),
        save_report=True
    )
    
    if not results['directory_structure']:
        logger.error("Validation failed: Invalid directory structure")
        return 1
    
    total_issues = (
        len(results['file_integrity']['corrupted_files']) +
        len(results['file_integrity']['invalid_sizes']) +
        len(results['image_quality']['low_quality']) +
        len(results['duplicates']['duplicate_files'])
    )
    
    if total_issues > 0:
        logger.warning(f"Validation completed with {total_issues} issues")
        return 1
    else:
        logger.info("Validation completed successfully!")
        return 0


if __name__ == '__main__':
    exit(main())
