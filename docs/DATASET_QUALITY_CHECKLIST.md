# Dataset Quality Checklist

## Overview
This checklist ensures your sleep detection dataset meets quality standards for training a robust CNN model.

---

## ✅ Directory Structure

- [ ] Root directory exists and is accessible
- [ ] `awake/` subdirectory exists
- [ ] `sleeping/` subdirectory exists
- [ ] No extra directories in the root (unless documented)
- [ ] No files directly in the root directory

---

## ✅ File Integrity

### Image Files
- [ ] All images have valid extensions (.jpg, .jpeg, .png, .bmp)
- [ ] No corrupted files (can be opened and verified)
- [ ] All files are readable
- [ ] No zero-byte files
- [ ] No temporary or backup files (~$, .tmp, .bak)

### File Naming
- [ ] Consistent naming convention
- [ ] No spaces in filenames (use underscores or hyphens)
- [ ] No special characters (except _ and -)
- [ ] Sequential or logical numbering

---

## ✅ Image Specifications

### Resolution
- [ ] Minimum resolution: 64x64 pixels
- [ ] Recommended resolution: 128x128 or higher
- [ ] Aspect ratio is reasonable (not extremely tall or wide)
- [ ] All images can be resized to 128x128 without significant distortion

### Color Space
- [ ] Images are in RGB or grayscale format
- [ ] Consistent color space across dataset
- [ ] No palette-based images (convert to RGB)

### File Size
- [ ] Average file size: 10-100 KB
- [ ] No extremely large files (>1 MB)
- [ ] No extremely small files (<1 KB, likely corrupted)

---

## ✅ Image Quality

### Brightness
- [ ] No extremely dark images (avg brightness < 10/255)
- [ ] No extremely bright images (avg brightness > 245/255)
- [ ] Consistent lighting across subjects
- [ ] Face is clearly visible and well-lit

### Contrast
- [ ] Minimum contrast (std dev): 20/255
- [ ] Good edge definition
- [ ] Clear separation between features

### Sharpness
- [ ] No blurry images (Laplacian variance > 100)
- [ ] No motion blur
- [ ] No out-of-focus images
- [ ] Face features are sharp and clear

### Noise
- [ ] Minimal sensor noise
- [ ] No compression artifacts
- [ ] Clean, professional-looking images

---

## ✅ Content Quality

### Awake State
- [ ] Eyes are clearly open and visible
- [ ] Face is fully visible or mostly visible
- [ ] Varied facial expressions (neutral, smiling, talking)
- [ ] Different head orientations (frontal, slight turns)
- [ ] No partial eye closure
- [ ] No squinting or tired appearance

### Sleeping State
- [ ] Eyes are clearly closed
- [ ] Face is relaxed (no tension)
- [ ] Varied sleeping positions
- [ ] Different angles while sleeping
- [ ] Natural sleep appearance
- [ ] No eyes partially open

### Common Issues to Avoid
- [ ] No occlusions (hands, hair, glasses covering eyes)
- [ ] No extreme angles (profile views only)
- [ ] No extreme close-ups or far shots
- [ ] No multiple faces in frame
- [ ] No face accessories covering eyes
- [ ] No makeup or costumes that obscure features

---

## ✅ Diversity

### Subject Diversity
- [ ] Multiple subjects (minimum 5-10 people)
- [ ] Different ages (adults 18-65)
- [ ] Different genders
- [ ] Different ethnicities
- [ ] Different facial features

### Environmental Diversity
- [ ] Different lighting conditions (natural, artificial)
- [ ] Different backgrounds (neutral, varied)
- [ ] Different times of day
- [ ] Different indoor/outdoor settings

### Pose Diversity
- [ ] Frontal views (50-70% of data)
- [ ] Slight head turns (±15°)
- [ ] Different camera angles
- [ ] Varied distances from camera

---

## ✅ Class Balance

### Distribution
- [ ] Awake samples: 40-60% of total
- [ ] Sleeping samples: 40-60% of total
- [ ] Class imbalance ratio < 2.0
- [ ] Minimum 1,000 images per class
- [ ] Recommended 2,500+ images per class

### Per Subject
- [ ] Each subject has samples from both classes
- [ ] Balanced samples per subject (±30%)
- [ ] Minimum 50 images per class per subject

---

## ✅ Data Splitting

### Split Ratios
- [ ] Training set: 70-80% of data
- [ ] Validation set: 15-20% of data
- [ ] Test set: 15-20% of data
- [ ] Splits are stratified (maintain class balance)

### Split Integrity
- [ ] No data leakage between splits
- [ ] Same subject doesn't appear in multiple splits (if possible)
- [ ] Random seed is set for reproducibility

---

## ✅ Duplicates

### File Duplicates
- [ ] No identical files (same content, different names)
- [ ] No near-duplicates (very similar images)
- [ ] No repeated frames from same video
- [ ] Unique samples only

### Subject Overlap
- [ ] Each subject appears consistently
- [ ] No accidental duplication of subjects
- [ ] Clear subject identification (if labeled)

---

## ✅ Normalization

### Pixel Values
- [ ] All images normalize to [0, 1] range
- [ ] No negative values
- [ ] No values > 1.0 after normalization
- [ ] Consistent normalization across all images

### Color Consistency
- [ ] RGB channels properly normalized
- [ ] No channel swapping
- [ ] Color information preserved

---

## ✅ Metadata

### Labels
- [ ] All images are correctly labeled
- [ ] No ambiguous samples (hard to classify)
- [ ] Labels are accurate and consistent
- [ ] Label file exists (if using external labels)

### Documentation
- [ ] Dataset README exists
- [ ] Collection method documented
- [ ] Number of images per class documented
- [ ] Any known issues documented
- [ ] Data source documented

---

## ✅ Augmentation Readiness

### Pre-Augmentation
- [ ] Raw images are clean and high-quality
- [ ] No artifacts that will be amplified by augmentation
- [ ] Images are suitable for augmentation
- [ ] Augmentation strategy documented

### Augmentation Parameters
- [ ] Rotation range appropriate (±15°)
- [ ] Zoom range appropriate (0.9-1.1)
- [ ] Shift range appropriate (±10%)
- [ ] Color jitter ranges appropriate
- [ ] Horizontal flip enabled (if appropriate)

---

## ✅ Technical Requirements

### Performance
- [ ] Images can be loaded quickly
- [ ] No memory issues during loading
- [ ] Batch processing works without errors
- [ ] Training pipeline runs smoothly

### Compatibility
- [ ] Images compatible with TensorFlow
- [ ] Images compatible with OpenCV
- [ ] No encoding issues
- [ ] Platform-independent

---

## ✅ Validation Tests

### Automated Tests
- [ ] Run `validate_dataset.py` script
- [ ] All tests pass (0 errors, 0 warnings)
- [ ] Validation report generated
- [ ] No corrupted files detected
- [ ] No quality issues detected

### Manual Review
- [ ] Visual inspection of random samples (50-100 images)
- [ ] Check edge cases (first and last images in each folder)
- [ ] Verify class labels on subset
- [ ] Test augmentation on sample images

---

## ✅ Security & Privacy

### Privacy
- [ ] Consent obtained from all subjects
- [ ] No identifiable information in filenames
- [ ] No personal data in images
- [ ] Faces can be blurred if needed (not for this use case)

### Security
- [ ] No malicious files
- [ ] No scripts or executables in dataset
- [ ] No hidden files or directories
- [ ] Virus scan passed

---

## ✅ Backup & Versioning

### Backup
- [ ] Dataset backed up to multiple locations
- [ ] Backup is recent and complete
- [ ] Backup is tested and accessible

### Versioning
- [ ] Dataset version tracked
- [ ] Changes documented
- [ ] Previous versions archived
- [ ] Version control for dataset files

---

## 📊 Quality Metrics

### Minimum Acceptable Metrics
- Total images: 2,000+ (1,000 per class)
- Valid images: 100%
- Corrupted files: 0
- Class balance ratio: < 2.0
- Average brightness: 50-200/255
- Average contrast: > 30/255
- Blur score: > 100
- Duplicate rate: 0%

### Target Metrics
- Total images: 5,000+ (2,500 per class)
- Valid images: 100%
- Corrupted files: 0
- Class balance ratio: < 1.5
- Average brightness: 80-180/255
- Average contrast: > 50/255
- Blur score: > 150
- Duplicate rate: 0%

---

## 🚨 Critical Issues (Must Fix)

1. **Corrupted Files**: Cannot be opened or read
2. **Invalid Labels**: Wrong class assignment
3. **Extreme Class Imbalance**: Ratio > 3.0
4. **No Face Visible**: Images without faces
5. **Unreadable Files**: Permission or format issues
6. **Zero-byte Files**: Empty or incomplete files

---

## ⚠️ Warning Issues (Should Fix)

1. **Low Quality**: Blurry, dark, or noisy images
2. **Occlusions**: Eyes partially covered
3. **Ambiguous Samples**: Hard to classify
4. **Near-Duplicates**: Very similar images
5. **Minor Imbalance**: Ratio 1.5-2.0
6. **Inconsistent Lighting**: Varying brightness

---

## 💡 Recommended Improvements

1. **More Diversity**: Add more subjects and environments
2. **Edge Cases**: Include difficult samples
3. **Better Lighting**: Improve image quality
4. **More Samples**: Increase dataset size
5. **Better Organization**: Improve file structure
6. **Documentation**: Add more details

---

## ✅ Final Checklist Before Training

- [ ] All validation tests pass
- [ ] No critical issues remaining
- [ ] Warning issues addressed or documented
- [ ] Dataset split verified
- [ ] Augmentation pipeline tested
- [ ] Training pipeline tested with sample data
- [ ] Documentation complete
- [ ] Backup created
- [ ] Team review completed

---

## 📝 Notes

```
Dataset Version: _____________
Date Validated: _____________
Validator: _________________
Issues Found: _______________
Status: [ ] Ready  [ ] Needs Work  [ ] Incomplete
```

---

**Document Version**: 1.0  
**Last Updated**: 2025-02-14  
**Maintainer**: Dataset Engineering Team
