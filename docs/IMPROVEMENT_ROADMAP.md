# Model Improvement Roadmap
## Sleep Detection System Optimization Strategy

---

## Executive Summary

This roadmap outlines a comprehensive strategy to improve the sleep detection model's accuracy, robustness, and deployment readiness across multiple dimensions: architecture, hyperparameters, dataset quality, anti-spoofing, and edge optimization.

**Current State**: 4-block CNN (1.2M parameters), 128x128 input, baseline accuracy ~85-90%

**Target State**: Multi-scale ensemble (3-5M parameters), accuracy 95%+, robust to spoofing, optimized for edge deployment

**Timeline**: 3-4 months for full implementation

---

## Table of Contents

1. [Architectural Improvements](#architectural-improvements)
2. [Hyperparameter Tuning Strategy](#hyperparameter-tuning-strategy)
3. [Dataset Improvements](#dataset-improvements)
4. [Anti-Spoofing & Liveness Detection](#anti-spoofing--liveness-detection)
5. [Edge Device Optimization](#edge-device-optimization)
6. [Implementation Phases](#implementation-phases)
7. [Success Metrics](#success-metrics)

---

## 1. Architectural Improvements

### 1.1 Multi-Scale Feature Extraction

**Problem**: Current single-scale (128x128) architecture misses fine-grained eye features and global facial context.

**Solution**: Implement multi-branch architecture with parallel scales.

```python
class MultiScaleSleepDetector(tf.keras.Model):
    def __init__(self):
        super().__init__()
        
        # Fine-grained branch (eye region focus)
        self.fine_branch = self._build_branch(
            filters=[32, 64, 128],
            kernel_sizes=[3, 3, 3]
        )
        
        # Medium-scale branch (face region)
        self.medium_branch = self._build_branch(
            filters=[64, 128, 256],
            kernel_sizes=[5, 3, 3]
        )
        
        # Coarse-scale branch (full face context)
        self.coarse_branch = self._build_branch(
            filters=[64, 128, 256],
            kernel_sizes=[7, 5, 3]
        )
        
        # Fusion layer
        self.fusion = tf.keras.Sequential([
            tf.keras.layers.Concatenate(),
            tf.keras.layers.Dense(512, activation='relu'),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
    
    def call(self, x):
        fine = self.fine_branch(x)
        medium = self.medium_branch(x)
        coarse = self.coarse_branch(x)
        return self.fusion([fine, medium, coarse])
```

**Expected Impact**: +3-5% accuracy improvement

**Implementation Priority**: High

---

### 1.2 Attention Mechanisms

**Problem**: Model treats all regions equally, should focus on eyes and mouth.

**Solution**: Add spatial attention to weight important regions.

```python
class SpatialAttention(tf.keras.layers.Layer):
    def __init__(self):
        super().__init__()
        self.conv = tf.keras.layers.Conv2D(1, kernel_size=7, padding='same')
    
    def call(self, x):
        avg_pool = tf.reduce_mean(x, axis=-1, keepdims=True)
        max_pool = tf.reduce_max(x, axis=-1, keepdims=True)
        concat = tf.concat([avg_pool, max_pool], axis=-1)
        attention = tf.nn.sigmoid(self.conv(concat))
        return x * attention
```

**Integration**: Add attention map after each convolution block.

**Expected Impact**: +2-3% accuracy improvement

**Implementation Priority**: High

---

### 1.3 Residual Connections

**Problem**: Deep networks suffer from vanishing gradients.

**Solution**: Add residual connections for better gradient flow.

```python
def residual_block(x, filters, kernel_size=3):
    shortcut = x
    
    x = tf.keras.layers.Conv2D(filters, kernel_size, padding='same')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    
    x = tf.keras.layers.Conv2D(filters, kernel_size, padding='same')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    
    # Match dimensions
    if shortcut.shape[-1] != filters:
        shortcut = tf.keras.layers.Conv2D(filters, 1)(shortcut)
    
    x = tf.keras.layers.add([x, shortcut])
    x = tf.keras.layers.ReLU()(x)
    
    return x
```

**Expected Impact**: +2-4% accuracy, better training stability

**Implementation Priority**: Medium

---

### 1.4 EfficientNet-Inspired Architecture

**Problem**: Current architecture not optimized for parameter efficiency.

**Solution**: Use compound scaling for balanced depth/width/resolution.

```python
def mbconv_block(x, filters, expansion, kernel_size, strides, se_ratio=0.25):
    input_filters = x.shape[-1]
    
    # Expansion phase
    x = tf.keras.layers.Conv2D(input_filters * expansion, 1)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU6()(x)
    
    # Depthwise convolution
    x = tf.keras.layers.DepthwiseConv2D(kernel_size, strides=strides, padding='same')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU6()(x)
    
    # Squeeze-and-excitation
    se_filters = max(1, int(input_filters * se_ratio))
    se = tf.keras.layers.GlobalAveragePooling2D()(x)
    se = tf.keras.layers.Reshape((1, 1, input_filters * expansion))(se)
    se = tf.keras.layers.Dense(se_filters, activation='relu')(se)
    se = tf.keras.layers.Dense(input_filters * expansion, activation='sigmoid')(se)
    x = x * se
    
    # Output phase
    x = tf.keras.layers.Conv2D(filters, 1)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    
    # Skip connection
    if strides == 1 and input_filters == filters:
        x = tf.keras.layers.add([x, x])
    
    return x
```

**Expected Impact**: +3-5% accuracy with 30% fewer parameters

**Implementation Priority**: High

---

### 1.5 Ensemble Learning

**Problem**: Single model may have blind spots.

**Solution**: Combine multiple diverse models.

```python
class SleepDetectionEnsemble:
    def __init__(self, models):
        self.models = models
    
    def predict(self, x):
        predictions = [model.predict(x) for model in self.models]
        return np.mean(predictions, axis=0)
```

**Ensemble Strategies**:

1. **Architectural Diversity**
   - CNN-based model
   - Vision Transformer (ViT) model
   - Hybrid CNN-Transformer model

2. **Scale Diversity**
   - Fine-grained model (64x64 input)
   - Standard model (128x128 input)
   - Coarse model (256x256 input)

3. **Training Diversity**
   - Models trained on different augmentations
   - Models trained with different loss functions
   - Models trained on different data subsets

**Expected Impact**: +2-5% accuracy improvement

**Implementation Priority**: Medium

---

## 2. Hyperparameter Tuning Strategy

### 2.1 Automated Hyperparameter Optimization

**Tools**:
- Optuna (Bayesian optimization)
- Ray Tune (distributed hyperparameter search)
- Keras Tuner (TensorFlow native)

```python
import optuna

def objective(trial):
    # Suggest hyperparameters
    learning_rate = trial.suggest_loguniform('lr', 1e-5, 1e-2)
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
    dropout_rate = trial.suggest_uniform('dropout', 0.1, 0.7)
    l2_reg = trial.suggest_loguniform('l2', 1e-6, 1e-3)
    
    # Build model with suggested parameters
    model = build_model(dropout_rate=dropout_rate, l2_reg=l2_reg)
    
    # Train
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=20,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=0
    )
    
    # Return best validation accuracy
    return max(history.history['val_accuracy'])

# Run optimization
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=100)
```

---

### 2.2 Learning Rate Schedules

**Advanced Schedules**:

1. **Cosine Annealing with Warm Restart**
```python
scheduler = tf.keras.optimizers.schedules.CosineDecayRestarts(
    initial_learning_rate=0.001,
    first_decay_steps=1000,
    t_mul=2.0,
    m_mul=1.0
)
```

2. **One-Cycle Policy**
```python
def one_cycle_schedule(epochs, max_lr, steps_per_epoch):
    def lr_fn(epoch):
        phase1 = epochs * 0.3
        phase2 = epochs * 0.7
        
        if epoch < phase1:
            return max_lr * (epoch / phase1)
        elif epoch < phase2:
            return max_lr * (1 - (epoch - phase1) / (phase2 - phase1))
        else:
            return max_lr * 0.01 * (1 - (epoch - phase2) / (epochs - phase2))
    
    return tf.keras.callbacks.LearningRateScheduler(lr_fn)
```

3. **AdamW with Decoupled Weight Decay**
```python
optimizer = tf.keras.optimizers.experimental.AdamW(
    learning_rate=1e-3,
    weight_decay=0.01
)
```

---

### 2.3 Loss Function Optimization

**Advanced Loss Functions**:

1. **Focal Loss** (for class imbalance)
```python
def focal_loss(gamma=2.0, alpha=0.25):
    def loss(y_true, y_pred):
        bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
        p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        alpha_t = y_true * alpha + (1 - y_true) * (1 - alpha)
        return alpha_t * (1 - p_t) ** gamma * bce
    return loss
```

2. **Label Smoothing**
```python
def label_smoothing_loss(smoothing=0.1):
    def loss(y_true, y_pred):
        y_true = y_true * (1 - smoothing) + 0.5 * smoothing
        return tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return loss
```

3. **Contrastive Loss** (for feature learning)
```python
def contrastive_loss(margin=1.0):
    def loss(y_true, y_pred):
        square_pred = tf.square(y_pred)
        margin_square = tf.square(tf.maximum(margin - y_pred, 0))
        return tf.reduce_mean(y_true * square_pred + (1 - y_true) * margin_square)
    return loss
```

---

### 2.4 Data Augmentation Strategies

**Advanced Augmentations**:

```python
def advanced_augmentation():
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal'),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.2),
        tf.keras.layers.RandomBrightness(0.2),
        tf.keras.layers.GaussianNoise(0.01),
        tf.keras.layers.RandomTranslation(0.1, 0.1),
        tf.keras.layers.RandomZoom(height_factor=0.1, width_factor=0.1),
        tf.keras.layers.RandomCrop(112, 112),  # After random crop
        tf.keras.layers.Resizing(128, 128)    # Resize back
    ])
```

**Specialized Augmentations**:

1. **Mixup**
```python
def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    batch_size = x.shape[0]
    index = np.random.permutation(batch_size)
    mixed_x = lam * x + (1 - lam) * x[index]
    mixed_y = lam * y + (1 - lam) * y[index]
    return mixed_x, mixed_y
```

2. **CutMix**
```python
def cutmix_data(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    batch_size = x.shape[0]
    index = np.random.permutation(batch_size)
    
    # Generate random bbox
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.shape, lam)
    
    # Cut and mix
    x[:, bbx1:bbx2, bby1:bby2, :] = x[index, bbx1:bbx2, bby1:bby2, :]
    
    # Adjust lambda
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.shape[1] * x.shape[2]))
    y = lam * y + (1 - lam) * y[index]
    
    return x, y
```

---

### 2.5 Training Optimizations

**Key Strategies**:

1. **Progressive Image Sizing**
   - Start with 64x64 images
   - Gradually increase to 128x128
   - Helps with faster convergence

2. **Curriculum Learning**
   - Train on easy examples first
   - Progressively add harder examples
   - Better feature learning

3. **Self-Supervised Pre-training**
   - Masked image modeling
   - Contrastive learning
   - Better feature representations

---

## 3. Dataset Improvements

### 3.1 Data Collection Guidelines

**Target Dataset Size**: 50,000+ images per class

**Diversity Requirements**:

1. **Demographic Diversity**
   - Multiple ethnicities (5+ groups)
   - Age ranges (18-80 years)
   - Gender balance (50/50)
   - Different facial structures

2. **Environmental Diversity**
   - Lighting conditions (low, normal, bright)
   - Backgrounds (indoor, outdoor, mixed)
   - Camera angles (frontal, slight angles)
   - Image qualities (HD, SD, compressed)

3. **Sleep State Diversity**
   - Various sleep stages (drowsy, deep sleep)
   - Different eye closure patterns
   - Various mouth positions
   - Head tilt variations

---

### 3.2 Hard Example Mining

**Strategy**: Identify and focus on difficult examples.

```python
def hard_example_mining(model, dataset, threshold=0.5):
    """
    Identify hard examples where model is uncertain.
    """
    predictions = model.predict(dataset)
    confidence = np.abs(predictions - 0.5)
    
    # Hard examples are those with confidence near threshold
    hard_indices = np.where(confidence < 0.2)[0]
    
    return hard_indices

def balanced_hard_sampling(dataset, hard_indices, n_samples=1000):
    """
    Sample balanced dataset with emphasis on hard examples.
    """
    # 50% hard examples
    hard_samples = dataset[hard_indices[:n_samples // 2]]
    
    # 50% random examples
    random_indices = np.random.choice(
        len(dataset), 
        size=n_samples // 2, 
        replace=False
    )
    random_samples = dataset[random_indices]
    
    return np.concatenate([hard_samples, random_samples])
```

---

### 3.3 Synthetic Data Generation

**Techniques**:

1. **Style Transfer**
   - Apply different lighting styles
   - Generate diverse appearances
   - Augment limited scenarios

2. **Face Synthesis**
   - Use GANs for synthetic faces
   - Generate rare sleep states
   - Create balanced datasets

3. **Eye Region Synthesis**
   - Focus on eye closure patterns
   - Generate varied eye states
   - Improve fine-grained detection

```python
def synthesize_eye_regions(base_image, target_state):
    """
    Synthesize eye regions for specific sleep states.
    """
    # Extract eye regions
    left_eye = extract_eye_region(base_image, 'left')
    right_eye = extract_eye_region(base_image, 'right')
    
    # Apply transformations based on target state
    if target_state == 'sleeping':
        # Close eyes
        left_eye = close_eye(left_eye)
        right_eye = close_eye(right_eye)
    
    # Blend back into image
    result = blend_eye_regions(base_image, left_eye, right_eye)
    
    return result
```

---

### 3.4 Active Learning

**Strategy**: Iteratively select most informative samples for labeling.

```python
def active_learning_loop(initial_labeled, unlabeled_pool, model, budget):
    """
    Active learning loop to efficiently label data.
    """
    labeled_set = initial_labeled.copy()
    
    for iteration in range(budget):
        # Train current model
        model.fit(labeled_set)
        
        # Predict on unlabeled pool
        predictions = model.predict(unlabeled_pool)
        uncertainty = 1 - np.max(predictions, axis=1)
        
        # Select most uncertain samples
        n_samples = min(100, len(unlabeled_pool))
        selected_indices = np.argsort(uncertainty)[-n_samples:]
        
        # Label selected samples (human in the loop)
        selected_samples = unlabeled_pool[selected_indices]
        labels = human_label(selected_samples)
        
        # Add to labeled set
        labeled_set.extend(list(zip(selected_samples, labels)))
        
        # Remove from unlabeled pool
        unlabeled_pool = np.delete(unlabeled_pool, selected_indices)
    
    return labeled_set
```

---

### 3.5 Data Quality Validation

**Quality Checks**:

1. **Face Detection Verification**
   - Ensure face is detectable
   - Check face size > minimum threshold
   - Verify face orientation

2. **Label Consistency**
   - Cross-validate labels
   - Check for labeling errors
   - Resolve conflicts

3. **Image Quality Assessment**
   - Blur detection
   - Exposure check
   - Noise assessment

```python
def validate_image_quality(image):
    """
    Validate image quality metrics.
    """
    scores = {}
    
    # Blur detection using Laplacian variance
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    scores['blur'] = laplacian_var
    
    # Exposure check
    brightness = np.mean(gray)
    scores['brightness'] = brightness
    
    # Noise assessment
    noise = np.std(gray)
    scores['noise'] = noise
    
    # Overall quality score
    quality_score = (
        min(laplacian_var / 100, 1.0) * 0.4 +
        min(abs(brightness - 128) / 128, 1.0) * 0.3 +
        min(noise / 50, 1.0) * 0.3
    )
    scores['overall'] = 1 - quality_score
    
    return scores
```

---

## 4. Anti-Spoofing & Liveness Detection

### 4.1 Photo/Video Spoofing Detection

**Challenge**: System should detect if someone is using a photo/video instead of live person.

**Solutions**:

#### 4.1.1 Texture Analysis

```python
class TextureBasedLivenessDetector:
    def __init__(self):
        self.lbp = cv2.face.LBPHFaceRecognizer_create()
    
    def compute_lbp(self, image):
        """
        Compute Local Binary Patterns for texture analysis.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lbp = self.lbp.compute(gray)
        return lbp
    
    def detect_spoof(self, image):
        """
        Detect spoofing using texture analysis.
        """
        lbp_features = self.compute_lbp(image)
        
        # Real faces have more natural texture variations
        texture_score = np.std(lbp_features)
        
        # Photos often have uniform texture
        if texture_score < threshold:
            return 'spoof'
        return 'real'
```

#### 4.1.2 Depth Analysis

```python
def analyze_depth_map(image):
    """
    Analyze depth map from stereo orToF camera.
    """
    # Assuming depth map is available
    depth_map = compute_depth_map(image)
    
    # Real faces have consistent depth
    depth_variance = np.var(depth_map[face_region])
    
    # Photos have zero depth
    if depth_variance < threshold:
        return 'spoof'
    return 'real'
```

#### 4.1.3 Motion Analysis

```python
def detect_liveness_motion(frame_sequence):
    """
    Detect liveness using subtle face movements.
    """
    # Track facial landmarks across frames
    landmarks = track_landmarks(frame_sequence)
    
    # Calculate micro-movements
    movements = []
    for i in range(1, len(landmarks)):
        movement = np.linalg.norm(
            landmarks[i] - landmarks[i-1]
        )
        movements.append(movement)
    
    # Real faces have subtle movements
    avg_movement = np.mean(movements)
    
    if avg_movement < threshold:
        return 'spoof'
    return 'real'
```

---

### 4.2 Blink Detection

**Challenge**: Detect natural eye blinking to ensure liveness.

```python
class BlinkDetector:
    def __init__(self):
        self.landmark_detector = self._load_landmark_detector()
        self.blink_threshold = 0.25
        self.consecutive_frames = 3
        self.blink_count = 0
    
    def _load_landmark_detector(self):
        """
        Load facial landmark detector (e.g., MediaPipe or dlib).
        """
        import mediapipe as mp
        return mp.solutions.face_mesh.FaceMesh()
    
    def calculate_ear(self, eye_landmarks):
        """
        Calculate Eye Aspect Ratio (EAR).
        """
        # Vertical eye landmarks
        A = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
        B = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
        
        # Horizontal eye landmarks
        C = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
        
        # Eye Aspect Ratio
        ear = (A + B) / (2.0 * C)
        
        return ear
    
    def detect_blink(self, frame):
        """
        Detect if person blinked in the frame.
        """
        # Get landmarks
        results = self.landmark_detector.process(frame)
        
        if not results.multi_face_landmarks:
            return False
        
        landmarks = results.multi_face_landmarks[0]
        
        # Extract eye landmarks
        left_eye = self._extract_eye_landmarks(landmarks, 'left')
        right_eye = self._extract_eye_landmarks(landmarks, 'right')
        
        # Calculate EAR for both eyes
        left_ear = self.calculate_ear(left_eye)
        right_ear = self.calculate_ear(right_eye)
        
        # Average EAR
        ear = (left_ear + right_ear) / 2.0
        
        # Detect blink
        if ear < self.blink_threshold:
            self.blink_count += 1
        else:
            self.blink_count = 0
        
        # Blink detected if below threshold for consecutive frames
        return self.blink_count >= self.consecutive_frames
    
    def verify_liveness(self, frame_sequence, min_blinks=2):
        """
        Verify liveness by detecting minimum blinks in sequence.
        """
        blink_count = 0
        
        for frame in frame_sequence:
            if self.detect_blink(frame):
                blink_count += 1
        
        return blink_count >= min_blinks
```

---

### 4.3 Head Movement Detection

**Challenge**: Detect natural head movements.

```python
class HeadMovementDetector:
    def __init__(self):
        self.landmark_detector = self._load_landmark_detector()
        self.movement_threshold = 5.0  # pixels
    
    def detect_movement(self, prev_frame, curr_frame):
        """
        Detect head movement between frames.
        """
        # Get nose tip position
        prev_landmarks = self.landmark_detector.process(prev_frame)
        curr_landmarks = self.landmark_detector.process(curr_frame)
        
        if not prev_landmarks.multi_face_landmarks or not curr_landmarks.multi_face_landmarks:
            return 0
        
        prev_nose = prev_landmarks.multi_face_landmarks[0].landmark[1]
        curr_nose = curr_landmarks.multi_face_landmarks[0].landmark[1]
        
        # Calculate movement
        movement = np.sqrt(
            (curr_nose.x - prev_nose.x) ** 2 +
            (curr_nose.y - prev_nose.y) ** 2
        )
        
        return movement
    
    def verify_liveness(self, frame_sequence, min_movements=5):
        """
        Verify liveness by detecting head movements.
        """
        movement_count = 0
        
        for i in range(1, len(frame_sequence)):
            movement = self.detect_movement(
                frame_sequence[i-1], 
                frame_sequence[i]
            )
            
            if movement > self.movement_threshold:
                movement_count += 1
        
        return movement_count >= min_movements
```

---

### 4.4 Challenge-Response Tests

**Challenge**: Ask user to perform specific actions.

```python
class ChallengeResponseLiveness:
    def __init__(self):
        self.current_challenge = None
        self.challenges = [
            'blink_3_times',
            'turn_left',
            'turn_right',
            'open_mouth',
            'smile'
        ]
    
    def generate_challenge(self):
        """
        Generate a random challenge for the user.
        """
        self.current_challenge = np.random.choice(self.challenges)
        return self.current_challenge
    
    def verify_response(self, frame_sequence, challenge):
        """
        Verify if user completed the challenge.
        """
        if challenge == 'blink_3_times':
            return self._verify_blink_challenge(frame_sequence, 3)
        elif challenge == 'turn_left':
            return self._verify_turn_challenge(frame_sequence, 'left')
        elif challenge == 'turn_right':
            return self._verify_turn_challenge(frame_sequence, 'right')
        elif challenge == 'open_mouth':
            return self._verify_mouth_challenge(frame_sequence, 'open')
        elif challenge == 'smile':
            return self._verify_mouth_challenge(frame_sequence, 'smile')
        else:
            return False
    
    def _verify_blink_challenge(self, frame_sequence, n_blinks):
        """
        Verify user blinked n_blinks times.
        """
        blink_detector = BlinkDetector()
        blink_count = 0
        
        for frame in frame_sequence:
            if blink_detector.detect_blink(frame):
                blink_count += 1
        
        return blink_count >= n_blinks
    
    def _verify_turn_challenge(self, frame_sequence, direction):
        """
        Verify user turned head in specified direction.
        """
        # Analyze face orientation across frames
        orientations = []
        for frame in frame_sequence:
            orientation = self._estimate_head_orientation(frame)
            orientations.append(orientation)
        
        # Check if orientation changed in correct direction
        if direction == 'left':
            return any(o[0] < -20 for o in orientations)  # yaw
        else:
            return any(o[0] > 20 for o in orientations)
    
    def _estimate_head_orientation(self, frame):
        """
        Estimate head orientation (yaw, pitch, roll).
        """
        # Use 3D face landmark fitting
        landmarks = self._get_3d_landmarks(frame)
        
        # Calculate orientation
        # Simplified - use proper PnP in production
        yaw = np.arctan2(
            landmarks[45].x - landmarks[54].x,
            landmarks[45].z - landmarks[54].z
        )
        
        pitch = np.arctan2(
            landmarks[10].y - landmarks[152].y,
            landmarks[10].z - landmarks[152].z
        )
        
        roll = np.arctan2(
            landmarks[233].y - landmarks[454].y,
            landmarks[233].x - landmarks[454].x
        )
        
        return (np.degrees(yaw), np.degrees(pitch), np.degrees(roll))
```

---

### 4.5 Integrated Liveness Detection

```python
class IntegratedLivenessDetector:
    def __init__(self):
        self.blink_detector = BlinkDetector()
        self.movement_detector = HeadMovementDetector()
        self.challenge_detector = ChallengeResponseLiveness()
    
    def verify_liveness(self, frame_sequence, method='comprehensive'):
        """
        Verify liveness using multiple methods.
        """
        if method == 'comprehensive':
            # Use all methods
            blink_ok = self.blink_detector.verify_liveness(
                frame_sequence, min_blinks=2
            )
            movement_ok = self.movement_detector.verify_liveness(
                frame_sequence, min_movements=3
            )
            
            return blink_ok and movement_ok
        
        elif method == 'challenge':
            # Use challenge-response
            challenge = self.challenge_detector.generate_challenge()
            response_ok = self.challenge_detector.verify_response(
                frame_sequence, challenge
            )
            return response_ok
        
        elif method == 'passive':
            # Passive detection only
            return self.movement_detector.verify_liveness(
                frame_sequence, min_movements=2
            )
        
        return False
```

---

## 5. Edge Device Optimization

### 5.1 Model Quantization

**Strategies**:

1. **Post-Training Quantization**
```python
def quantize_model_post_training(model_path, output_path):
    """
    Quantize model after training.
    """
    # Load model
    model = tf.keras.models.load_model(model_path)
    
    # Convert to TensorFlow Lite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Enable optimizations
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Convert
    tflite_model = converter.convert()
    
    # Save
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    return tflite_model
```

2. **Quantization-Aware Training**
```python
def quantize_aware_training(model, train_data, val_data):
    """
    Train model with quantization awareness.
    """
    # Apply quantization
    quantize_model = tfmot.quantization.keras.quantize_model(model)
    
    # Compile
    quantize_model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Train
    quantize_model.fit(
        train_data,
        validation_data=val_data,
        epochs=50
    )
    
    return quantize_model
```

3. **Full Integer Quantization**
```python
def full_integer_quantization(model_path, representative_data, output_path):
    """
    Full integer quantization for edge devices.
    """
    model = tf.keras.models.load_model(model_path)
    
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Enable optimizations
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Set supported ops
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8
    ]
    
    # Set representative dataset
    def representative_dataset():
        for data in representative_data.take(100):
            yield [data]
    
    converter.representative_dataset = representative_dataset
    
    # Convert
    tflite_model = converter.convert()
    
    # Save
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    return tflite_model
```

---

### 5.2 Model Pruning

```python
def prune_model(model, train_data, val_data):
    """
    Prune model to reduce size.
    """
    # Apply pruning
    prune_low_magnitude = tfmot.sparsity.keras.prune_low_magnitude
    
    # Define pruning schedule
    pruning_params = {
        'pruning_schedule': tfmot.sparsity.keras.PolynomialDecay(
            initial_sparsity=0.0,
            final_sparsity=0.5,
            begin_step=0,
            end_step=len(train_data) * 10
        )
    }
    
    # Apply pruning
    model_for_pruning = prune_low_magnitude(model, **pruning_params)
    
    # Compile
    model_for_pruning.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Add pruning callback
    callbacks = [
        tfmot.sparsity.keras.UpdatePruningStep()
    ]
    
    # Fine-tune
    model_for_pruning.fit(
        train_data,
        validation_data=val_data,
        epochs=10,
        callbacks=callbacks
    )
    
    # Strip pruning wrappers
    model_for_export = tfmot.sparsity.keras.strip_pruning(model_for_pruning)
    
    return model_for_export
```

---

### 5.3 Knowledge Distillation

```python
def distill_model(teacher_model, student_model, train_data, val_data, temperature=3.0, alpha=0.5):
    """
    Distill knowledge from teacher to student model.
    """
    # Compile teacher
    teacher_model.compile(optimizer='adam', loss='binary_crossentropy')
    
    # Compile student
    student_model.compile(optimizer='adam', loss='binary_crossentropy')
    
    # Define distillation loss
    def distillation_loss(y_true, y_pred):
        # Teacher predictions (soft targets)
        teacher_pred = teacher_model(y_true, training=False)
        
        # Student predictions
        student_pred = student_model(y_true, training=True)
        
        # Soft targets with temperature
        soft_teacher = tf.nn.softmax(teacher_pred / temperature)
        soft_student = tf.nn.log_softmax(student_pred / temperature)
        
        # Distillation loss
        distill_loss = tf.keras.losses.KLDivergence()(soft_teacher, soft_student)
        
        # Student loss (hard targets)
        student_loss = tf.keras.losses.binary_crossentropy(y_true, student_pred)
        
        # Combined loss
        return alpha * distill_loss + (1 - alpha) * student_loss
    
    # Compile student with custom loss
    student_model.compile(
        optimizer='adam',
        loss=distillation_loss,
        metrics=['accuracy']
    )
    
    # Train
    student_model.fit(
        train_data,
        validation_data=val_data,
        epochs=50
    )
    
    return student_model
```

---

### 5.4 Neural Architecture Search (NAS)

```python
def search_optimal_architecture(input_shape, max_params=2_000_000):
    """
    Search for optimal architecture within parameter constraints.
    """
    # Define search space
    search_space = {
        'n_blocks': [3, 4, 5],
        'filters': [32, 64, 128, 256],
        'kernel_sizes': [3, 5, 7],
        'dropout_rates': [0.2, 0.3, 0.4, 0.5]
    }
    
    best_model = None
    best_accuracy = 0
    
    # Random search
    for iteration in range(50):
        # Sample architecture
        n_blocks = np.random.choice(search_space['n_blocks'])
        filters = np.random.choice(search_space['filters'], n_blocks)
        kernel_sizes = np.random.choice(search_space['kernel_sizes'], n_blocks)
        dropout_rates = np.random.choice(search_space['dropout_rates'], n_blocks)
        
        # Build model
        model = build_model(n_blocks, filters, kernel_sizes, dropout_rates)
        
        # Count parameters
        n_params = model.count_params()
        
        # Skip if too large
        if n_params > max_params:
            continue
        
        # Evaluate
        accuracy = evaluate_model(model)
        
        # Update best
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
    
    return best_model
```

---

### 5.5 Hardware-Specific Optimizations

**TensorFlow Lite for Microcontrollers**:
```python
# Convert for microcontrollers
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS_INT8
]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
tflite_model = converter.convert()
```

**OpenVINO for Intel CPUs**:
```python
from openvino.tools.mo import convert_model

# Convert to OpenVINO IR
ov_model = convert_model(
    'model.h5',
    output_dir='openvino_model',
    data_type='FP16'
)
```

**TensorRT for NVIDIA GPUs**:
```python
import tensorflow as tf

# Convert to TensorRT
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS,
    tf.lite.OpsSet.SELECT_TF_OPS
]
converter.experimental_new_converter = True
converter.experimental_new_quantizer = True
trt_model = converter.convert()
```

---

## 6. Implementation Phases

### Phase 1: Quick Wins (Weeks 1-2)

**Goals**: +3-5% accuracy improvement

**Tasks**:
- [ ] Implement advanced data augmentation (Mixup, CutMix)
- [ ] Add learning rate scheduling (One-Cycle, Cosine)
- [ ] Optimize face detection parameters
- [ ] Implement focal loss for class imbalance
- [ ] Add label smoothing
- [ ] Collect additional diverse data (5,000+ images)

**Expected Impact**: +3-5% accuracy

---

### Phase 2: Architectural Improvements (Weeks 3-6)

**Goals**: +5-8% accuracy improvement

**Tasks**:
- [ ] Implement multi-scale feature extraction
- [ ] Add spatial attention mechanisms
- [ ] Integrate residual connections
- [ ] Experiment with EfficientNet-style blocks
- [ ] Ablation studies on architectural changes

**Expected Impact**: +5-8% accuracy

---

### Phase 3: Advanced Training (Weeks 7-10)

**Goals**: +3-5% accuracy improvement

**Tasks**:
- [ ] Implement hyperparameter optimization (Optuna)
- [ ] Add progressive image sizing
- [ ] Implement curriculum learning
- [ ] Self-supervised pre-training experiments
- [ ] Hard example mining and active learning

**Expected Impact**: +3-5% accuracy

---

### Phase 4: Anti-Spoofing (Weeks 11-14)

**Goals**: Robust liveness detection

**Tasks**:
- [ ] Implement texture-based spoof detection
- [ ] Add blink detection
- [ ] Implement head movement detection
- [ ] Add challenge-response system
- [ ] Collect spoof dataset (photos, videos)
- [ ] Train and validate liveness detection

**Expected Impact**: 95%+ spoof detection rate

---

### Phase 5: Edge Optimization (Weeks 15-18)

**Goals**: Efficient edge deployment

**Tasks**:
- [ ] Implement model quantization
- [ ] Add model pruning
- [ ] Implement knowledge distillation
- [ ] Optimize for target edge devices
- [ ] Benchmark on edge hardware
- [ ] Deploy and test in production environment

**Expected Impact**: 3-5x speedup, 50-70% size reduction

---

### Phase 6: Production Deployment (Weeks 19-22)

**Goals**: Production-ready system

**Tasks**:
- [ ] Implement monitoring and logging
- [ ] Add error handling and fallbacks
- [ ] Performance optimization for production
- [ ] Security hardening
- [ ] Documentation and user guides
- [ ] Training for operators

**Expected Impact**: Production-ready deployment

---

## 7. Success Metrics

### 7.1 Accuracy Metrics

| Metric | Current | Target | Phase |
|--------|---------|--------|-------|
| Test Accuracy | 85-90% | 95%+ | Phase 3 |
| Validation Accuracy | 83-88% | 94%+ | Phase 3 |
| Cross-Subject Accuracy | 75-80% | 90%+ | Phase 2 |
| Real-time Accuracy | 80-85% | 92%+ | Phase 3 |

---

### 7.2 Robustness Metrics

| Metric | Current | Target | Phase |
|--------|---------|--------|-------|
| Lighting Robustness | 70-75% | 90%+ | Phase 1 |
| Pose Robustness | 65-70% | 85%+ | Phase 2 |
| Demographic Fairness | 75-80% | 92%+ | Phase 1 |
| Spoof Detection | 0% | 95%+ | Phase 4 |

---

### 7.3 Performance Metrics

| Metric | Current | Target | Phase |
|--------|---------|--------|-------|
| CPU FPS | 10-15 | 30+ | Phase 5 |
| GPU FPS | 40-50 | 100+ | Phase 5 |
| Edge TPU FPS | 5-10 | 30+ | Phase 5 |
| Model Size | 5MB | 1.5MB | Phase 5 |
| Memory Usage | 500MB | 100MB | Phase 5 |

---

### 7.4 Production Metrics

| Metric | Target | Phase |
|--------|--------|-------|
| Uptime | 99.9% | Phase 6 |
| Response Time | <100ms | Phase 6 |
| Error Rate | <1% | Phase 6 |
| False Positive Rate | <2% | Phase 3 |
| False Negative Rate | <3% | Phase 3 |

---

## Conclusion

This roadmap provides a comprehensive path to improve the sleep detection system across multiple dimensions:

- **Accuracy**: 85-90% → 95%+
- **Robustness**: Better handling of edge cases
- **Security**: Anti-spoofing and liveness detection
- **Performance**: 3-5x speedup on edge devices
- **Deployment**: Production-ready system

The phased approach ensures steady progress with measurable milestones at each stage. Regular evaluation and iteration will help achieve the target goals within the 3-4 month timeline.

---

*Document Version: 1.0*
*Last Updated: 2026-02-14*
