# Data Collection Guidelines for Sleep Detection

## Overview
This document provides comprehensive guidelines for collecting high-quality dataset images for training a sleep detection CNN model.

---

## Table of Contents
1. [Equipment Setup](#equipment-setup)
2. [Awake State Collection](#awake-state-collection)
3. [Sleeping State Collection](#sleeping-state-collection)
4. [Image Quality Standards](#image-quality-standards)
5. [Diversity Requirements](#diversity-requirements)
6. [Best Practices](#best-practices)
7. [Common Mistakes to Avoid](#common-mistakes-to-avoid)
8. [Organizing Collected Data](#organizing-collected-data)

---

## Equipment Setup

### Camera Requirements
- **Minimum Resolution**: 640x480 pixels
- **Recommended Resolution**: 1280x720 or higher
- **Frame Rate**: 30 FPS minimum
- **Focus**: Auto-focus or manual focus on face
- **Stability**: Tripod or stable surface recommended

### Lighting
- **Natural Light**: Best option when available
- **Artificial Light**: Soft, diffused lighting
- **Avoid**: Harsh shadows, backlighting, direct flash
- **Consistency**: Maintain consistent lighting across sessions

### Camera Positioning
- **Distance**: 0.5-1.5 meters from subject
- **Angle**: Eye-level or slightly below
- **Orientation**: Horizontal (landscape) preferred
- **Framing**: Face should occupy 30-70% of frame

### Background
- **Simple**: Neutral or non-distracting background
- **Consistent**: Same background preferred for each subject
- **Contrast**: Background should contrast with subject
- **Avoid**: Busy patterns, moving elements

---

## Awake State Collection

### Guidelines

#### 1. Eye Visibility
- Eyes must be clearly open and visible
- No sunglasses or eye coverings
- Both eyes should be in frame
- Eyes should be looking at camera or slightly off-center

#### 2. Facial Expressions
Collect varied expressions:
- Neutral/calm expression
- Slight smile
- Talking/moving mouth
- Slight head tilt
- Different gaze directions

#### 3. Head Orientations
- Frontal view (60-70% of images)
- Slight left turn (±15°)
- Slight right turn (±15°)
- Slight upward tilt
- Slight downward tilt

#### 4. Lighting Conditions
- Bright, even lighting on face
- No harsh shadows on eyes
- Eyes should be clearly illuminated
- Avoid direct light in subject's eyes

#### 5. Pose Variations
- Upright sitting position
- Relaxed sitting position
- Leaning forward slightly
- Different shoulder positions

#### 6. Distance Variations
- Close-up (face fills 50-70% of frame)
- Medium shot (face fills 30-50% of frame)
- Slight variations in distance

### Collection Protocol

#### Per Subject (Recommended)
- **Minimum**: 50 awake images
- **Target**: 100-200 awake images
- **Distribution**:
  - Frontal: 30-40%
  - Slight turns: 20-30%
  - Expressions: 20-30%
  - Variations: 10-20%

#### Video Capture Method
1. Record 2-5 minute video per subject
2. Extract frames every 2-3 seconds
3. Review and select best frames
4. Remove poor quality frames
5. Ensure diversity in selected frames

---

## Sleeping State Collection

### Guidelines

#### 1. Eye State
- Eyes must be clearly closed
- No partial eye opening
- Eyelids relaxed (no squinting)
- No rapid eye movements visible

#### 2. Facial Relaxation
- Relaxed facial muscles
- No tension in forehead
- Relaxed jaw and mouth
- Natural sleeping posture

#### 3. Sleeping Positions
- Head on pillow (front/side view)
- Head on arm or surface
- Reclined position
- Varied angles while sleeping

#### 4. Head Orientations
- Face up (supine): 40-50%
- Face to side: 30-40%
- Slight variations: 10-20%

#### 5. Natural Appearance
- Avoid posing for camera
- Natural sleep state
- No staged expressions
- Relaxed breathing patterns

#### 6. Camera Distance
- Similar to awake collection
- Consistent framing
- Face clearly visible
- No extreme close-ups

### Collection Protocol

#### Per Subject (Recommended)
- **Minimum**: 50 sleeping images
- **Target**: 100-200 sleeping images
- **Distribution**:
  - Face up: 40-50%
  - Face to side: 30-40%
  - Variations: 10-20%

#### Video Capture Method
1. Record 2-5 minute video while subject sleeps
2. Extract frames every 2-3 seconds
3. Review and select best frames
4. Remove frames with eye movement or awakening
5. Ensure diversity in positions

#### Important Notes
- Obtain consent before recording sleeping subjects
- Ensure subject is actually sleeping (not pretending)
- Capture during deep sleep phases if possible
- Avoid capturing during REM sleep (eye movements)

---

## Image Quality Standards

### Resolution
- **Minimum**: 64x64 pixels
- **Recommended**: 128x128 pixels or higher
- **Capture**: 1280x720 or higher (resize later)
- **Aspect Ratio**: Maintain original or crop to square

### Brightness
- **Range**: 80-180 out of 255 (average)
- **Avoid**: Extremely dark (<50) or bright (>200)
- **Check**: Face should be clearly visible
- **Test**: Convert to grayscale, check histogram

### Contrast
- **Minimum**: Standard deviation > 30
- **Recommended**: Standard deviation > 50
- **Check**: Clear edge definition
- **Avoid**: Flat, washed-out images

### Sharpness
- **Laplacian Variance**: > 100
- **Recommended**: > 150
- **Check**: Eyes and features are sharp
- **Avoid**: Blur, motion blur, out-of-focus

### Noise
- **Minimal**: Low sensor noise
- **Avoid**: High ISO noise
- **Check**: Clean, professional appearance
- **Fix**: Use lower ISO, better lighting

### File Format
- **Format**: JPEG (quality 85-95) or PNG
- **Color Space**: RGB (3 channels)
- **Size**: 10-100 KB per image (after resize)
- **Compression**: Minimal compression artifacts

---

## Diversity Requirements

### Subject Diversity
Collect from multiple subjects to ensure model generalization:

#### Minimum Requirements
- **Subjects**: 5-10 different people
- **Age Range**: 18-65 years (adults only)
- **Gender**: Mixed (if applicable)
- **Ethnicity**: Diverse representation

#### Ideal Distribution
- **Subjects**: 15-25 different people
- **Age Groups**: 
  - 18-30: 30%
  - 31-50: 40%
  - 51-65: 30%
- **Gender**: Balanced representation
- **Ethnicity**: Diverse backgrounds

### Environmental Diversity

#### Lighting Conditions
- Natural daylight (40-50%)
- Artificial indoor lighting (30-40%)
- Mixed lighting (10-20%)

#### Time of Day
- Morning: 30%
- Afternoon: 40%
- Evening: 30%

#### Backgrounds
- Neutral/wall: 50%
- Varied indoor: 30%
- Different settings: 20%

### Pose Diversity

#### Head Orientation Distribution
- Frontal: 50-60%
- Slight turns: 30-40%
- Variations: 10-20%

#### Distance Distribution
- Close-up: 20-30%
- Medium: 50-60%
- Slight variations: 10-20%

### Expression Diversity (Awake)
- Neutral: 40%
- Slight smile: 30%
- Talking: 20%
- Variations: 10%

---

## Best Practices

### Before Collection
1. **Plan Ahead**
   - Determine number of subjects needed
   - Set up equipment and test
   - Prepare collection schedule
   - Create naming convention

2. **Obtain Consent**
   - Explain purpose of data collection
   - Get written consent if required
   - Explain privacy measures
   - Allow opt-out at any time

3. **Test Equipment**
   - Check camera focus
   - Test lighting conditions
   - Verify audio (if recording video)
   - Test storage capacity

### During Collection
1. **Monitor Quality**
   - Check preview regularly
   - Adjust focus if needed
   - Monitor lighting changes
   - Watch for subject movement

2. **Maintain Consistency**
   - Keep camera position steady
   - Maintain consistent lighting
   - Use same settings per session
   - Document any changes

3. **Capture Variety**
   - Change poses regularly
   - Vary expressions
   - Capture different angles
   - Mix up lighting when possible

4. **Take Notes**
   - Subject ID and demographics
   - Date and time
   - Lighting conditions
   - Any issues or observations

### After Collection
1. **Review Footage**
   - Watch entire video
   - Mark good segments
   - Note issues (blur, movement)
   - Identify best frames

2. **Extract Frames**
   - Extract at 2-3 second intervals
   - Review each extracted frame
   - Remove poor quality frames
   - Ensure balance between classes

3. **Quality Check**
   - Verify face visibility
   - Check lighting quality
   - Ensure proper labeling
   - Remove duplicates

4. **Organize Files**
   - Rename files systematically
   - Place in correct directories
   - Update documentation
   - Backup data

---

## Common Mistakes to Avoid

### Critical Mistakes

#### 1. Insufficient Diversity
- **Problem**: Only one subject or similar subjects
- **Impact**: Model overfits to specific features
- **Solution**: Collect from diverse subjects

#### 2. Poor Lighting
- **Problem**: Dark, backlit, or uneven lighting
- **Impact**: Model cannot see features clearly
- **Solution**: Use bright, even lighting

#### 3. Wrong Labels
- **Problem**: Mislabeled awake/sleeping states
- **Impact**: Model learns incorrect patterns
- **Solution**: Double-check all labels

#### 4. Low Quality Images
- **Problem**: Blurry, noisy, or corrupted images
- **Impact**: Poor model performance
- **Solution**: Monitor quality during collection

#### 5. Eye Occlusion
- **Problem**: Eyes covered by hair, hands, glasses
- **Impact**: Cannot learn eye state patterns
- **Solution**: Ensure eyes are visible

### Common Issues

#### 6. Extreme Angles
- **Problem**: Profile views only
- **Impact**: Limited generalization
- **Solution**: Include frontal views

#### 7. Class Imbalance
- **Problem**: One class has many more images
- **Impact**: Model biased toward majority class
- **Solution**: Balance classes (±30%)

#### 8. Temporal Correlation
- **Problem**: Consecutive frames from video
- **Impact**: Training/validation data leakage
- **Solution**: Extract frames with gaps

#### 9. Inconsistent Framing
- **Problem**: Varying distances and positions
- **Impact**: Model struggles with scale
- **Solution**: Maintain consistent framing

#### 10. Mixed States
- **Problem**: Images showing ambiguous states
- **Impact**: Confuses model
- **Solution**: Remove ambiguous samples

### Avoidable Mistakes

#### 11. Small Dataset
- **Problem**: Too few images per class
- **Impact**: Underfitting, poor performance
- **Solution**: Minimum 1,000 images per class

#### 12. No Augmentation Testing
- **Problem**: Augmentation distorts features
- **Impact**: Degraded performance
- **Solution**: Test augmentation on samples

#### 13. Poor File Organization
- **Problem**: Random filenames, mixed directories
- **Impact**: Difficult to manage and debug
- **Solution**: Use systematic naming

#### 14. No Documentation
- **Problem**: Unknown collection details
- **Impact**: Hard to reproduce or improve
- **Solution**: Document everything

#### 15. Privacy Issues
- **Problem**: No consent, identifiable info
- **Impact**: Legal and ethical issues
- **Solution**: Obtain consent, protect privacy

---

## Organizing Collected Data

### Directory Structure
```
data/raw/
├── awake/
│   ├── subject001_awake_001.jpg
│   ├── subject001_awake_002.jpg
│   ├── subject002_awake_001.jpg
│   └── ...
└── sleeping/
    ├── subject001_sleeping_001.jpg
    ├── subject001_sleeping_002.jpg
    ├── subject002_sleeping_001.jpg
    └── ...
```

### Naming Convention
```
{subject_id}_{class}_{sequence_number}.{extension}

Examples:
- subject001_awake_001.jpg
- subject002_sleeping_045.jpg
- subject015_awake_123.png
```

### Documentation Template
```markdown
# Data Collection Log

## Subject Information
- Subject ID: 001
- Age: 28
- Gender: F
- Ethnicity: Asian

## Collection Date
- Date: 2025-02-14
- Time: 14:30-15:15
- Session Duration: 45 minutes

## Conditions
- Lighting: Natural daylight
- Background: Neutral wall
- Camera Position: Eye-level, 1m distance

## Images Collected
- Awake: 85 images
- Sleeping: 78 images
- Total: 163 images

## Quality Notes
- All images good quality
- Slight glare on some images (removed)
- Subject moved during session (noted)

## Issues
- None
```

### Metadata File (Optional)
```json
{
  "dataset_version": "1.0",
  "collection_date": "2025-02-14",
  "total_subjects": 15,
  "total_images": 5000,
  "awake_images": 2500,
  "sleeping_images": 2500,
  "subjects": [
    {
      "subject_id": "001",
      "age": 28,
      "gender": "F",
      "awake_count": 85,
      "sleeping_count": 78
    }
  ]
}
```

---

## Quality Assurance Checklist

### Pre-Collection
- [ ] Camera tested and working
- [ ] Lighting verified
- [ ] Consent obtained
- [ ] Naming convention decided
- [ ] Directory structure created

### During Collection
- [ ] Face clearly visible
- [ ] Eyes visible in frame
- [ ] Good lighting on face
- [ ] No extreme angles
- [ ] Variety captured

### Post-Collection
- [ ] All files extracted
- [ ] Quality verified
- [ ] Labels checked
- [ ] Duplicates removed
- [ ] Organized properly

### Before Training
- [ ] Validation script run
- [ ] All issues resolved
- [ ] Dataset documented
- [ ] Backup created
- [ ] Ready for use

---

## Recommended Workflow

### Phase 1: Preparation (Day 1)
1. Set up equipment and test
2. Create directory structure
3. Define naming convention
4. Prepare consent forms

### Phase 2: Collection (Days 2-7)
1. Collect from 2-3 subjects per day
2. Follow guidelines for each class
3. Take detailed notes
4. Review footage daily

### Phase 3: Processing (Days 8-10)
1. Extract frames from videos
2. Review and select best frames
3. Rename files systematically
4. Organize into directories

### Phase 4: Quality Control (Day 11)
1. Run validation script
2. Review and fix issues
3. Verify labels
4. Check class balance

### Phase 5: Documentation (Day 12)
1. Complete collection logs
2. Create metadata file
3. Document any issues
4. Create backup

---

## Example Collection Session

### Setup
- Camera: Webcam 1280x720 @ 30fps
- Distance: 1 meter from subject
- Lighting: Natural daylight from window
- Background: Neutral beige wall
- Time: 14:00-15:30

### Awake Collection (30 minutes)
1. 5 minutes: Frontal, neutral expression
2. 5 minutes: Slight turns, neutral
3. 5 minutes: Different expressions
4. 5 minutes: Talking variations
5. 5 minutes: Distance variations
6. 5 minutes: Lighting variations (if possible)

### Sleeping Collection (45 minutes)
1. Wait for subject to fall asleep (5-10 minutes)
2. Record 30-35 minutes of sleep
3. Capture different positions as subject moves
4. Ensure eyes remain closed
5. Stop if subject shows signs of waking

### Post-Session
1. Extract frames every 2-3 seconds
2. Review and select ~100 awake frames
3. Review and select ~100 sleeping frames
4. Rename files using convention
5. Place in appropriate directories
6. Update collection log

---

## Estimated Timeline

### Small Dataset (1,000 images)
- Preparation: 1 day
- Collection: 2-3 days (2-3 subjects)
- Processing: 1 day
- Quality Control: 0.5 day
- **Total**: 4-5 days

### Medium Dataset (5,000 images)
- Preparation: 1 day
- Collection: 5-7 days (5-10 subjects)
- Processing: 2-3 days
- Quality Control: 1 day
- **Total**: 9-12 days

### Large Dataset (10,000+ images)
- Preparation: 1-2 days
- Collection: 10-14 days (15-25 subjects)
- Processing: 3-5 days
- Quality Control: 2 days
- **Total**: 16-23 days

---

## Resources and Tools

### Equipment
- Camera: Webcam, DSLR, or smartphone
- Tripod: For stable camera positioning
- Lighting: Natural light, softbox, or ring light
- Background: Neutral wall or backdrop
- Storage: External hard drive or cloud storage

### Software
- Video Recording: OBS, built-in camera app
- Frame Extraction: FFmpeg, OpenCV
- Image Processing: PIL, OpenCV
- Quality Check: Custom validation script

### Documentation
- Collection Log: Spreadsheet or text file
- Metadata: JSON or YAML format
- Notes: Text editor or notebook

---

## Troubleshooting

### Issue: Dark Images
**Solution**: 
- Increase lighting
- Move closer to light source
- Use reflector or white board
- Adjust camera exposure

### Issue: Blurry Images
**Solution**:
- Check camera focus
- Use tripod or stable surface
- Increase lighting (allows faster shutter)
- Reduce subject movement

### Issue: Eye Not Visible
**Solution**:
- Adjust camera angle
- Remove hair or glasses
- Change head position
- Ensure subject faces camera

### Issue: Backlighting
**Solution**:
- Position subject facing light
- Move away from bright windows
- Use fill light
- Adjust camera exposure

### Issue: Small Dataset
**Solution**:
- Collect from more subjects
- Increase capture time
- Use data augmentation
- Consider synthetic data

---

## Safety and Ethics

### Privacy
- Obtain informed consent
- Explain data usage
- Allow opt-out
- Secure storage of data

### Safety
- Ensure subject comfort
- Don't disturb sleep
- Take breaks as needed
- Respect boundaries

### Ethics
- Use data responsibly
- Don't share without permission
- Follow data protection laws
- Consider anonymization if needed

---

## Conclusion

Following these guidelines will ensure you collect a high-quality dataset that enables training of a robust sleep detection model. Key points to remember:

1. **Quality Over Quantity**: Better to have fewer high-quality images than many poor ones
2. **Diversity is Key**: Collect from various subjects, conditions, and poses
3. **Consistency Matters**: Maintain consistent setup and quality across sessions
4. **Document Everything**: Keep detailed records of collection process
5. **Quality Control**: Validate data before training

With proper planning and execution, you can create a dataset that leads to excellent model performance.

---

**Document Version**: 1.0  
**Last Updated**: 2025-02-14  
**Maintainer**: Dataset Engineering Team
