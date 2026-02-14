#!/usr/bin/env python
"""
Real-time sleep detection from webcam feed.

This script runs the trained sleep detection model on webcam video feed
with face detection and temporal smoothing.
"""

import argparse
import logging
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference import RealTimeSleepDetector, OptimizedSleepDetector

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Real-time sleep detection from webcam feed',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python scripts/detect_webcam.py --model models/sleep_detection.h5

  # With custom threshold and smoothing
  python scripts/detect_webcam.py --model models/sleep_detection.h5 --threshold 0.6 --smoothing 15

  # Optimized mode for better performance
  python scripts/detect_webcam.py --model models/sleep_detection.h5 --optimized --fps-limit 30

  # Use different camera
  python scripts/detect_webcam.py --model models/sleep_detection.h5 --camera 1

  # Without face detection (faster but less accurate)
  python scripts/detect_webcam.py --model models/sleep_detection.h5 --no-face-detection
        """
    )

    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to trained model file (.h5 or .keras)'
    )

    parser.add_argument(
        '--camera',
        type=int,
        default=0,
        help='Camera device ID (default: 0)'
    )

    parser.add_argument(
        '--threshold',
        type=float,
        default=0.5,
        help='Classification threshold for sleep detection (default: 0.5)'
    )

    parser.add_argument(
        '--smoothing',
        type=int,
        default=10,
        help='Number of frames for temporal smoothing (default: 10)'
    )

    parser.add_argument(
        '--no-face-detection',
        action='store_true',
        help='Disable face detection (faster but less accurate)'
    )

    parser.add_argument(
        '--optimized',
        action='store_true',
        help='Use optimized detector with performance enhancements'
    )

    parser.add_argument(
        '--fps-limit',
        type=int,
        default=None,
        help='Limit FPS to specified value (default: unlimited)'
    )

    parser.add_argument(
        '--skip-frames',
        type=int,
        default=0,
        help='Number of frames to skip between predictions (default: 0)'
    )

    parser.add_argument(
        '--image-size',
        type=int,
        nargs=2,
        default=[128, 128],
        help='Image size for model input (default: 128 128)'
    )

    parser.add_argument(
        '--no-confidence',
        action='store_true',
        help='Hide confidence score display'
    )

    parser.add_argument(
        '--no-fps',
        action='store_true',
        help='Hide FPS counter display'
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    model_path = Path(args.model)
    if not model_path.exists():
        logger.error(f"Model file not found: {model_path}")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("Real-Time Sleep Detection")
    logger.info("=" * 60)
    logger.info(f"Model: {model_path}")
    logger.info(f"Camera ID: {args.camera}")
    logger.info(f"Threshold: {args.threshold}")
    logger.info(f"Smoothing Window: {args.smoothing} frames")
    logger.info(f"Image Size: {args.image_size[0]}x{args.image_size[1]}")
    logger.info(f"Face Detection: {'Enabled' if not args.no_face_detection else 'Disabled'}")
    logger.info(f"Optimized Mode: {'Yes' if args.optimized else 'No'}")
    logger.info(f"FPS Limit: {args.fps_limit if args.fps_limit else 'Unlimited'}")
    logger.info(f"Frame Skipping: {args.skip_frames}")
    logger.info("=" * 60)
    logger.info("Press 'q' to quit")
    logger.info("=" * 60)

    try:
        if args.optimized:
            logger.info("Initializing optimized detector...")
            detector = OptimizedSleepDetector(
                model_path=str(model_path),
                image_size=tuple(args.image_size),
                threshold=args.threshold,
                smoothing_window=args.smoothing,
                use_face_detection=not args.no_face_detection,
                display_confidence=not args.no_confidence,
                display_fps=not args.no_fps
            )
        else:
            logger.info("Initializing standard detector...")
            detector = RealTimeSleepDetector(
                model_path=str(model_path),
                image_size=tuple(args.image_size),
                threshold=args.threshold,
                smoothing_window=args.smoothing,
                use_face_detection=not args.no_face_detection,
                display_confidence=not args.no_confidence,
                display_fps=not args.no_fps
            )

        logger.info("Starting video capture...")
        detector.run(
            camera_id=args.camera,
            fps_limit=args.fps_limit,
            skip_frames=args.skip_frames,
            display=True
        )

    except KeyboardInterrupt:
        logger.info("\nDetection stopped by user")

    except Exception as e:
        logger.error(f"Error during detection: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)

    logger.info("Detection completed")


if __name__ == '__main__':
    main()
