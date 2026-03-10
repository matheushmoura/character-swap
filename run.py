#!/usr/bin/env python3
"""
Character Swap — CLI script using Wan 2.2 Animate (Wan-AI/Wan2.2-Animate-14B).

Modes:
  replace   Replaces the character in the video with the one in the reference
            image, preserving motion, scene, and camera. (default)
  animate   Animates the reference character image using the motion from the
            input video.

Setup:
  1. Clone the official repo:
       git clone https://github.com/Wan-Video/Wan2.2 ./wan_repo

  2. Download model weights (includes process_checkpoint):
       huggingface-cli download Wan-AI/Wan2.2-Animate-14B --local-dir ./weights

  3. Install dependencies:
       pip install -r requirements.txt

Usage:
  # Replace mode (default)
  python run.py \\
    --video input.mp4 \\
    --reference character.jpg \\
    --output result.mp4 \\
    --mode replace \\
    --wan-repo ./wan_repo \\
    --process-checkpoint ./weights/process_checkpoint

  # Animate mode
  python run.py \\
    --video motion.mp4 \\
    --reference character.jpg \\
    --output animated.mp4 \\
    --mode animate \\
    --wan-repo ./wan_repo \\
    --process-checkpoint ./weights/process_checkpoint

  # Skip preprocessing if already done
  python run.py \\
    --video input.mp4 \\
    --reference character.jpg \\
    --output result.mp4 \\
    --mode replace \\
    --preprocess-dir ./preprocess_results \\
    --skip-preprocess
"""

import argparse
import os
import shutil
import tempfile
from character_swap import CharacterSwap, VoiceChanger, VoiceChangerError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Character swap using Wan 2.2 Animate",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Required ---
    parser.add_argument(
        "--video", "-v",
        required=True,
        help="Path to the input video",
    )
    parser.add_argument(
        "--reference", "-r",
        required=True,
        help="Path to the reference character image",
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Path for the output video (.mp4)",
    )

    # --- Mode ---
    parser.add_argument(
        "--mode", "-m",
        choices=["replace", "animate"],
        default="replace",
        help=(
            "replace: swap character in video keeping scene/motion. "
            "animate: animate reference image with video motion."
        ),
    )

    # --- Model / paths ---
    parser.add_argument(
        "--model",
        default=CharacterSwap.DEFAULT_MODEL,
        help="HuggingFace model ID (Diffusers version of Wan2.2-Animate-14B)",
    )
    parser.add_argument(
        "--wan-repo",
        default=None,
        help="Path to the cloned Wan-Video/Wan2.2 GitHub repo (needed for preprocessing)",
    )
    parser.add_argument(
        "--process-checkpoint",
        default=None,
        help="Path to process_checkpoint directory (inside model weights folder)",
    )

    # --- Preprocessing ---
    preprocess_group = parser.add_argument_group("Preprocessing")
    preprocess_group.add_argument(
        "--preprocess-dir",
        default=None,
        help="Directory to store/read preprocessed files (default: <output_dir>/preprocess_results)",
    )
    preprocess_group.add_argument(
        "--skip-preprocess",
        action="store_true",
        help=(
            "Skip preprocessing and use files already in --preprocess-dir. "
            "Expected files: src_pose.mp4, src_face.mp4 "
            "(+ src_bg.mp4, src_mask.mp4 for replace mode)."
        ),
    )
    preprocess_group.add_argument(
        "--resolution",
        nargs=2,
        type=int,
        metavar=("WIDTH", "HEIGHT"),
        default=[1280, 720],
        help="Output resolution as WIDTH HEIGHT",
    )

    # --- Generation ---
    gen_group = parser.add_argument_group("Generation")
    gen_group.add_argument(
        "--prompt", "-p",
        default="People in the video are doing actions.",
        help="Text prompt to guide generation",
    )
    gen_group.add_argument(
        "--steps",
        type=int,
        default=20,
        help="Number of denoising steps",
    )
    gen_group.add_argument(
        "--guidance-scale",
        type=float,
        default=1.0,
        help="Classifier-free guidance scale",
    )
    gen_group.add_argument(
        "--segment-frame-length",
        type=int,
        default=77,
        help="Frames processed per inference segment",
    )
    gen_group.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )

    # --- Hardware ---
    parser.add_argument(
        "--device",
        default=None,
        choices=["cuda", "cpu"],
        help="Compute device (default: auto-detect)",
    )

    # --- Voice changer (optional) ---
    voice_group = parser.add_argument_group(
        "Voice Changer (ElevenLabs S2S)",
        "When --voice-id is provided, the audio track of the output video is\n"
        "converted to the target voice using ElevenLabs Speech-to-Speech.\n"
        "Requires ffmpeg installed on the system.",
    )
    voice_group.add_argument(
        "--voice-id",
        default=None,
        help=(
            "ElevenLabs voice ID to convert the audio to. "
            "Omit to skip voice conversion. "
            "See README for how to obtain a voice ID."
        ),
    )
    voice_group.add_argument(
        "--elevenlabs-api-key",
        default=None,
        help="ElevenLabs API key (default: ELEVENLABS_API_KEY env var)",
    )
    voice_group.add_argument(
        "--voice-stability",
        type=float,
        default=0.5,
        metavar="0.0-1.0",
        help="Voice stability. Higher = more consistent delivery.",
    )
    voice_group.add_argument(
        "--voice-similarity",
        type=float,
        default=0.75,
        metavar="0.0-1.0",
        help="Similarity boost to the target voice.",
    )
    voice_group.add_argument(
        "--voice-style",
        type=float,
        default=0.0,
        metavar="0.0-1.0",
        help="Style exaggeration. Keep at 0.0 for most stable output.",
    )
    voice_group.add_argument(
        "--voice-model",
        default=VoiceChanger.DEFAULT_MODEL,
        help="ElevenLabs S2S model ID.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Validate required paths when not skipping preprocessing
    if not args.skip_preprocess:
        if not args.wan_repo:
            print(
                "ERROR: --wan-repo is required for preprocessing.\n"
                "Clone the repo: git clone https://github.com/Wan-Video/Wan2.2 ./wan_repo\n"
                "Or use --skip-preprocess if preprocessing was already done."
            )
            raise SystemExit(1)
        if not args.process_checkpoint:
            print(
                "ERROR: --process-checkpoint is required for preprocessing.\n"
                "It is located inside the downloaded model weights folder.\n"
                "Or use --skip-preprocess if preprocessing was already done."
            )
            raise SystemExit(1)

    # Build preprocessed dict if skipping
    preprocessed = None
    if args.skip_preprocess:
        preprocess_dir = args.preprocess_dir
        if not preprocess_dir:
            print("ERROR: --preprocess-dir must be set when using --skip-preprocess.")
            raise SystemExit(1)

        preprocessed = {
            "pose_video": os.path.join(preprocess_dir, "src_pose.mp4"),
            "face_video": os.path.join(preprocess_dir, "src_face.mp4"),
        }
        if args.mode == "replace":
            preprocessed["background_video"] = os.path.join(preprocess_dir, "src_bg.mp4")
            preprocessed["mask_video"] = os.path.join(preprocess_dir, "src_mask.mp4")

        missing = [k for k, v in preprocessed.items() if not os.path.exists(v)]
        if missing:
            print(f"ERROR: Missing preprocessed files in {preprocess_dir}: {missing}")
            raise SystemExit(1)

    # Initialize model
    swapper = CharacterSwap(
        model_id=args.model,
        process_checkpoint=args.process_checkpoint,
        wan_repo_path=args.wan_repo,
        device=args.device,
    )

    width, height = args.resolution

    output = swapper.swap(
        video_path=args.video,
        reference_image_path=args.reference,
        output_path=args.output,
        mode=args.mode,
        prompt=args.prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        height=height,
        width=width,
        segment_frame_length=args.segment_frame_length,
        seed=args.seed,
        preprocess_save_path=args.preprocess_dir,
        preprocessed=preprocessed,
    )

    # --- Voice changer (optional, non-destructive) ---
    if args.voice_id:
        print("\nStarting voice conversion (ElevenLabs S2S)...")

        voice_changer = VoiceChanger(
            voice_id=args.voice_id,
            api_key=args.elevenlabs_api_key,
            model_id=args.voice_model,
            stability=args.voice_stability,
            similarity_boost=args.voice_similarity,
            style=args.voice_style,
        )

        # Write to a temp file first; replace output only on success.
        # Audio is extracted from the original input video because the
        # generated video has no audio track.
        output_dir = os.path.dirname(os.path.abspath(output))
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".mp4", dir=output_dir)
        os.close(tmp_fd)

        try:
            voice_changer.process_video(output, tmp_path, audio_source=args.video)
            shutil.move(tmp_path, output)
            print(f"Voice conversion applied to: {output}")
        except VoiceChangerError as exc:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            print(f"\nWARNING: Voice conversion failed — {exc}")
            print("The video without voice conversion was kept.")

    print(f"\nDone! Output saved to: {output}")


if __name__ == "__main__":
    main()
