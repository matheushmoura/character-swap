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

  # Process full long video in 10-second chunks
  python run.py \\
    --video input.mp4 \\
    --reference character.jpg \\
    --output result.mp4 \\
    --chunk-seconds 10 \\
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
import subprocess
import sys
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
    preprocess_group.add_argument(
        "--chunk-seconds",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Process the video in chunks of N seconds. "
            "Use this for long videos that would otherwise exhaust RAM. "
            "Chunks are preprocessed sequentially (before model loading), "
            "then inference runs on each chunk and results are concatenated."
        ),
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


def run_preprocess(wan_repo, process_checkpoint, video_path, reference_path, save_dir, width, height, mode):
    """Run the preprocessing subprocess and return the output file dict."""
    preprocess_script = os.path.abspath(os.path.join(
        wan_repo, "wan", "modules", "animate", "preprocess", "preprocess_data.py"
    ))
    abs_save = os.path.abspath(save_dir)
    os.makedirs(abs_save, exist_ok=True)

    cmd = [
        sys.executable, preprocess_script,
        "--ckpt_path", os.path.abspath(process_checkpoint),
        "--video_path", os.path.abspath(video_path),
        "--refer_path", os.path.abspath(reference_path),
        "--save_path", abs_save,
        "--resolution_area", str(width), str(height),
    ]
    if mode == "animate":
        cmd.append("--retarget_flag")
    elif mode == "replace":
        cmd += ["--iterations", "3", "--k", "7", "--w_len", "1", "--h_len", "1", "--replace_flag"]

    print(f"Running preprocessing ({mode} mode)...")
    print("CMD:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=os.path.abspath(wan_repo))

    result = {
        "pose_video": os.path.join(abs_save, "src_pose.mp4"),
        "face_video": os.path.join(abs_save, "src_face.mp4"),
    }
    if mode == "replace":
        result["background_video"] = os.path.join(abs_save, "src_bg.mp4")
        result["mask_video"] = os.path.join(abs_save, "src_mask.mp4")

    missing = [k for k, v in result.items() if not os.path.exists(v)]
    if missing:
        raise RuntimeError(f"Preprocessing finished but expected files not found: {missing}")

    return result


def split_video(video_path, chunk_seconds, output_dir):
    """Split video into fixed-duration chunks using ffmpeg. Returns sorted list of paths."""
    os.makedirs(output_dir, exist_ok=True)
    chunk_pattern = os.path.join(output_dir, "chunk_%04d.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-i", os.path.abspath(video_path),
        "-c", "copy",
        "-f", "segment",
        "-segment_time", str(chunk_seconds),
        "-reset_timestamps", "1",
        chunk_pattern,
    ], check=True)
    return sorted(
        os.path.join(output_dir, f)
        for f in os.listdir(output_dir)
        if f.startswith("chunk_") and f.endswith(".mp4")
    )


def concat_videos(video_paths, output_path):
    """Concatenate video files using ffmpeg concat demuxer."""
    list_fd, list_path = tempfile.mkstemp(suffix=".txt")
    try:
        with os.fdopen(list_fd, "w") as f:
            for p in video_paths:
                f.write(f"file '{os.path.abspath(p)}'\n")
        subprocess.run([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", list_path, "-c", "copy", output_path,
        ], check=True)
    finally:
        if os.path.exists(list_path):
            os.unlink(list_path)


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

    width, height = args.resolution
    output_dir = os.path.dirname(os.path.abspath(args.output)) or "."
    base_preprocess_dir = args.preprocess_dir or os.path.join(output_dir, "preprocess_results")

    # ------------------------------------------------------------------ #
    #  CHUNKED MODE                                                        #
    # ------------------------------------------------------------------ #
    if args.chunk_seconds and not args.skip_preprocess:
        chunks_dir = os.path.join(output_dir, "_chunks")
        preprocess_base = os.path.join(output_dir, "_preprocess_chunks")
        inference_outputs_dir = os.path.join(output_dir, "_inference_chunks")
        os.makedirs(inference_outputs_dir, exist_ok=True)

        # 1. Split video
        print(f"\nSplitting video into {args.chunk_seconds}s chunks...")
        chunk_files = split_video(args.video, args.chunk_seconds, chunks_dir)
        print(f"  {len(chunk_files)} chunks created.")

        # 2. Preprocess ALL chunks BEFORE loading the model (saves RAM)
        preprocessed_chunks = []
        for i, chunk_path in enumerate(chunk_files):
            chunk_preprocess_dir = os.path.join(preprocess_base, f"chunk_{i:04d}")
            expected = {
                "pose_video": os.path.join(chunk_preprocess_dir, "src_pose.mp4"),
                "face_video": os.path.join(chunk_preprocess_dir, "src_face.mp4"),
            }
            if args.mode == "replace":
                expected["background_video"] = os.path.join(chunk_preprocess_dir, "src_bg.mp4")
                expected["mask_video"] = os.path.join(chunk_preprocess_dir, "src_mask.mp4")

            if all(os.path.exists(v) for v in expected.values()):
                print(f"\nChunk {i+1}/{len(chunk_files)}: reusing existing preprocessed results.")
                preprocessed_chunks.append(expected)
            else:
                print(f"\nChunk {i+1}/{len(chunk_files)}: preprocessing {os.path.basename(chunk_path)}...")
                result = run_preprocess(
                    args.wan_repo, args.process_checkpoint,
                    chunk_path, args.reference,
                    chunk_preprocess_dir, width, height, args.mode,
                )
                preprocessed_chunks.append(result)

        # 3. Load model ONCE after all preprocessing is done
        print("\nAll chunks preprocessed. Loading model...")
        swapper = CharacterSwap(
            model_id=args.model,
            process_checkpoint=args.process_checkpoint,
            wan_repo_path=args.wan_repo,
            device=args.device,
        )

        # 4. Run inference on each chunk
        chunk_outputs = []
        for i, (chunk_path, preprocessed) in enumerate(zip(chunk_files, preprocessed_chunks)):
            chunk_output = os.path.join(inference_outputs_dir, f"chunk_{i:04d}.mp4")
            if os.path.exists(chunk_output):
                print(f"\nChunk {i+1}/{len(chunk_files)}: reusing existing inference output.")
            else:
                print(f"\nChunk {i+1}/{len(chunk_files)}: running inference...")
                swapper.swap(
                    video_path=chunk_path,
                    reference_image_path=args.reference,
                    output_path=chunk_output,
                    mode=args.mode,
                    prompt=args.prompt,
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance_scale,
                    height=height,
                    width=width,
                    segment_frame_length=args.segment_frame_length,
                    seed=args.seed,
                    preprocessed=preprocessed,
                )
            chunk_outputs.append(chunk_output)

        # 5. Concatenate all chunk outputs
        print(f"\nConcatenating {len(chunk_outputs)} chunks into {args.output}...")
        concat_videos(chunk_outputs, args.output)
        output = args.output

    # ------------------------------------------------------------------ #
    #  SINGLE-VIDEO MODE                                                   #
    # ------------------------------------------------------------------ #
    else:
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
        else:
            expected = {
                "pose_video": os.path.join(base_preprocess_dir, "src_pose.mp4"),
                "face_video": os.path.join(base_preprocess_dir, "src_face.mp4"),
            }
            if args.mode == "replace":
                expected["background_video"] = os.path.join(base_preprocess_dir, "src_bg.mp4")
                expected["mask_video"] = os.path.join(base_preprocess_dir, "src_mask.mp4")

            if all(os.path.exists(v) for v in expected.values()):
                print("Reusing existing preprocessed results.")
                preprocessed = expected
            else:
                preprocessed = run_preprocess(
                    args.wan_repo, args.process_checkpoint,
                    args.video, args.reference,
                    base_preprocess_dir, width, height, args.mode,
                )

        # Load model after preprocessing
        swapper = CharacterSwap(
            model_id=args.model,
            process_checkpoint=args.process_checkpoint,
            wan_repo_path=args.wan_repo,
            device=args.device,
        )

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

    # ------------------------------------------------------------------ #
    #  VOICE CHANGER (optional, non-destructive)                          #
    # ------------------------------------------------------------------ #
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
