import os
import subprocess
import sys
import torch
from pathlib import Path
from PIL import Image
from diffusers import WanAnimatePipeline, AutoencoderKLWan
from diffusers.utils import export_to_video, load_image, load_video


class CharacterSwap:
    """
    Character swap using Wan 2.2 Animate (Wan-AI/Wan2.2-Animate-14B).

    Supports two modes:
      - replace: substitutes the character in the input video with the one
                 from the reference image, preserving motion, scene and camera.
      - animate: animates the reference character image using the motion from
                 the input video.

    The pipeline requires a mandatory preprocessing step that extracts pose and
    face keypoints from the source video. For 'replace' mode it also extracts
    background and mask videos. Preprocessing uses the official script from the
    Wan-Video/Wan2.2 GitHub repository.

    Args:
        model_id: HuggingFace model ID (Diffusers version).
        process_checkpoint: Path to the preprocessing checkpoint bundled with
            the model weights (typically <model_dir>/process_checkpoint).
        wan_repo_path: Path to the cloned Wan-Video/Wan2.2 repository, needed
            to locate the preprocessing script.
        device: 'cuda', 'cpu', or None for auto-detect.
        dtype: torch dtype. Defaults to bfloat16 on CUDA.
    """

    DEFAULT_MODEL = "Wan-AI/Wan2.2-Animate-14B-Diffusers"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        process_checkpoint: str | None = None,
        wan_repo_path: str | None = None,
        device: str | None = None,
        dtype: torch.dtype | None = None,
    ):
        self.model_id = model_id
        self.process_checkpoint = process_checkpoint
        self.wan_repo_path = wan_repo_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (torch.bfloat16 if self.device == "cuda" else torch.float32)

        print(f"Loading Wan 2.2 Animate model: {model_id}")
        print(f"Device: {self.device} | dtype: {self.dtype}")

        # VAE must stay in float32 for numerical stability
        vae = AutoencoderKLWan.from_pretrained(
            model_id,
            subfolder="vae",
            torch_dtype=torch.float32,
        )

        self.pipe = WanAnimatePipeline.from_pretrained(
            model_id,
            vae=vae,
            torch_dtype=self.dtype,
        )

        # Do NOT call pipe.to(device) — the 14B model (~28GB) does not fit
        # entirely in VRAM (12GB). Sequential CPU offload moves individual
        # layers to GPU one at a time during the forward pass, keeping peak
        # VRAM usage at the size of the largest single layer (~few GB).
        if self.device == "cuda":
            self.pipe.enable_sequential_cpu_offload()
            self.pipe.vae.enable_slicing()
            self.pipe.vae.enable_tiling()
            print("Memory optimizations: sequential CPU offload + VAE slicing + tiling")
        else:
            self.pipe.to(self.device)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def preprocess(
        self,
        video_path: str,
        reference_image_path: str,
        save_path: str,
        mode: str = "replace",
        resolution: tuple[int, int] = (1280, 720),
        iterations: int = 3,
        k: int = 7,
        w_len: int = 1,
        h_len: int = 1,
        retarget: bool = True,
        use_flux: bool = True,
    ) -> dict[str, str]:
        """
        Run the official Wan2.2-Animate preprocessing script.

        Extracts pose_video and face_video for both modes. For 'replace' mode
        also extracts background_video and mask_video.

        Args:
            video_path: Path to the source video.
            reference_image_path: Path to the reference character image.
            save_path: Directory where preprocessed files will be saved.
            mode: 'animate' or 'replace'.
            resolution: (width, height) tuple for the output resolution.
            iterations, k, w_len, h_len: replace-mode specific parameters.
            retarget: Enable pose retargeting (animate mode).
            use_flux: Use Flux for face enhancement.

        Returns:
            Dict with paths: pose_video, face_video, and (replace only)
            background_video, mask_video.
        """
        if not self.process_checkpoint:
            raise ValueError(
                "process_checkpoint must be set to run preprocessing. "
                "It is typically located at <model_dir>/process_checkpoint."
            )
        if not self.wan_repo_path:
            raise ValueError(
                "wan_repo_path must be set to the cloned Wan-Video/Wan2.2 repo. "
                "Clone it from https://github.com/Wan-Video/Wan2.2"
            )

        preprocess_script = os.path.abspath(os.path.join(
            self.wan_repo_path,
            "wan", "modules", "animate", "preprocess", "preprocess_data.py",
        ))
        if not os.path.exists(preprocess_script):
            raise FileNotFoundError(
                f"Preprocessing script not found at: {preprocess_script}. "
                "Ensure wan_repo_path points to the root of the cloned repo."
            )

        # Resolve all paths to absolute so they stay valid when cwd changes
        abs_ckpt = os.path.abspath(self.process_checkpoint)
        abs_video = os.path.abspath(video_path)
        abs_refer = os.path.abspath(reference_image_path)
        abs_save = os.path.abspath(save_path)

        os.makedirs(abs_save, exist_ok=True)
        w, h = resolution

        cmd = [
            sys.executable,
            preprocess_script,
            "--ckpt_path", abs_ckpt,
            "--video_path", abs_video,
            "--refer_path", abs_refer,
            "--save_path", abs_save,
            "--resolution_area", str(w), str(h),
        ]

        if mode == "animate":
            if retarget:
                cmd.append("--retarget_flag")
            if use_flux:
                cmd.append("--use_flux")
        elif mode == "replace":
            cmd += [
                "--iterations", str(iterations),
                "--k", str(k),
                "--w_len", str(w_len),
                "--h_len", str(h_len),
                "--replace_flag",
            ]
        else:
            raise ValueError(f"mode must be 'animate' or 'replace', got: {mode!r}")

        print(f"Running preprocessing ({mode} mode)...")
        print("CMD:", " ".join(cmd))

        subprocess.run(cmd, check=True, cwd=self.wan_repo_path)

        # Collect output paths produced by the script
        outputs = {
            "pose_video": os.path.join(abs_save, "src_pose.mp4"),
            "face_video": os.path.join(abs_save, "src_face.mp4"),
        }
        if mode == "replace":
            outputs["background_video"] = os.path.join(abs_save, "src_bg.mp4")
            outputs["mask_video"] = os.path.join(abs_save, "src_mask.mp4")

        missing = [k for k, v in outputs.items() if not os.path.exists(v)]
        if missing:
            raise RuntimeError(
                f"Preprocessing finished but expected output(s) not found: {missing}. "
                f"Check the preprocessing logs above."
            )

        return outputs

    def swap(
        self,
        video_path: str,
        reference_image_path: str,
        output_path: str,
        mode: str = "replace",
        prompt: str = "People in the video are doing actions.",
        num_inference_steps: int = 20,
        guidance_scale: float = 1.0,
        height: int = 720,
        width: int = 1280,
        segment_frame_length: int = 77,
        prev_segment_conditioning_frames: int = 1,
        seed: int | None = None,
        preprocess_save_path: str | None = None,
        preprocessed: dict[str, str] | None = None,
    ) -> str:
        """
        Perform character swap on the input video using Wan2.2-Animate.

        You can either:
          1. Pass `preprocessed` dict directly (with pose_video, face_video, etc.)
          2. Let the method run preprocessing automatically (requires
             process_checkpoint and wan_repo_path to be set).

        Args:
            video_path: Path to the source video.
            reference_image_path: Path to the reference character image.
            output_path: Path for the output video (.mp4).
            mode: 'replace' or 'animate'.
            prompt: Text prompt guiding generation.
            num_inference_steps: Denoising steps (default 20).
            guidance_scale: CFG scale (default 1.0).
            height: Output video height (default 720).
            width: Output video width (default 1280).
            segment_frame_length: Frames per inference segment (default 77).
            prev_segment_conditioning_frames: Previous frames for conditioning.
            seed: Random seed for reproducibility.
            preprocess_save_path: Directory to store preprocessed files.
            preprocessed: Pre-existing preprocessing outputs dict (skips
                preprocessing if provided).

        Returns:
            Path to the output video.
        """
        if mode not in ("replace", "animate"):
            raise ValueError(f"mode must be 'replace' or 'animate', got: {mode!r}")

        # --- Preprocessing ---
        if preprocessed is None:
            save_path = preprocess_save_path or str(
                Path(output_path).parent / "preprocess_results"
            )
            preprocessed = self.preprocess(
                video_path=video_path,
                reference_image_path=reference_image_path,
                save_path=save_path,
                mode=mode,
                resolution=(width, height),
            )

        # --- Load preprocessed inputs ---
        print("Loading preprocessed inputs...")
        ref_image: Image.Image = load_image(reference_image_path)
        pose_video: list[Image.Image] = load_video(preprocessed["pose_video"])
        face_video: list[Image.Image] = load_video(preprocessed["face_video"])

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        # --- Build pipeline kwargs by mode ---
        pipe_kwargs: dict = dict(
            image=ref_image,
            pose_video=pose_video,
            face_video=face_video,
            prompt=prompt,
            mode=mode,
            height=height,
            width=width,
            segment_frame_length=segment_frame_length,
            prev_segment_conditioning_frames=prev_segment_conditioning_frames,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            generator=generator,
        )

        if mode == "replace":
            pipe_kwargs["background_video"] = load_video(preprocessed["background_video"])
            pipe_kwargs["mask_video"] = load_video(preprocessed["mask_video"])

        # --- Run Wan2.2-Animate pipeline ---
        print(f"Running Wan 2.2 Animate ({mode} mode)...")
        result = self.pipe(**pipe_kwargs)
        output_frames: list[Image.Image] = result.frames[0]

        # --- Export output video ---
        os.makedirs(Path(output_path).parent, exist_ok=True)
        export_to_video(output_frames, output_path, fps=16)
        print(f"Saved output: {output_path}")

        return output_path
