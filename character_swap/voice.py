import os
import subprocess
import tempfile
from pathlib import Path

from elevenlabs.client import ElevenLabs
from elevenlabs import VoiceSettings
from elevenlabs.core import ApiError


class VoiceChangerError(Exception):
    """Base error for VoiceChanger failures."""


class VoiceChangerAuthError(VoiceChangerError):
    """Invalid or missing ElevenLabs API key."""


class VoiceChangerRateLimitError(VoiceChangerError):
    """ElevenLabs API rate limit exceeded."""


class VoiceChangerAudioError(VoiceChangerError):
    """Audio rejected by the ElevenLabs API (invalid format or too short)."""


class VoiceChanger:
    """
    Speech-to-Speech voice changer using ElevenLabs eleven_multilingual_sts_v2.

    Extracts audio from a video, converts it to the target voice via the
    ElevenLabs S2S API, and merges the new audio back into the video.
    The original video track is never modified.

    Args:
        api_key: ElevenLabs API key. Falls back to ELEVENLABS_API_KEY env var.
        voice_id: Target voice ID from the ElevenLabs Voice Library.
        model_id: ElevenLabs S2S model. Defaults to eleven_multilingual_sts_v2
                  which supports PT-BR and 28 other languages.
        stability: Voice stability (0.0–1.0). Higher = more consistent.
        similarity_boost: Voice similarity boost (0.0–1.0).
        style: Style exaggeration (0.0–1.0). Use 0.0 for most stable output.
        use_speaker_boost: Enhance speaker clarity.

    How to get a voice_id:
        1. Go to https://elevenlabs.io/voice-library
        2. Find or clone the voice you want
        3. Click the voice → "Use" → copy the Voice ID from the URL or API tab
        4. Alternatively, list your voices via the API:
               from elevenlabs.client import ElevenLabs
               client = ElevenLabs(api_key="YOUR_KEY")
               for v in client.voices.get_all().voices:
                   print(v.voice_id, v.name)
    """

    DEFAULT_MODEL = "eleven_multilingual_sts_v2"

    def __init__(
        self,
        voice_id: str,
        api_key: str | None = None,
        model_id: str = DEFAULT_MODEL,
        stability: float = 0.5,
        similarity_boost: float = 0.75,
        style: float = 0.0,
        use_speaker_boost: bool = True,
    ):
        resolved_key = api_key or os.environ.get("ELEVENLABS_API_KEY")
        if not resolved_key:
            raise VoiceChangerAuthError(
                "ElevenLabs API key not provided. "
                "Pass api_key= or set the ELEVENLABS_API_KEY environment variable."
            )

        self.voice_id = voice_id
        self.model_id = model_id
        self.voice_settings = VoiceSettings(
            stability=stability,
            similarity_boost=similarity_boost,
            style=style,
            use_speaker_boost=use_speaker_boost,
        )
        self._client = ElevenLabs(api_key=resolved_key)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_video(
        self,
        video_path: str,
        output_path: str,
        audio_source: str | None = None,
    ) -> str:
        """
        Replace the audio track in a video with the voice-converted version.

        The video track is copied without re-encoding. If the audio source has
        no audio track, a VoiceChangerAudioError is raised.

        Args:
            video_path: Path to the video whose visual track will be used.
            output_path: Path for the output video (.mp4).
            audio_source: Path to extract the audio from. Defaults to
                video_path. Pass the original source video here when
                video_path is an AI-generated video with no audio track.

        Returns:
            Path to the output video.
        """
        source = audio_source or video_path

        with tempfile.TemporaryDirectory() as tmp:
            audio_in = os.path.join(tmp, "extracted.mp3")
            audio_out = os.path.join(tmp, "converted.mp3")

            self._extract_audio(source, audio_in)
            self.process_audio(audio_in, audio_out)
            self._merge_audio(video_path, audio_out, output_path)

        print(f"Voice swap saved: {output_path}")
        return output_path

    def process_audio(
        self,
        audio_path: str,
        output_path: str,
    ) -> str:
        """
        Run Speech-to-Speech on a standalone audio file.

        Args:
            audio_path: Path to the source audio (.mp3 / .wav / .ogg / .flac).
            output_path: Path for the converted audio file.

        Returns:
            Path to the output audio file.
        """
        print(f"Running ElevenLabs S2S (model={self.model_id}, voice={self.voice_id})...")

        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        converted_chunks = self._call_api(audio_bytes)

        os.makedirs(Path(output_path).parent, exist_ok=True)
        with open(output_path, "wb") as f:
            for chunk in converted_chunks:
                f.write(chunk)

        return output_path

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _call_api(self, audio_bytes: bytes):
        """Call ElevenLabs S2S API with error mapping."""
        try:
            return self._client.speech_to_speech.convert(
                voice_id=self.voice_id,
                audio=audio_bytes,
                model_id=self.model_id,
                voice_settings=self.voice_settings,
            )
        except ApiError as exc:
            status = getattr(exc, "status_code", None)

            if status == 401:
                raise VoiceChangerAuthError(
                    "ElevenLabs API key is invalid or expired. "
                    "Check your key at https://elevenlabs.io/app/settings/api-keys"
                ) from exc

            if status == 429:
                raise VoiceChangerRateLimitError(
                    "ElevenLabs rate limit exceeded. "
                    "Wait before retrying or upgrade your plan at https://elevenlabs.io/pricing"
                ) from exc

            if status in (400, 422):
                raise VoiceChangerAudioError(
                    f"ElevenLabs rejected the audio (HTTP {status}). "
                    "Ensure the file is a supported format (mp3/wav/ogg/flac) "
                    "and contains at least a few seconds of speech."
                ) from exc

            raise VoiceChangerError(
                f"ElevenLabs API error (HTTP {status}): {exc}"
            ) from exc

    @staticmethod
    def _extract_audio(video_path: str, audio_out: str) -> None:
        """Extract audio track from video to mp3 using ffmpeg."""
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-vn",                  # no video
            "-acodec", "libmp3lame",
            "-q:a", "2",            # high quality VBR
            audio_out,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            # ffmpeg exits non-zero when there is no audio stream
            if "no audio" in result.stderr.lower() or "does not contain" in result.stderr.lower():
                raise VoiceChangerAudioError(
                    f"Video has no audio track: {video_path}"
                )
            raise VoiceChangerError(
                f"ffmpeg audio extraction failed:\n{result.stderr}"
            )

    @staticmethod
    def _merge_audio(video_path: str, audio_path: str, output_path: str) -> None:
        """Replace audio track in video without re-encoding the video stream."""
        os.makedirs(Path(output_path).parent, exist_ok=True)
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", audio_path,
            "-c:v", "copy",         # copy video stream as-is
            "-c:a", "aac",
            "-map", "0:v:0",        # video from first input
            "-map", "1:a:0",        # audio from second input
            "-shortest",
            output_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            raise VoiceChangerError(
                f"ffmpeg audio merge failed:\n{result.stderr}"
            )
