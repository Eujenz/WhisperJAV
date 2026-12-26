#!/usr/bin/env python3
"""The Lite pipeline (``--mode lite``): Japanese, English and Chinese subtitles in one run, on an ordinary CPU.

The work is done by whisperjav/lite; this class gives it the shape every other mode has (contract C1 of
docs/architecture/MODULE_CONTRACTS.md): one file for each language, metadata, progress and clean-up.
"""

import time
from datetime import datetime
from typing import Dict, Sequence

from whisperjav.lite.models import DEFAULT_SPEECH_MODEL, SPEECH_MODELS
from whisperjav.lite.run import JAPANESE, LiteTranscriber
from whisperjav.lite.subtitles import write_srt
from whisperjav.pipelines.base_pipeline import BasePipeline
from whisperjav.utils.logger import logger
from whisperjav.utils.progress_display import DummyProgress


class LitePipeline(BasePipeline):
    def __init__(self, output_dir: str, temp_dir: str, keep_temp_files: bool = False,
                 languages: Sequence[str] = (JAPANESE,), model: str = DEFAULT_SPEECH_MODEL,
                 progress_display=None, **kwargs):
        super().__init__(output_dir=output_dir, temp_dir=temp_dir, keep_temp_files=keep_temp_files, **kwargs)
        from whisperjav.modules.audio_extraction import AudioExtractor

        self.languages = list(languages)
        self.model = model
        self.progress = progress_display or DummyProgress()
        self.audio_extractor = AudioExtractor()
        self.transcriber = self._load()

    def _load(self):
        return LiteTranscriber(self.languages, self.model, logger.info)

    def _model_label(self) -> str:
        return SPEECH_MODELS[self.model].label

    def get_mode_name(self) -> str:
        return "lite"

    def cleanup(self) -> None:
        """Let the models go. There is no GPU memory to clear, and the base class would load PyTorch to look for it."""
        self.transcriber = None

    def process(self, media_info: Dict) -> Dict:
        import soundfile as sf

        from whisperjav.modules.audio_integrity import apply_to_run as apply_audio_integrity

        started = time.time()
        name = media_info["basename"]
        metadata = self.metadata_manager.create_master_metadata(
            input_file=media_info["path"], mode=self.get_mode_name(), media_info=media_info)
        metadata["config"]["pipeline_options"] = {"model": self._model_label(), "languages": self.languages}
        try:
            self.progress.set_current_step("Transforming audio", 1, 3)
            wav, duration = self.audio_extractor.extract(media_info["path"], self.temp_dir / f"{name}_extracted.wav")
            metadata["input_info"]["processed_audio_file"] = str(wav)
            metadata["input_info"]["audio_duration_seconds"] = duration
            shortfalls = []
            apply_audio_integrity(self.audio_extractor.last_integrity, shortfalls,
                                  in_summary=self.audio_integrity_in_summary)

            self.progress.set_current_step("Transcribing", 2, 3)
            mark = time.time()
            audio, _rate = sf.read(str(wav), dtype="int16")
            lines = self.transcriber.transcribe(audio)
            logger.info(f"{len(lines)} Japanese lines in {time.time() - mark:.1f} seconds")

            self.progress.set_current_step("Translating and writing the subtitles", 3, 3)
            mark = time.time()
            subtitles = self.transcriber.translate(lines)
            logger.info(f"Translated in {time.time() - mark:.1f} seconds")
            written = {}
            for language in self.languages:
                path = write_srt(self.output_dir / f"{name}.{language}.whisperjav.srt", subtitles[language])
                written[language] = str(path)
                logger.info(f"Output saved to: {path}")

            # The first language is the run's result; the others are listed beside it.
            metadata["output_files"]["final_srt"] = written[self.languages[0]]
            metadata["output_files"]["subtitles"] = written
            metadata["summary"]["final_subtitles_raw"] = metadata["summary"]["final_subtitles_refined"] = len(lines)
            if shortfalls:
                metadata["summary"]["degradations"] = shortfalls
            metadata["summary"]["total_processing_time_seconds"] = round(time.time() - started, 2)
            metadata["metadata_master"]["updated_at"] = datetime.now().isoformat() + "Z"
            self.metadata_manager.save_master_metadata(metadata, name)
            return metadata
        except Exception as e:
            logger.error(f"Pipeline error: {e}", exc_info=True)
            self.metadata_manager.update_processing_stage(metadata, "error", "failed", error_message=str(e))
            self.metadata_manager.save_master_metadata(metadata, name)
            raise
        finally:
            self.cleanup_temp_files(name)
