#!/usr/bin/env python3
"""The Quality Chinese pipeline (``--mode quality-zh``): Japanese film to Chinese subtitles with large models on the GPU.

The work is done by whisperjav/quality_zh; the run around it (audio, one file for each language, metadata) is Lite's.
"""

from typing import Dict, Optional, Sequence

from whisperjav.pipelines.lite_pipeline import LitePipeline
from whisperjav.quality_zh import MODE
from whisperjav.quality_zh.models import MODELS
from whisperjav.quality_zh.run import DEFAULT_LANGUAGES, QualityTranscriber, parse_languages
from whisperjav.utils.logger import logger


class QualityZhPipeline(LitePipeline):
    def __init__(self, output_dir: str, temp_dir: str, languages: Optional[Sequence[str]] = None,
                 device: Optional[str] = None, **kwargs):
        from whisperjav.utils.model_loader import patch_hf_hub_downloads

        patch_hf_hub_downloads()
        self._device = device
        super().__init__(output_dir=output_dir, temp_dir=temp_dir,
                         languages=languages or parse_languages(DEFAULT_LANGUAGES),
                         model=" + ".join(m.label for m in MODELS), **kwargs)

    def _load(self):
        return QualityTranscriber(self.languages, self.temp_dir, logger.info, self._device)

    def _model_label(self) -> str:
        return self.model

    def get_mode_name(self) -> str:
        return MODE

    def process(self, media_info: Dict) -> Dict:
        self.transcriber.prepare()  # a PC that cannot do it is told before the film's audio is taken out
        return super().process(media_info)
