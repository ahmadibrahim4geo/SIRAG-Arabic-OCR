"""SIRAG Arabic OCR: Offline Neural Arabic OCR & 1-to-1 Spatial Page Layout Engine.

Built on Apache-2.0 SiragOCR / Ketab OCR ONNX foundations and extended for the SIRAG ecosystem.
"""

from .ocr import SiragOCR

APP_NAME = "SIRAG Arabic OCR"
APP_NAME_AR = "سِرَاج — القارئ العربي الذكي"
__all__ = ["SiragOCR", "APP_NAME", "APP_NAME_AR", "__version__"]
__version__ = "2.0.0"
