"""SIRAG Arabic OCR: Offline Neural Arabic OCR & 1-to-1 Spatial Page Layout Engine.

Built on Apache-2.0 SiragOCR / Ketab OCR ONNX foundations and extended for the SIRAG ecosystem.
"""

from .ocr import SiragOCR

APP_NAME = "SIRAG Arabic OCR"
APP_NAME_AR = "سِرَاج للتعرف الضوئي العربي"
DEVELOPER_NAME_AR = "أحمد إبراهيم"
DEVELOPER_NAME_EN = "Ahmad Ibrahim"
PORTFOLIO_URL = "https://ahmadibrahim4geo.github.io/AhmadIbrahim.Portfolio_Preview/"
GITHUB_PROFILE_URL = "https://github.com/ahmadibrahim4geo"
GITHUB_REPO_URL = "https://github.com/ahmadibrahim4geo/SIRAG-Arabic-OCR"
PROJECT_PAGE_URL = "https://ahmadibrahim4geo.github.io/SIRAG-Arabic-OCR/"
HUGGINGFACE_URL = "https://huggingface.co/ahmadibrahim4geo/SIRAG-Arabic-OCR"

__all__ = [
    "SiragOCR",
    "APP_NAME",
    "APP_NAME_AR",
    "DEVELOPER_NAME_AR",
    "DEVELOPER_NAME_EN",
    "PORTFOLIO_URL",
    "GITHUB_PROFILE_URL",
    "GITHUB_REPO_URL",
    "PROJECT_PAGE_URL",
    "HUGGINGFACE_URL",
    "__version__",
]
__version__ = "3.0.0"
