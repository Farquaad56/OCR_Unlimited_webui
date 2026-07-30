"""
Moteur OCR basé sur le modèle baidu/Unlimited-OCR de HuggingFace.
Utilise le pipeline transformers pour gérer automatiquement les classes custom.
Supporte l'inférence GPU (CUDA) avec fallback CPU automatique.
Optimisé pour RTX 5090 (mixed precision float16).
"""

import torch
from PIL import Image
from transformers import pipeline, AutoTokenizer


MODEL_NAME = "baidu/Unlimited-OCR"


class OCREngine:
    """Moteur OCR chargant le modèle Unlimited-OCR via le pipeline transformers."""

    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self.pipe = None
        self.tokenizer = None
        self.device = None
        self._loaded = False

    def _get_device(self) -> int:
        """Retourne l'index du device : 0 si CUDA dispo, sinon -1 (CPU)."""
        if torch.cuda.is_available():
            return 0
        return -1

    def load(self):
        """Charge le pipeline OCR sur le device optimal."""
        if self._loaded:
            return

        self.device = self._get_device()
        is_gpu = self.device == 0

        print(f"[OCR] Chargement du modèle {self.model_name} sur {'CUDA' if is_gpu else 'CPU'}...")

        # Le pipeline gère automatiquement les classes custom (trust_remote_code)
        self.pipe = pipeline(
            "image-to-text",
            model=self.model_name,
            trust_remote_code=True,
            device=self.device,
            torch_dtype=torch.float16 if is_gpu else None,
        )

        # Charger le tokenizer séparément pour le décodage fin
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)

        self._loaded = True
        print(f"[OCR] Modèle chargé avec succès sur {'CUDA' if is_gpu else 'CPU'}")

    def ocr_image(self, image: Image.Image) -> str:
        """
        Effectue l'OCR sur une image PIL.

        Args:
            image: Image PIL d'entrée

        Returns:
            Texte extrait par le modèle OCR
        """
        if not self._loaded:
            self.load()

        result = self.pipe(image, max_new_tokens=512, num_beams=3)
        text = result[0]["generated_text"] if isinstance(result, list) else str(result)
        return text.strip()

    def ocr_batch(self, images: list[Image.Image]) -> list[str]:
        """Effectue l'OCR sur une liste d'images."""
        if not self._loaded:
            self.load()
        results = []
        for img in images:
            results.append(self.ocr_image(img))
        return results


# Instance globale singleton
_engine: OCREngine | None = None


def get_engine() -> OCREngine:
    """Retourne l'instance singleton du moteur OCR."""
    global _engine
    if _engine is None:
        _engine = OCREngine()
    return _engine


def ocr_image(image: Image.Image) -> str:
    """Fonction utilitaire pour l'OCR d'une image."""
    return get_engine().ocr_image(image)
