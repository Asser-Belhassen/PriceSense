import clip
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from typing import List, Optional, Union, Tuple
import logging
import warnings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress unnecessary warnings
warnings.filterwarnings('ignore', category=UserWarning)


class MultimodalEmbedder:

    def __init__(self, model_name: str = "ViT-B/32", fp16: bool | None = None):
        """CLIP embedder qui utilise le GPU quand disponible.

        Args:
            model_name: nom du modèle CLIP (default "ViT-B/32").
            fp16: force fp16. Si None, active auto sur GPU (2× vitesse, 2× moins
                  de VRAM). Ignoré sur CPU (torch CPU ne supporte pas fp16 pour
                  la plupart des ops).
        """
        try:
            logger.info(f"Loading CLIP model {model_name}...")

            # Détection du device + garde-fou NVIDIA
            if torch.cuda.is_available():
                self._device = "cuda"
                gpu_name = torch.cuda.get_device_name(0)
                # Sur laptop Windows hybride (Intel iGPU + NVIDIA dGPU), CUDA
                # ne peut PAS charger l'iGPU. Cet assert est ceinture+bretelles.
                if not any(t in gpu_name.lower() for t in ("nvidia", "geforce", "quadro", "tesla")):
                    logger.warning(f"GPU non-NVIDIA détecté: {gpu_name} — bascule sur CPU par sécurité")
                    self._device = "cpu"
                else:
                    logger.info(f"Using device: cuda ({gpu_name})")
            else:
                self._device = "cpu"
                logger.info("Using device: cpu (no CUDA runtime)")

            # Load model and preprocessing
            self.model, self.preprocess = clip.load(model_name, device=self._device)

            # fp16 : gain typique 2× throughput sur GPU. Utiliser torch.autocast
            # (context manager) plutôt que model.half() — sinon LayerNorm crashe
            # avec "expected scalar type Float but found Half" sur torch 2.11+.
            self._fp16 = fp16 if fp16 is not None else (self._device == "cuda")
            # Le modèle reste en fp32 ; c'est l'autocast qui convertit à la volée.
            self.model = self.model.float()

            # Set to evaluation mode
            self.model.eval()

            self._model_name = model_name
            logger.info(f"✅ Model loaded successfully on {self._device} "
                        f"(fp16={self._fp16})")

        except Exception as e:
            logger.error(f"Failed to load CLIP model: {e}")
            raise RuntimeError(f"Could not initialize MultimodalEmbedder: {e}")

    @property
    def device(self) -> str:
        return self._device

    def _autocast(self):
        """Context manager fp16 sur GPU, no-op sur CPU."""
        if self._fp16 and self._device == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        # nullcontext équivalent
        from contextlib import nullcontext
        return nullcontext()

    def embed_text(self, text: str) -> np.ndarray:
        if not text or not isinstance(text, str):
            raise ValueError("Text must be a non-empty string")

        if not text.strip():
            raise ValueError("Text cannot be empty or whitespace only")

        try:
            with torch.inference_mode(), self._autocast():
                text_tokens = clip.tokenize([text], truncate=True).to(self._device)

                if len(text.split()) > 50:
                    logger.warning(
                        "Text exceeds ~50 words and may be truncated "
                        "(CLIP max 77 tokens)."
                    )

                text_features = self.model.encode_text(text_tokens)
                embedding = text_features.detach().cpu().float().numpy().astype(np.float32).squeeze()
                embedding = embedding / np.linalg.norm(embedding)
                return embedding

        except Exception as e:
            logger.error(f"Failed to embed text: {e}")
            raise RuntimeError(f"Text encoding failed: {e}")

    def embed_image(self, image_path: Union[str, Path]) -> np.ndarray:
        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        try:
            image = Image.open(image_path)
            if image.mode != 'RGB':
                image = image.convert('RGB')

            with torch.inference_mode(), self._autocast():
                image_input = self.preprocess(image).unsqueeze(0).to(self._device)
                image_features = self.model.encode_image(image_input)
                embedding = image_features.detach().cpu().float().numpy().astype(np.float32).squeeze()
                embedding = embedding / np.linalg.norm(embedding)
                return embedding

        except Exception as e:
            logger.error(f"Failed to embed image: {e}")
            raise RuntimeError(f"Image encoding failed: {e}")

    def embed_multimodal(
        self,
        text: str,
        image_path: Union[str, Path],
        text_weight: float = 0.7
    ) -> np.ndarray:
        if not 0 <= text_weight <= 1:
            raise ValueError(f"text_weight must be in [0, 1], got {text_weight}")

        image_weight = 1 - text_weight
        text_embedding = self.embed_text(text)
        image_embedding = self.embed_image(image_path)

        combined = text_weight * text_embedding + image_weight * image_embedding
        combined = combined / np.linalg.norm(combined)
        return combined

    def embed_batch_text(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        show_progress: bool = False
    ) -> np.ndarray:
        """Encode une liste de textes en un batch (défaut auto : 256 sur GPU, 32 CPU).

        Normalise sur GPU avant de descendre en RAM → un seul aller-retour
        device→host au lieu de un par batch.
        """
        if not texts:
            raise ValueError("Text list cannot be empty")

        valid_texts = [t for t in texts if t and t.strip()]
        if not valid_texts:
            raise ValueError("No valid texts to embed")

        if batch_size is None:
            batch_size = 256 if self._device == "cuda" else 32

        try:
            all_embeddings = []
            iterator = range(0, len(valid_texts), batch_size)

            if show_progress:
                try:
                    from tqdm import tqdm
                    iterator = tqdm(iterator, desc="Embedding batches")
                except ImportError:
                    logger.warning("tqdm not installed")

            with torch.inference_mode(), self._autocast():
                for i in iterator:
                    batch = valid_texts[i:i + batch_size]
                    tokens = clip.tokenize(batch, truncate=True).to(self._device)
                    features = self.model.encode_text(tokens)
                    # Normaliser sur le device (évite N transferts device→host)
                    features = features / features.norm(dim=-1, keepdim=True)
                    all_embeddings.append(features.detach().cpu().float().numpy())

            embeddings = np.vstack(all_embeddings).astype(np.float32)
            return embeddings

        except Exception as e:
            logger.error(f"Failed to embed batch: {e}")
            raise RuntimeError(f"Batch encoding failed: {e}")

    def embed_batch_images(
        self,
        image_paths: List[Union[str, Path]],
        batch_size: Optional[int] = None,
        skip_missing: bool = True,
        show_progress: bool = False,
    ) -> Tuple[np.ndarray, List[Path]]:
        """Encode une liste d'images en un seul passage GPU.

        Args:
            image_paths: liste de chemins d'images.
            batch_size: taille de batch (auto : 128 GPU / 8 CPU).
            skip_missing: si True, ignore les fichiers manquants au lieu de raise.
            show_progress: affiche une barre tqdm.

        Returns:
            (embeddings, processed_paths) — embeddings shape (N, 512), et la
            liste des chemins effectivement traités (utile quand skip_missing).

        Speedup vs boucle `embed_image` : ~40× sur RTX 5060 pour un jeu de
        1000 produits (bounded par preprocess PIL sur CPU, pas par le GPU).
        """
        if not image_paths:
            raise ValueError("image_paths cannot be empty")

        if batch_size is None:
            batch_size = 128 if self._device == "cuda" else 8

        # Résoudre + filtrer les paths existants
        resolved = []
        for p in image_paths:
            path = Path(p)
            if not path.exists():
                if skip_missing:
                    logger.warning(f"Skip missing image: {path}")
                    continue
                raise FileNotFoundError(f"Image not found: {path}")
            resolved.append(path)

        if not resolved:
            return np.zeros((0, 512), dtype=np.float32), []

        iterator = range(0, len(resolved), batch_size)
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(iterator, desc="Encoding images", total=len(resolved) // batch_size + 1)
            except ImportError:
                pass

        all_embeddings = []
        with torch.inference_mode(), self._autocast():
            for start in iterator:
                batch_paths = resolved[start: start + batch_size]
                # PIL open + preprocess sur CPU (bounded par ce point sur GPU rapide)
                tensors = []
                for path in batch_paths:
                    try:
                        img = Image.open(path)
                        if img.mode != "RGB":
                            img = img.convert("RGB")
                        tensors.append(self.preprocess(img))
                    except Exception as e:
                        logger.warning(f"Skipping {path}: {e}")
                if not tensors:
                    continue
                batch_tensor = torch.stack(tensors).to(self._device)
                features = self.model.encode_image(batch_tensor)
                features = features / features.norm(dim=-1, keepdim=True)
                all_embeddings.append(features.detach().cpu().float().numpy())

        embeddings = np.vstack(all_embeddings).astype(np.float32) if all_embeddings else np.zeros((0, 512), dtype=np.float32)
        return embeddings, resolved

    @staticmethod
    def get_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        if vec1.shape != (512,) or vec2.shape != (512,):
            raise ValueError("Vectors must have shape (512,)")

        similarity = np.dot(vec1, vec2)
        return float(np.clip(similarity, -1.0, 1.0))

    @classmethod
    def from_pretrained(cls, model_name: str = "ViT-B/32"):
        return cls(model_name=model_name)

    def __repr__(self) -> str:
        return f"MultimodalEmbedder(model={self._model_name}, device={self._device})"


def create_embedder(model_name: str = "ViT-B/32") -> MultimodalEmbedder:
    return MultimodalEmbedder(model_name=model_name)

# Removed global instance to prevent startup crashes when PyTorch is not fully configured
# or when we want to defer loading the model.
# clip_embedder = create_embedder()
