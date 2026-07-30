# 🔍 Unlimited-OCR Scanner

Interface OCR locale alimentée par le modèle **Unlimited-OCR** de Baidu (HuggingFace).
Serveur FastAPI + interface web HTML/JS, optimisé pour GPU NVIDIA.

## Configuration requise

| Élément | Version min. |
|---|---|
| Python | >= 3.10 |
| CUDA | >= 12.4 (driver >= 550) |
| GPU recommandé | RTX 4090 / 5090 (8 Go VRAM min.) |

## Installation

```powershell
# Créer et activer un environnement virtuel
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Installer les dépendances
pip install -r requirements.txt
```

> Le premier lancement téléchargera le modèle `baidu/Unlimited-OCR` (~2–4 Go) depuis HuggingFace.

## Lancement

```powershell
python app.py
```

Ou double-cliquez sur **start.bat**.

Ouvrez ensuite **http://localhost:7860** dans votre navigateur.

## Fonctionnalités

- 📄 **Support PDF multi-pages** — explosion en images puis OCR page par page
- 🖼️ **Upload d'image** — glisser-déposer ou presse-papier (PNG, JPG, WEBP, TIFF)
- 🔍 **OCR multilingue** — anglais, chinois, français et autres
- ✨ **Mode Markdown** — rendu des tableaux, listes, gras, code inline
- 📝 **Mode Texte brut** — affichage monospace fidèle
- 🔧 **Contrôle NGRAM** — active/désactive la déduplication de séquences
- 🎯 **GPU optimisé** — bfloat16 sur CUDA
- ⏱️ **Streaming en temps réel** — texte affiché au fur et à mesure

## Structure du projet

```
H:/OCR_Scan/
├── app.py            # Backend FastAPI (serveur + OCR)
├── index.html        # Interface web
├── start.bat         # Lanceur Windows
├── requirements.txt  # Dépendances Python
└── pyproject.toml    # Configuration uv
```

## Résolution de problèmes

**Erreur : `No module named 'torch'`**
→ Le backend l'installe automatiquement au premier lancement. Sinon :
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

**Erreur HuggingFace : modèle non autorisé**
→ Connectez-vous avec votre token :
```powershell
huggingface-cli login
# Entrez le token demandé