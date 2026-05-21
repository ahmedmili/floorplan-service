# floorplan-service

Microservice FastAPI dédié à la génération de **plans de sol 2D** à partir d'une vidéo de visite (walkthrough).

Voir [docs/ANALYSIS_REPORT.md](docs/ANALYSIS_REPORT.md) pour l'audit technique complet (état du code, ML/CV, écarts doc, roadmap).

---

## Pipeline

```
Video walkthrough
      ↓
[1] ffmpeg  — extraction de frames (fps configurable)
      ↓
[2] COLMAP  — reconstruction 3D sparse/dense (SfM + MVS)
      ↓
[3] Open3D  — détection plan dominant (RANSAC), projection 2D, bounding rectangle
      ↓
[4] frame_analyzer  — détection portes & fenêtres (OpenCV contours)
      ↓
[5] svg_export / preview_png  — rendu SVG + PNG avec symboles archi + cotations
```

Chaque étape est journalisée dans `data/jobs/<job_id>/pipeline_trace.jsonl` et sauvegarde ses artefacts intermédiaires.

---

## Endpoints

| Méthode | URL | Description |
|---------|-----|-------------|
| `GET`  | `/health` | Vérification de disponibilité |
| `POST` | `/jobs/floorplan` | Créer et lancer un job |
| `GET`  | `/jobs/{job_id}` | Statut + résultat complet |
| `GET`  | `/jobs/{job_id}/pointcloud?source=auto\|fused\|sparse\|plane` | Télécharger le nuage de points `.ply` |
| `GET`  | `/jobs/{job_id}/viewer?source=auto\|fused\|sparse\|plane` | Visionneuse 3D Three.js dans le navigateur |

---

## Installation & lancement

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m app.main
```

Service disponible sur `http://localhost:8101` (voir `APP_PORT` dans `.env`).

---

## Configuration (`.env`)

Copier `.env.example` → `.env` et ajuster :

```env
# Chemin absolu vers COLMAP (si absent du PATH système)
COLMAP_BIN=C:\Users\...\COLMAP.bat

# Forcer CPU (recommandé si driver CUDA incompatible)
COLMAP_USE_GPU=0

# Seuil de qualité Open3D : en-dessous → status "partial"
OPEN3D_MIN_INLIERS=80

# Dimension réelle estimée : longueur du mur le plus long en mètres
# Modifier selon la taille connue de la pièce filmée
FLOORPLAN_SPAN_M=5.0
```

---

## Test rapide (PowerShell)

```powershell
# Lancer un job
$body = '{"videoUrl": "C:/Users/.../myhome.mp4", "fps": 3, "estimateDimensions": true}'
$res = Invoke-RestMethod -Method POST -Uri "http://localhost:8001/jobs/floorplan" `
       -ContentType "application/json" -Body $body
$jobId = $res.jobId

# Vérifier le résultat
Invoke-RestMethod -Uri "http://localhost:8001/jobs/$jobId" | ConvertTo-Json -Depth 5

# Visionneuse 3D
Start-Process "http://localhost:8001/jobs/$jobId/viewer"
```

---

## Structure des fichiers de job

```
data/jobs/<job_id>/
├── request.json              # paramètres d'entrée
├── pipeline_trace.jsonl      # log complet étape par étape
├── 01_input/
│   ├── video_input.mp4       # copie locale de la vidéo
│   └── input_info.json
├── 02_frames/
│   ├── frame_0001.jpg …      # frames extraites par ffmpeg
│   ├── step_status.json
│   └── openings_detected.json  # portes/fenêtres détectées
├── 03_colmap/
│   ├── sparse/               # reconstruction sparse SfM
│   ├── dense/                # reconstruction dense MVS (si GPU ok)
│   ├── sparse_points.ply     # nuage sparse exporté
│   ├── logs/                 # stdout/stderr de chaque commande COLMAP
│   └── step_status.json
├── 04_open3d/
│   ├── plane_inliers.ply     # points du plan dominant (sol)
│   ├── plane_model.json      # équation du plan + nb inliers
│   ├── layout_open3d.json    # layout brut (rooms, walls, openings, dimensions)
│   └── step_status.json
└── 05_output/
    ├── layout.json           # layout final (walls + openings + dimensions)
    ├── floorplan.svg         # plan vectoriel (symboles archi)
    └── floorplan.png         # aperçu raster 512×512
```

---

## Format du layout JSON

```json
{
  "rooms": [
    { "id": "room_1", "polygon": [[x,y], ...] }
  ],
  "walls": [
    { "id": "wall_1", "from": [x,y], "to": [x,y], "thickness": 0.15 }
  ],
  "openings": [
    { "type": "door",   "wall_id": "wall_2", "position": 0.46, "width": 0.14 },
    { "type": "window", "wall_id": "wall_3", "position": 0.65, "width": 0.18 }
  ],
  "dimensions": {
    "scale_m_per_unit": 5.081,
    "assumed_span_m": 5.0,
    "width_m": 5.08,
    "height_m": 5.08,
    "wall_lengths_m": { "wall_1": 3.82, "wall_2": 5.0, "wall_3": 3.82, "wall_4": 5.0 },
    "note": "estimated – no absolute scale reference"
  }
}
```

> Toutes les coordonnées polygon/walls sont **normalisées [0, 1]**.  
> Les dimensions en mètres sont des **estimations** basées sur `FLOORPLAN_SPAN_M`.

---

## État actuel des fonctionnalités

| Fonctionnalité | Statut |
|----------------|--------|
| Extraction frames (ffmpeg) | ✅ Fonctionnel |
| Reconstruction 3D sparse (COLMAP SfM) | ✅ Fonctionnel (CPU/GPU via `.env`) |
| Reconstruction 3D dense (COLMAP MVS) | ⚠️ Partielle (nécessite GPU compatible) |
| Extraction plan 2D (Open3D RANSAC) | ✅ Fonctionnel |
| 4 murs du périmètre | ✅ Fonctionnel |
| Détection portes (OpenCV heuristique) | ✅ Fonctionnel (précision variable) |
| Détection fenêtres (OpenCV heuristique) | ✅ Fonctionnel (précision variable) |
| Symboles archi SVG (porte arc, fenêtre triple-ligne) | ✅ Fonctionnel |
| Dimensions estimées sur le plan | ✅ Fonctionnel |
| Visionneuse 3D (Three.js) | ✅ Fonctionnel |
| Label rooms (noms de pièces) | ❌ À faire |
| Détection pièces multiples | ❌ À faire |
| Murs intérieurs (cloisons) | ❌ À faire |
| Dimensions absolues (calibration) | ❌ À faire (besoin référence scale) |
| Export DXF / IFC | ❌ À faire |
| GPT-4V pour labeling automatique | ❌ À faire |

---

## Limitations connues

- **Échelle non calibrée** : COLMAP produit des coordonnées relatives. Sans objet de référence (ex. porte standard = 2.1m), les dimensions restent des estimations. Configurer `FLOORPLAN_SPAN_M` avec la vraie dimension de la pièce.
- **Pièce unique** : le pipeline détecte un seul plan dominant (le sol). Les cloisons intérieures ne sont pas reconstruites.
- **Détection portes/fenêtres** : basée sur l'analyse de contours OpenCV par segment de frames. La précision dépend de la qualité de la vidéo et de la diversité des angles de prise de vue.
- **Nuage sparse** : avec peu de frames ou une scène sans texture, COLMAP peut produire un nuage très peu dense, ce qui réduit la qualité du polygone de sol.

---

## Prochaines étapes recommandées

1. **Calibration scale** : détecter les portes (hauteur standard 2.1m) pour calculer l'échelle absolue
2. **Pièces multiples** : segmenter le nuage de points en zones distinctes (DBSCAN clustering)
3. **Cloisons intérieures** : détecter les murs intérieurs depuis les frames (Hough lines ou réseau de neurones)
4. **GPT-4V** : analyser les frames pour labeling (chambre, cuisine, salle de bain…) et validation des détections
5. **Export DXF** : format CAD standard avec bibliothèque `ezdxf`
6. **API payante alternative** : [CubiCasa](https://www.cubi.casa/), [Matterport](https://matterport.com/), [HOVER](https://hover.to/) pour résultats production-grade

---

## Dépendances

```
fastapi
uvicorn
pydantic
pillow
numpy
opencv-python
open3d
```

Outils système requis :
- **ffmpeg** — extraction frames (dans le PATH)
- **COLMAP** — reconstruction 3D (chemin dans `.env` si hors PATH)
