# Rapport d'analyse expert — Floorplan Service

**Service :** Floorplan AI Service  
**Version :** `0.3.0`  
**Date du rapport :** 21 mai 2026  
**Auteur :** Audit technique (ingénierie ML/CV + backend)  
**Périmètre :** `floorplan-service/` — microservice FastAPI de génération de plans 2D à partir de vidéos de visite

---

## Table des matières

1. [Résumé exécutif](#1-résumé-exécutif)
2. [Contexte produit](#2-contexte-produit)
3. [Architecture technique](#3-architecture-technique)
4. [Pipeline floorplan détaillé](#4-pipeline-floorplan-détaillé)
5. [Module guided scan / NBV](#5-module-guided-scan--nbv)
6. [Inventaire API REST](#6-inventaire-api-rest)
7. [Évaluation ML / CV](#7-évaluation-ml--cv)
8. [État des fonctionnalités (matrice corrigée)](#8-état-des-fonctionnalités-matrice-corrigée)
9. [Écarts documentation vs code](#9-écarts-documentation-vs-code)
10. [Dette technique et risques](#10-dette-technique-et-risques)
11. [Roadmap priorisée](#11-roadmap-priorisée)
12. [Annexes](#12-annexes)

---

## 1. Résumé exécutif

`floorplan-service` est un **prototype fonctionnel avancé** (~70 % du parcours produit « vidéo → plan 2D ») exposé via FastAPI. Il combine une chaîne **classique de vision par ordinateur et géométrie 3D** (ffmpeg → COLMAP → Open3D → OpenCV) avec un second sous-système **Next-Best-View (NBV)** pour guidage de scan, non relié au pipeline vidéo.

Il n’y a **pas de modèle neuronal entraîné localement**, pas de pipeline d’entraînement, et pas d’évaluation quantitative sur jeux de données annotés. L’option « vision » repose sur des heuristiques ou sur l’API distante Hugging Face (BLIP captioning).

### Scorecard de maturité

| Domaine | Maturité | Commentaire |
|---------|----------|-------------|
| Pipeline vidéo → plan 2D | **~70 %** | Bout-en-bout avec artefacts, traces, exports SVG/PNG/DXF |
| API reconstruction | **~75 %** | 15+ routes ; viewer 3D documenté mais absent |
| Guided scan / NBV | **~55 %** | Module cohérent, 2 tests unitaires, non intégré au job floorplan |
| Labeling / ML sémantique | **~25 %** | Heuristique + HF optionnel, désactivé par défaut |
| Ops (Docker, CI, queue persistante) | **~15 %** | Fichiers + thread in-process ; pas de conteneur ni CI |
| Documentation | **~50 %** | README partiellement **obsolète** par rapport au code |
| Tests automatisés | **~10 %** | ScanEngine uniquement |

### Verdict en une phrase

**Le cœur technique est réel et exploitable en environnement de dev/démo**, mais le service n’est pas prêt pour une charge production sans file d’attente persistante, conteneurisation, tests d’intégration, alignement doc/API, et stratégie ML pour la précision métier (murs, ouvertures, échelle).

---

## 2. Contexte produit

### Cas d’usage cible

Un utilisateur filme un **walkthrough** d’un logement (smartphone). Le service :

1. Extrait des images à intervalle régulier (`fps` 1–5).
2. Reconstruit une scène 3D sparse/dense via **COLMAP**.
3. Détecte le **plan dominant** (sol) via **Open3D RANSAC**.
4. Projette en **layout 2D normalisé** : pièces, murs, ouvertures.
5. Produit des livrables : `layout.json`, SVG, PNG, DXF optionnel.

### Ce que le service n’est pas (aujourd’hui)

- Un remplacement de solutions SaaS (CubiCasa, Matterport, HOVER) en précision certifiée.
- Un SLAM temps réel mobile intégré.
- Un générateur BIM/IFC complet.

### Deux capacités parallèles

```mermaid
flowchart LR
  subgraph A [Parcours principal]
    V[Video] --> P[Pipeline floorplan]
    P --> L[layout.json + SVG + PNG + DXF]
  end
  subgraph B [Parcours secondaire]
    M[Client mobile AR] --> S[Guided scan API]
    S --> N[Next viewpoint]
  end
  A -.->|non connecté| B
```

---

## 3. Architecture technique

### Stack

| Couche | Technologie |
|--------|-------------|
| API | FastAPI 0.3.0, Uvicorn, Pydantic v2 |
| Images | Pillow, OpenCV (`opencv-python`) |
| 3D | Open3D, COLMAP (binaire externe) |
| Vidéo | ffmpeg (externe) |
| CAD | ezdxf |
| ML distant (optionnel) | Hugging Face Inference API (BLIP) |

**Dépendances Python** (`requirements.txt`) :

```
fastapi, uvicorn, pydantic, pillow, numpy, opencv-python, open3d, python-multipart, ezdxf
```

**Outils système requis :** ffmpeg, COLMAP (configurable via `COLMAP_BIN`).

### Structure des modules

```
floorplan-service/
├── app/
│   ├── main.py                 # Point d'entrée, routers, version 0.3.0
│   ├── pipeline.py             # Queue jobs, worker thread, _run_job
│   ├── models.py               # FloorplanJobRequest, FloorplanJobCreated
│   ├── scan_models.py          # ScanRequest, NextViewResponse, etc.
│   ├── colmap_runner.py        # SfM + MVS subprocess
│   ├── open3d_floorplan.py     # RANSAC, multi-room, murs intérieurs Hough
│   ├── frame_analyzer.py       # Portes/fenêtres heuristiques
│   ├── scale_calibration.py    # Échelle via prior porte 0.9 m
│   ├── vision_labeling.py      # Labels pièces (heuristic / HF)
│   ├── svg_export.py, dxf_export.py
│   ├── api/routes/
│   │   ├── reconstruction.py # Jobs floorplan
│   │   ├── scan.py             # Guided scan
│   │   ├── depth.py            # Stub health
│   │   ├── segmentation.py     # Stub health
│   │   └── spatial.py          # Stub health
│   ├── services/
│   │   ├── job_dispatcher.py
│   │   ├── scan_engine.py
│   │   └── pipeline_manager.py # Sync helper, non utilisé par HTTP
│   ├── nbv/                    # Scoring viewpoints
│   ├── voxel/                  # Grille sparse, raycast, couverture
│   └── core/
│       ├── config.py
│       ├── logging.py
│       └── queue.py            # Placeholder Redis — non utilisé
├── tests/test_scan_engine.py
├── data/                       # jobs/, uploads/, scan-checkpoints/
└── docs/ANALYSIS_REPORT.md     # Ce document
```

### Flux de données (job floorplan)

```mermaid
flowchart TB
  Video[Video input] --> FFmpeg[ffmpeg frames]
  FFmpeg --> COLMAP[COLMAP SfM MVS]
  COLMAP --> Open3D[Open3D plane RANSAC 2D]
  Open3D --> OpenCV[frame_analyzer openings]
  OpenCV --> Scale[scale_calibration]
  Scale --> Vision[vision_labeling optional]
  Vision --> Export[SVG PNG DXF]
  Export --> Artifacts[data/jobs/job_id/]
```

### Persistance

| Stockage | Chemin | Contenu |
|----------|--------|---------|
| Jobs | `data/jobs/<job_id>/` | Artefacts par étape, trace, layout final |
| Uploads | `data/uploads/*.mp4` | Vidéos multipart |
| Scan | `data/scan-checkpoints/<sessionId>.json` | État NBV |
| Mémoire process | `JOBS`, `JOB_QUEUE`, `IDEMPOTENCY_KEYS` | Index runtime — **perdu au redémarrage** sauf relecture disque partielle via `get_job()` |

Aucune base de données, Redis, ni object store cloud.

---

## 4. Pipeline floorplan détaillé

Implémentation centrale : `app/pipeline.py` — fonction `_run_job(job_id)`.

### 4.1 Cycle de vie d’un job

| Statut | Signification |
|--------|---------------|
| `queued` | En file d’attente |
| `processing` | Worker en cours |
| `done` | Succès complet |
| `partial` | Livrable avec dégradation (COLMAP dense ou Open3D partiel) |
| `failed` | Erreur structurée (`error.code`, `retryable`) |
| `cancelling` / `cancelled` | Annulation demandée |

Champs job notables : `attempt`, `maxAttempts: 3` (stocké mais **sans boucle de retry automatique**), `qualityTier`, `estimateDimensions`.

### 4.2 Étapes du pipeline

#### Étape 0 — Persistance entrée (`persist_input`)

- Copie ou référence la vidéo dans `01_input/video_input.mp4`.
- Écrit `input_info.json`.
- **Échec possible :** chemin local invalide, URL non téléchargée (pas de fetch HTTP implémenté pour `videoUrl` distant dans tous les cas — dépend du chemin fourni).

#### Étape 1 — Extraction frames (`ffmpeg_extract`)

- **Algorithme :** `ffmpeg -i video -vf fps=N frame_%04d.jpg`
- **Seuil :** ≥ 2 frames pour COLMAP ; ≥ 4 pour analyse ouvertures.
- **Code erreur :** `FAILED_FRAME_EXTRACTION`
- **Artefacts :** `02_frames/`, `step_status.json`

#### Étape 2 — Reconstruction 3D (`colmap_dense`)

- **Module :** `app/colmap_runner.py`
- **Pipeline COLMAP :**
  - `feature_extractor` (SIFT, GPU optionnel via `COLMAP_USE_GPU`)
  - `exhaustive_matcher`
  - `mapper` (sparse)
  - Dense (si succès) : `image_undistorter`, `patch_match_stereo`, `stereo_fusion`
- **Sorties :** `sparse/`, `dense/fused.ply`, `sparse_points.ply`, logs par commande dans `03_colmap/logs/`
- **Statuts :** `ok`, `partial` (sparse seul), `error`
- **Code erreur :** `FAILED_SFM` (`retryable: true` dans le JSON d’erreur, mais pas de re-queue auto)
- **Résolution binaire :** `COLMAP_BIN` → PATH → chemins Windows courants

#### Étape 3 — Extraction plan 2D (`open3d_floorplan`)

- **Module :** `app/open3d_floorplan.py`
- **Algorithme :**
  1. Chargement PLY (fused prioritaire, sinon sparse)
  2. `voxel_down_sample(0.05)`
  3. `segment_plane` RANSAC (`distance_threshold=0.05`)
  4. Projection des inliers sur le plan → canvas 768×768
  5. **Connected components** → plusieurs polygones `room_N`
  6. Murs extérieurs par arête de polygone (`wall_type: external`)
  7. **Murs intérieurs** : Canny + `HoughLinesP`, max 8 segments (`wall_type: interior`)
  8. Dimensions via `FLOORPLAN_SPAN_M` (mur le plus long = référence)
- **Seuil qualité :** `OPEN3D_MIN_INLIERS` (défaut 80) → statut `partial` si insuffisant
- **Fallback :** rectangle `minAreaRect` si pas de contour valide
- **Échec bloquant :** pas de nuage utilisable → `FAILED_GEOMETRY_EXTRACTION`

#### Étape 4 — Détection ouvertures (`frame_analysis`)

- **Module :** `app/frame_analyzer.py`
- **Méthode :** Canny + contours ; heuristiques aspect ratio et position verticale
  - Porte : ratio 0.25–0.9, partie basse du frame
  - Fenêtre : ratio 1.5–6.0, zone médiane-haute
- **Limite :** `num_walls=4` codé en dur dans l’appel pipeline — suppose périmètre quadrilatéral simplifié
- **Artefact :** `02_frames/openings_detected.json`

#### Étape 5 — Calibration échelle (`scale_calibration`)

- **Module :** `app/scale_calibration.py`
- **Prior :** largeur porte standard **0.9 m**
- **Agrégation :** médiane robuste des échelles candidates (confiance min 0.45)
- **Résultat :** met à jour `dimensions.scale_m_per_unit` et `wall_lengths_m` si `status: calibrated`
- **Limite :** pas de métrologie certifiée ; dépend de la qualité de détection des portes

#### Étape 6 — Labeling pièces (`vision_labeling`)

- **Module :** `app/vision_labeling.py`
- **Défaut :** `VISION_ENABLED=0` → skip avec statut `disabled`
- **Modes :**
  - `heuristic` : classement par aire (living_room, bedroom, kitchen…)
  - `huggingface` : BLIP caption sur 5 frames échantillonnées → mapping mots-clés
- **Champs ajoutés :** `label`, `label_confidence`, `label_source` par room

#### Étape 7 — Export (`export_floorplan`)

- `layout.json`, `floorplan.svg`, `floorplan.png` (512×512, symboles architecturaux)
- `floorplan.dxf` via `ezdxf` (fail-soft si erreur)
- `dxf_status.json`, `labeling_status.json`

### 4.3 Observabilité

Chaque étape alimente `pipeline_trace.jsonl` (JSON lines : stage, status, payload). Logs applicatifs via `app/core/logging.py` (`LOG_LEVEL`).

### 4.4 Paramètres API sans effet sur le pipeline

| Paramètre | Stocké | Utilisé dans `_run_job` |
|-----------|--------|-------------------------|
| `estimateDimensions` | Oui | **Non** (lu ligne 430, jamais branché) |
| `qualityTier` | Oui | **Non** (seulement dans `result.qualityTierProduced`) |
| `maxAttempts` | Oui (valeur 3) | **Non** (pas de re-soumission worker) |

---

## 5. Module guided scan / NBV

### Rôle

Guider un client (ex. application mobile) vers la **prochaine position de caméra** pour maximiser la couverture d’un espace 3D inconnu, à partir de **keypoints 3D et poses** fournis par le client — pas à partir de la vidéo floorplan.

### Composants

| Package | Fichiers clés | Rôle |
|---------|---------------|------|
| `voxel/` | `grid.py`, `update.py`, `raycast.py`, `coverage.py` | Grille sparse, accumulation confiance |
| `nbv/` | `cluster.py`, `candidate_views.py`, `scoring.py`, `uncertainty.py` | Clusters voxels incertains, candidats, score |
| `services/scan_engine.py` | Orchestration sessions, checkpoints JSON |

### Phases

- **Exploration :** voxel_size 0.15 m, rayon candidats 1.2 m
- **Refinement :** si couverture ≥ 95 %, réduction voxel (×0.6, min 0.08 m)

### Tests

`tests/test_scan_engine.py` — 2 cas : ingest + coverage ; session manquante → vue par défaut `forward`.

### Intégration produit

**Aucun lien** avec `submit_job()` / pipeline COLMAP. Deux produits en un seul dépôt.

---

## 6. Inventaire API REST

### 6.1 Santé globale

| Méthode | URL | Description |
|---------|-----|-------------|
| GET | `/health` | `{"status":"ok"}` |

### 6.2 Reconstruction / floorplan jobs

Préfixes dupliqués : `/jobs/...` et `/v1/jobs/...` (sauf pointcloud et list).

| Méthode | URL | Description |
|---------|-----|-------------|
| POST | `/jobs/floorplan`, `/v1/jobs/floorplan` | Créer job (JSON `FloorplanJobRequest`) |
| POST | `/jobs/floorplan/upload`, `/v1/jobs/floorplan/upload` | Créer job (multipart vidéo) |
| GET | `/jobs/{job_id}`, `/v1/jobs/{job_id}` | Statut + résultat complet |
| GET | `/jobs/{job_id}/trace`, `/v1/jobs/{job_id}/trace` | Tail `pipeline_trace.jsonl` (`tail` 1–500) |
| GET | `/jobs` | Liste jobs récents (`limit` 1–100) |
| POST | `/jobs/{job_id}/cancel`, `/v1/jobs/{job_id}/cancel` | Annuler |
| GET | `/jobs/{job_id}/preview`, `/v1/...` | PNG |
| GET | `/jobs/{job_id}/svg`, `/v1/...` | SVG |
| GET | `/jobs/{job_id}/layout`, `/v1/...` | layout.json |
| GET | `/jobs/{job_id}/dxf`, `/v1/...` | DXF |
| GET | `/jobs/{job_id}/pointcloud?source=auto\|fused\|sparse\|plane` | PLY |

**Documenté dans README mais absent du code :**

| Méthode | URL | Statut |
|---------|-----|--------|
| GET | `/jobs/{job_id}/viewer?source=...` | **Non implémenté** |

### 6.3 Guided scan

| Méthode | URL | Description |
|---------|-----|-------------|
| POST | `/scan`, `/v1/scan` | Ingérer frames + retourner next view |
| GET | `/next-view`, `/v1/next-view?scanSessionId=` | Prochaine vue |
| GET | `/coverage`, `/v1/coverage?scanSessionId=` | Snapshot couverture |
| GET | `/v1/scan/metrics` | Métriques moteur |

### 6.4 Microservices placeholder

| Préfixe | Health |
|---------|--------|
| `/v1/depth/health` | `{"status":"ok","service":"depth"}` |
| `/v1/segmentation/health` | idem segmentation |
| `/v1/spatial/health` | idem spatial |

### 6.5 Modèle de requête job

```python
# app/models.py
class FloorplanJobRequest(BaseModel):
    videoUrl: str
    fps: int = Field(default=1, ge=1, le=5)
    estimateDimensions: bool = True
    idempotencyKey: str | None = None
    qualityTier: Literal["fast", "standard", "high"] = "standard"
```

---

## 7. Évaluation ML / CV

### 7.1 Paradigme réel

| Composant | Type | Apprentissage |
|-----------|------|---------------|
| COLMAP | Géométrie multi-vues classique | N/A (outil externe) |
| Open3D RANSAC | Géométrie | N/A |
| frame_analyzer | Heuristiques OpenCV | N/A |
| scale_calibration | Prior bayésien simplifié (porte 0.9 m) | N/A |
| vision_labeling | Heuristique ou API BLIP | Pas de fine-tuning local |
| NBV | Scoring pondéré manuel (`nbv/scoring.py`) | N/A |

**Conclusion :** le nom « Floorplan AI Service » reflète surtout une **ambition produit** ; l’implémentation actuelle est **CV géométrique + règles**, pas du deep learning end-to-end.

### 7.2 Plafond de précision attendu

| Tâche | Facteur limitant |
|-------|------------------|
| Forme pièce | Un plan dominant ; multi-room = composantes 2D sur projection, pas reconstruction volumique des cloisons |
| Murs intérieurs | Hough sur occupancy — faux positifs / manques fréquents |
| Portes/fenêtres | Contours 2D par frame, pas de modèle dédié ni fusion multi-vue robuste |
| Échelle absolue | `FLOORPLAN_SPAN_M` ou prior porte — erreur si mauvaise détection ou pièce non standard |
| Labels pièces | Heuristique surface ou caption générique BLIP — faible garantie métier |

### 7.3 Comparaison avec APIs SaaS (référence marché)

| Critère | floorplan-service | CubiCasa / Matterport / HOVER |
|---------|-------------------|-------------------------------|
| Précision plan | Variable, démo | Production, datasets massifs |
| Multi-étages | Non | Oui (selon produit) |
| Matériaux / BIM | Non | Partiel / oui |
| Coût infra | Self-hosted + GPU optionnel | Abonnement API |
| Contrôle données | Total | Dépend fournisseur |

### 7.4 Pistes d’évolution ML (recommandations ingénieur)

**Court terme (sans réentraînement)**

- Activer et journaliser A/B `VISION_ENABLED` + comparaison heuristic vs HF.
- Exposer `FLOORPLAN_SPAN_M` ou saisie utilisateur « longueur mur connue » dans l’API.
- Brancher `qualityTier` sur : `fps`, skip MVS dense, résolution frames.

**Moyen terme**

- Détecteur supervisé ouvertures/murs (YOLOv8 / SegFormer) fine-tuné sur frames walkthrough.
- Métriques : IoU polygone pièce, erreur angulaire murs, F1 ouvertures — jeu de validation interne.

**Long terme**

- Modèle floorplan monolithique type CubiCasa5k ou fusion sparse 3D + segmentation 2D.
- Option hybride : API SaaS en fallback si confiance pipeline < seuil.

### 7.5 Absence de MLOps

- Pas de `mlflow`, pas de versioning modèles, pas de dataset annoté versionné.
- Pas de tests de non-régression sur layouts golden.

---

## 8. État des fonctionnalités (matrice corrigée)

Matrice **alignée sur le code** au 21/05/2026 — à comparer avec le tableau du README (souvent obsolète).

| Fonctionnalité | Statut code | Détail |
|----------------|-------------|--------|
| Extraction frames ffmpeg | ✅ Fonctionnel | |
| COLMAP sparse SfM | ✅ Fonctionnel | CPU/GPU via env |
| COLMAP dense MVS | ⚠️ Partiel | GPU/driver ; fallback sparse |
| Plan 2D Open3D RANSAC | ✅ Fonctionnel | |
| Périmètre 4+ murs extérieurs | ✅ Fonctionnel | Par polygone room |
| Pièces multiples | ⚠️ Partiel | `connectedComponents` dans open3d_floorplan |
| Murs intérieurs | ⚠️ Partiel | Hough, max 8 segments |
| Portes / fenêtres heuristiques | ⚠️ Partiel | Précision variable |
| Symboles SVG + cotations PNG | ✅ Fonctionnel | |
| Dimensions estimées | ⚠️ Partiel | Span + calibration porte |
| Calibration échelle absolue | ⚠️ Partiel | Prior 0.9 m, pas référence AR |
| Export DXF | ✅ Fonctionnel | Route + pipeline |
| Export IFC | ❌ Absent | |
| Label rooms | ⚠️ Partiel | Désactivé par défaut |
| Visionneuse 3D Three.js | ❌ Absent | README faux positif |
| GPT-4V | ❌ Absent | HF BLIP seulement en option |
| qualityTier effectif | ❌ Absent | Cosmétique API |
| estimateDimensions effectif | ❌ Absent | Champ mort |
| Retry maxAttempts | ❌ Absent | Flag retryable seulement |
| File persistante | ❌ Absent | deque in-memory |
| Docker / CI | ❌ Absent | |
| Guided scan NBV | ⚠️ Partiel | Module isolé, peu testé |

---

## 9. Écarts documentation vs code

| Source README / exemples | Réalité code | Gravité |
|--------------------------|--------------|---------|
| `/jobs/{id}/viewer` Three.js ✅ | Route inexistante | **Haute** — promesse utilisateur |
| Port test `8101` vs exemples `8001` | Incohérence doc | Moyenne |
| Matrice « À faire » DXF, multi-room, murs int., labels | Déjà partiellement codé | Moyenne — confusion équipe |
| Dépendances README sans `ezdxf`, `python-multipart` | Requis pour upload + DXF | Faible |
| `FLOORPLAN_SPAN_M` documenté | Absent de `.env.example` | Faible |
| Pipeline README sans scale/label/DXF | Code les exécute | Faible — doc incomplète |
| `estimateDimensions`, `qualityTier`, `maxAttempts` | Non branchés | **Haute** — contrat API trompeur |

---

## 10. Dette technique et risques

### 10.1 Risques opérationnels

| Risque | Impact | Mitigation suggérée |
|--------|--------|---------------------|
| Redémarrage process | Jobs en queue perdus | Redis/RQ + statut persistant |
| Worker unique (thread daemon) | Débit limité, pas de parallélisme | Pool workers ou Celery |
| COLMAP long / GPU | Timeouts HTTP côté client | Jobs async + webhook (déjà async mais pas de callback) |
| Disque `data/` | Croissance illimitée | TTL artefacts, S3 |
| Windows paths COLMAP | Échec SfM silencieux si mal configuré | Health check dépendances au `/health` étendu |

### 10.2 Risques qualité produit

- Vidéos peu texturées → nuage sparse → layout fallback rectangle.
- Appartements multi-niveaux / plafonds inclinés → plan dominant incorrect.
- `num_walls=4` dans frame_analyzer inadapté aux layouts complexes.

### 10.3 Risques sécurité (hors scope durcissement actuel)

- Pas d’authentification sur les routes.
- `videoUrl` peut pointer vers chemins locaux — valider en production.
- Clé `VISION_API_KEY` en env — ne pas committer `.env`.

### 10.4 Code mort / placeholders

- `app/core/queue.py` — commentaire « future Redis », jamais importé pour la queue réelle.
- `pipeline_manager.create_and_run_job` — chemin synchrone non exposé HTTP.
- Routers depth/segmentation/spatial — health only.

---

## 11. Roadmap priorisée

### P0 — Documentation et honnêteté du contrat (effort **S**)

| # | Tâche | Effort |
|---|-------|--------|
| P0.1 | Mettre à jour README : endpoints complets, matrice §8, deps, port unique | S |
| P0.2 | Implémenter `/jobs/{id}/viewer` **ou** retirer toute mention Three.js | S–M |
| P0.3 | Compléter `.env.example` (`FLOORPLAN_SPAN_M`, `LOG_LEVEL`) | S |
| P0.4 | Documenter champs API morts ou les brancher | S |

### P1 — Production hardening (effort **M–L**)

| # | Tâche | Effort |
|---|-------|--------|
| P1.1 | Dockerfile + health ffmpeg/COLMAP | M |
| P1.2 | File d’attente persistante (Redis/RQ) | L |
| P1.3 | Boucle retry `maxAttempts` si `error.retryable` | M |
| P1.4 | Tests intégration pipeline (COLMAP mocké) | L |
| P1.5 | CI (lint + unittest) | M |

### P2 — Qualité géométrique et ML (effort **L–XL**)

| # | Tâche | Effort |
|---|-------|--------|
| P2.1 | Benchmark `VISION_ENABLED` + dataset interne | L |
| P2.2 | Détecteur NN ouvertures/murs | XL |
| P2.3 | Graphe murs/pièces cohérent multi-room | L |
| P2.4 | Échelle : marqueur AR / saisie utilisateur | M |
| P2.5 | Export IFC | L |

### P3 — Plateforme et produit (effort **M–L**)

| # | Tâche | Effort |
|---|-------|--------|
| P3.1 | Presets `qualityTier` → fps / dense / frames max | M |
| P3.2 | Fusion guided scan ↔ pipeline vidéo | L |
| P3.3 | Implémenter ou supprimer routers depth/segmentation/spatial | S |

---

## 12. Annexes

### A. Variables d'environnement

| Variable | Fichier | Défaut | Rôle |
|----------|---------|--------|------|
| `COLMAP_BIN` | `.env.example` | auto PATH | Exécutable COLMAP |
| `COLMAP_USE_GPU` | `.env.example` | `0` | SIFT GPU |
| `OPEN3D_MIN_INLIERS` | `.env.example` | `80` | Seuil statut partial |
| `FLOORPLAN_SPAN_M` | code seulement | `5.0` | Échelle mur le plus long |
| `APP_HOST` | config.py | `0.0.0.0` | Bind |
| `APP_PORT` | config.py | `8101` | Port |
| `APP_RELOAD` | config.py | reload dev | Uvicorn |
| `LOG_LEVEL` | logging.py | `INFO` | Logs |
| `VISION_ENABLED` | `.env.example` | `0` | Stage labeling |
| `VISION_PROVIDER` | `.env.example` | `heuristic` | `heuristic` \| HF |
| `VISION_API_KEY` | `.env.example` | vide | Token HF |
| `HF_MODEL` | `.env.example` | BLIP base | Modèle inference |

### B. Arborescence job (`data/jobs/<job_id>/`)

```
request.json
pipeline_trace.jsonl
01_input/          video_input.mp4, input_info.json
02_frames/         frame_*.jpg, openings_detected.json, step_status.json
03_colmap/         sparse/, dense/, *.ply, logs/, step_status.json
04_open3d/         plane_inliers.ply, layout_open3d.json, calibration.json, step_status.json
05_output/         layout.json, floorplan.svg, floorplan.png, floorplan.dxf,
                   labeling_status.json, dxf_status.json
```

### C. Format `layout.json` (champs principaux)

```json
{
  "rooms": [{ "id": "room_1", "polygon": [[x,y], ...], "label": "...", "label_confidence": 0.35, "label_source": "heuristic" }],
  "walls": [{ "id": "wall_1", "from": [x,y], "to": [x,y], "thickness": 0.15, "wall_type": "external" }],
  "openings": [{ "type": "door", "wall_id": "wall_2", "position": 0.46, "width": 0.14, "confidence": 0.7 }],
  "dimensions": { "scale_m_per_unit": 5.08, "width_m": 5.08, "height_m": 5.08, "wall_lengths_m": {}, "note": "..." },
  "calibration": { "status": "calibrated", "scale_m_per_unit": 4.9, "confidence": 0.6 }
}
```

Coordonnées normalisées **[0, 1]** pour polygones et murs.

### D. Codes d'erreur job

| Code | retryable (JSON) | Retry auto worker |
|------|------------------|-------------------|
| `FAILED_FRAME_EXTRACTION` | false | Non |
| `FAILED_SFM` | true | Non |
| `FAILED_GEOMETRY_EXTRACTION` | false | Non |
| `FAILED_INTERNAL` | false | Non |

### E. Lancer les tests

```powershell
cd floorplan-service
.\venv\Scripts\Activate.ps1
python -m unittest tests.test_scan_engine -v
```

### F. Fichiers source critiques (référence rapide)

| Fichier | Lignes de responsabilité |
|---------|-------------------------|
| `app/pipeline.py` | Queue, worker, `_run_job`, exports |
| `app/colmap_runner.py` | SfM/MVS subprocess |
| `app/open3d_floorplan.py` | RANSAC, rooms, interior walls |
| `app/frame_analyzer.py` | Openings heuristics |
| `app/scale_calibration.py` | Door scale |
| `app/vision_labeling.py` | Room labels |
| `app/api/routes/reconstruction.py` | HTTP jobs |
| `app/services/scan_engine.py` | NBV sessions |

### G. Lancement service

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Éditer COLMAP_BIN, etc.
python -m app.main
# → http://localhost:8101/health
```

---

## Historique du document

| Version | Date | Changement |
|---------|------|------------|
| 1.0 | 2026-05-21 | Rapport initial d'audit expert |

---

*Ce rapport complète le [README.md](../README.md) opérationnel. Pour toute évolution du code, mettre à jour ce document lors des releases majeures.*
