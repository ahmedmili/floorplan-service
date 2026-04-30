# Floorplan Service — CV experience

Use this as copy for your CV, portfolio, or LinkedIn. Adjust the project context (solo, team, company, dates) to match your situation.

---

## Floorplan Service — *Computer vision / backend*

**One-line summary**

> Python **FastAPI** microservice that turns a **walkthrough video** into a **2D floor plan** (SVG + PNG) and structured **layout JSON**, using **3D reconstruction** and **geometry-based** 2D extraction.

**Context & responsibility**

- Designed and implemented an end-to-end **async REST API** (`/health`, job creation, job status, point cloud download, **Three.js** browser viewer) for generating architectural-style floor plans from user video.
- Orchestrated a **multi-stage CV/3D pipeline** with **artifact storage** per job: ffmpeg frame extraction → **COLMAP** (SfM sparse / optional MVS dense) → **Open3D** (dominant plane RANSAC, 2D projection, bounding geometry) → **OpenCV** heuristics for doors/windows → **SVG** export with standard symbols and dimension labels + **Pillow** raster preview.
- Implemented **traceability**: step-wise logging (`pipeline_trace.jsonl`), intermediate folders per stage, and configurable runtime via **environment** (COLMAP path, GPU/CPU, quality thresholds, scale assumptions).

**Tech stack**

- **Python**, **FastAPI**, **Uvicorn**, **Pydantic**
- **Open3D**, **OpenCV**, **NumPy**, **Pillow**
- **ffmpeg**, **COLMAP** (external tools)
- **Three.js** (embedded viewer for point clouds)

**Outcomes / highlights**

- Delivered a **working prototype** from video to vector floor plan and JSON layout with **estimated real-world dimensions** (configurable span), suitable for demos and iteration toward production features (multi-room, absolute scale, CAD export are explicitly scoped as future work in the project).

---

## Short bullets (limited space)

- Built a **FastAPI** service for **2D floor plan generation** from **walkthrough video**.
- Integrated **COLMAP** (3D reconstruction), **Open3D** (floor plane & layout), **OpenCV** (openings), and **SVG** export with **job-scoped artifacts** and logging.
- Exposed **REST** endpoints and a **3D point-cloud viewer** for inspection and debugging.

---

## Version courte (FR)

- Microservice **FastAPI** : génération de **plans 2D** (SVG/PNG + JSON) à partir d’une **vidéo de visite**, pipeline **ffmpeg → COLMAP → Open3D → OpenCV**, avec visionneuse **Three.js** et traçabilité par job.
