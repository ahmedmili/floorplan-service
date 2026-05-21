import logging
import shutil
import subprocess
import os
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)


def _run_and_log(cmd: list[str], cwd: Path, log_file: Path) -> dict[str, Any]:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=False)
    log_file.write_text(
        "\n".join(
            [
                f"CMD: {' '.join(cmd)}",
                f"RETURN_CODE: {proc.returncode}",
                "",
                "STDOUT:",
                proc.stdout or "",
                "",
                "STDERR:",
                proc.stderr or "",
            ]
        ),
        encoding="utf-8",
    )
    return {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}


def _resolve_colmap_bin() -> str | None:
    # 1) explicit override (best for Windows setups)
    colmap_env = os.getenv("COLMAP_BIN")
    if colmap_env and Path(colmap_env).exists():
        return colmap_env

    # 2) PATH lookup
    for candidate in ("colmap", "colmap.exe", "COLMAP.bat"):
        found = shutil.which(candidate)
        if found:
            return found

    # 3) common Windows install locations
    common_paths = [
        Path(r"C:\Program Files\COLMAP\COLMAP.bat"),
        Path(r"C:\Program Files\COLMAP\colmap.exe"),
        Path(r"C:\Program Files (x86)\COLMAP\COLMAP.bat"),
        Path(r"C:\Program Files (x86)\COLMAP\colmap.exe"),
    ]
    for p in common_paths:
        if p.exists():
            return str(p)

    return None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def run_colmap_pipeline(frames_dir: Path, colmap_dir: Path) -> dict[str, Any]:
    """
    Run COLMAP SfM + MVS and persist logs/artifacts.
    """
    _log.info(
        "COLMAP pipeline start frames_dir=%s colmap_dir=%s gpu=%s",
        frames_dir,
        colmap_dir,
        _env_bool("COLMAP_USE_GPU", default=False),
    )
    colmap_bin = _resolve_colmap_bin()
    if not colmap_bin:
        return {
            "status": "error",
            "message": "COLMAP executable not found. Configure COLMAP_BIN or add COLMAP to PATH.",
            "debug": {
                "cwd": str(colmap_dir),
                "env_COLMAP_BIN": os.getenv("COLMAP_BIN"),
                "which_colmap": shutil.which("colmap"),
                "which_colmap_exe": shutil.which("colmap.exe"),
                "which_colmap_bat": shutil.which("COLMAP.bat"),
            },
        }

    frames = sorted(frames_dir.glob("frame_*.jpg"))
    if len(frames) < 2:
        _log.warning("COLMAP skipped: only %s frames (need >=2)", len(frames))
        return {
            "status": "error",
            "message": "Not enough frames for COLMAP (need at least 2).",
            "frames_count": len(frames),
        }

    db_path = colmap_dir / "database.db"
    sparse_dir = colmap_dir / "sparse"
    dense_dir = colmap_dir / "dense"
    logs_dir = colmap_dir / "logs"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    dense_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    use_gpu = _env_bool("COLMAP_USE_GPU", default=False)
    use_gpu_flag = "1" if use_gpu else "0"

    steps = [
        (
            "feature_extractor",
            [
                colmap_bin,
                "feature_extractor",
                "--database_path",
                str(db_path),
                "--image_path",
                str(frames_dir),
                "--ImageReader.single_camera",
                "1",
                "--SiftExtraction.use_gpu",
                use_gpu_flag,
            ],
        ),
        (
            "exhaustive_matcher",
            [
                colmap_bin,
                "exhaustive_matcher",
                "--database_path",
                str(db_path),
                "--SiftMatching.use_gpu",
                use_gpu_flag,
            ],
        ),
        (
            "mapper",
            [
                colmap_bin,
                "mapper",
                "--database_path",
                str(db_path),
                "--image_path",
                str(frames_dir),
                "--output_path",
                str(sparse_dir),
            ],
        ),
    ]

    for step_name, cmd in steps:
        _log.info("COLMAP algorithm=%s (SfM sparse)", step_name)
        res = _run_and_log(cmd, cwd=colmap_dir, log_file=logs_dir / f"{step_name}.log")
        _log.info("COLMAP algorithm=%s returncode=%s log=%s", step_name, res["returncode"], logs_dir / f"{step_name}.log")
        if res["returncode"] != 0:
            _log.error("COLMAP step failed algorithm=%s returncode=%s", step_name, res["returncode"])
            return {
                "status": "error",
                "message": f"COLMAP step failed: {step_name}",
                "step": step_name,
                "log_file": str(logs_dir / f"{step_name}.log"),
            }

    model_dirs = sorted([d for d in sparse_dir.iterdir() if d.is_dir()])
    _log.info("COLMAP mapper produced %s sparse model dir(s)", len(model_dirs))
    if not model_dirs:
        return {
            "status": "error",
            "message": "Mapper produced no sparse model directory.",
            "step": "mapper",
            "log_file": str(logs_dir / "mapper.log"),
        }
    model_dir = model_dirs[0]

    # Export sparse model to PLY as fallback (usable by Open3D even if dense fails)
    sparse_ply = colmap_dir / "sparse_points.ply"
    convert_cmd = [
        colmap_bin,
        "model_converter",
        "--input_path",
        str(model_dir),
        "--output_path",
        str(sparse_ply),
        "--output_type",
        "PLY",
    ]
    _log.info("COLMAP algorithm=model_converter (sparse -> PLY)")
    convert_res = _run_and_log(
        convert_cmd, cwd=colmap_dir, log_file=logs_dir / "model_converter.log"
    )
    _log.info("COLMAP model_converter returncode=%s", convert_res["returncode"])
    sparse_ply_path = str(sparse_ply) if sparse_ply.exists() else None

    dense_steps = [
        (
            "image_undistorter",
            [
                colmap_bin,
                "image_undistorter",
                "--image_path",
                str(frames_dir),
                "--input_path",
                str(model_dir),
                "--output_path",
                str(dense_dir),
                "--output_type",
                "COLMAP",
            ],
        ),
        (
            "patch_match_stereo",
            [
                colmap_bin,
                "patch_match_stereo",
                "--workspace_path",
                str(dense_dir),
            ],
        ),
        (
            "stereo_fusion",
            [
                colmap_bin,
                "stereo_fusion",
                "--workspace_path",
                str(dense_dir),
                "--output_path",
                str(dense_dir / "fused.ply"),
            ],
        ),
    ]

    dense_error = None
    for step_name, cmd in dense_steps:
        _log.info("COLMAP algorithm=%s (dense MVS)", step_name)
        res = _run_and_log(cmd, cwd=colmap_dir, log_file=logs_dir / f"{step_name}.log")
        _log.info("COLMAP algorithm=%s returncode=%s", step_name, res["returncode"])
        if res["returncode"] != 0:
            dense_error = {
                "message": f"COLMAP step failed: {step_name}",
                "step": step_name,
                "log_file": str(logs_dir / f"{step_name}.log"),
            }
            break

    fused = dense_dir / "fused.ply"
    if dense_error:
        _log.warning("COLMAP dense incomplete; sparse fallback status=partial step=%s", dense_error.get("step"))
        return {
            "status": "partial",
            "message": dense_error["message"],
            "step": dense_error["step"],
            "log_file": dense_error["log_file"],
            "gpu_enabled": use_gpu,
            "frames_count": len(frames),
            "database_path": str(db_path),
            "sparse_model_dir": str(model_dir),
            "sparse_ply": sparse_ply_path,
            "dense_workspace": str(dense_dir),
            "fused_ply": str(fused) if fused.exists() else None,
            "logs_dir": str(logs_dir),
            "colmap_bin": colmap_bin,
            "model_converter_ok": convert_res["returncode"] == 0,
        }
    _log.info("COLMAP SfM/MVS completed OK fused_ply=%s", fused.exists())
    return {
        "status": "ok",
        "message": "COLMAP SfM/MVS finished.",
        "gpu_enabled": use_gpu,
        "frames_count": len(frames),
        "database_path": str(db_path),
        "sparse_model_dir": str(model_dir),
        "sparse_ply": sparse_ply_path,
        "dense_workspace": str(dense_dir),
        "fused_ply": str(fused) if fused.exists() else None,
        "logs_dir": str(logs_dir),
        "colmap_bin": colmap_bin,
        "model_converter_ok": convert_res["returncode"] == 0,
    }

