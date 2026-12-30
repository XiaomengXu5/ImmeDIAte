# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
ImmeDIAte Web — Embeddable Read-Only FastAPI Application.

Provides clean REST APIs for:
  - Dataset discovery, pinning, external `.csrbin` / speclib linking, and Demo Cohort loading
  - Cohort Overview & FAIMS-safe Run QC / Calibration telemetry
  - Matrix Analytics (Log2 Pearson heatmap, Intensity Quantiles, PCA, CV%, Two-Group Volcano)
  - Protein & Precursor search / trajectories
  - Tier-1 Zero-Reread `.gpuquant` Explainability (Top-3 Apexes, 12-Fragment Mirror + LOO, 32 Features)
  - Tier-2 CPU `mmap` `.csrbin` Scan-by-Scan MS1 + MS2 XIC Extraction (< 5 ms)
  - File downloads (TSV matrices & QC summary)
  - Static offline SPA serving (`webapp/frontend/dist`)

Designed to be mounted cleanly as a standalone app OR embedded as a FastAPI sub-router
inside future multi-instrument platforms (`create_api_router()`).
"""

from __future__ import annotations

from pathlib import Path
import platform
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .cohort_loader import CohortRegistry
from .config import AppConfig, LocalStateStore
from .demo_data import ensure_demo_cohort
from .explain_engine import (
    explain_precursor_in_run,
    extract_csr_xic,
    get_precursor_cohort_provenance,
)
from .fs_browser import browse_directory
from .search_runner import (
    SearchJobManager,
    SearchJobRequest,
    build_search_command,
    detect_host_capabilities,
)


class OpenCohortRequest(BaseModel):
    path: str = Field(..., description="Absolute path to a cohort output directory")
    pin: bool = True
    reload: bool = False


class UpdateGroupsRequest(BaseModel):
    groups: Dict[str, str]


class UpdateLinksRequest(BaseModel):
    csrbin_dir: Optional[str] = None
    speclib_path: Optional[str] = None


class UnpinCohortRequest(BaseModel):
    path: str


def create_api_router(
    config: Optional[AppConfig] = None,
    state_store: Optional[LocalStateStore] = None,
    registry: Optional[CohortRegistry] = None,
) -> APIRouter:
    """
    Create the embeddable `/api` FastAPI router.
    Future multi-instrument platforms can mount this router directly onto any FastAPI app.
    """
    cfg = config or AppConfig()
    store = state_store or LocalStateStore(cfg.state_file)
    reg = registry or CohortRegistry(cfg, store)
    job_mgr = SearchJobManager(cfg)

    router = APIRouter(prefix="/api", tags=["ImmeDIAte"])

    @router.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "product": "ImmeDIAte",
            "engine_protocol": "RTDIAV21 / .gpuquant v2.1",
            "platform": platform.system(),
            "python": platform.python_version(),
            "frontend_built": (cfg.frontend_dist_dir / "index.html").is_file(),
        }

    # ------------------------------------------------------------------
    # Server-Side Directory Browser
    # ------------------------------------------------------------------
    @router.get("/fs/browse")
    def api_browse(path: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        try:
            return browse_directory(cfg, path)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Cohort Registry & Demo Loader
    # ------------------------------------------------------------------
    @router.get("/cohorts")
    def list_cohorts() -> Dict[str, Any]:
        pinned = store.list_pinned()
        items: List[Dict[str, Any]] = []
        for entry in pinned:
            p = Path(entry["path"])
            exists = p.is_dir()
            items.append(
                {
                    "id": entry["id"],
                    "label": entry["label"],
                    "path": entry["path"],
                    "exists": exists,
                    "is_demo": str(cfg.demo_root_dir.resolve()) in str(p.resolve()) if exists else False,
                }
            )
        return {"cohorts": items, "roots": cfg.default_browse_roots()}

    @router.post("/cohorts/open")
    def open_cohort(req: OpenCohortRequest) -> Dict[str, Any]:
        try:
            cohort = reg.open_cohort(Path(req.path), pin=req.pin, reload=req.reload)
            return cohort.get_overview()
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to open cohort: {exc}") from exc

    @router.post("/cohorts/demo")
    def load_demo_cohort(force: bool = Query(default=False)) -> Dict[str, Any]:
        try:
            demo_dir = ensure_demo_cohort(cfg.demo_root_dir, force=force)
            cohort = reg.open_cohort(demo_dir, pin=True, reload=force)
            return cohort.get_overview()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to prepare demo cohort: {exc}") from exc

    @router.post("/cohorts/unpin")
    def unpin_cohort(req: UnpinCohortRequest) -> Dict[str, str]:
        store.unpin_cohort(req.path)
        return {"status": "ok"}

    # ------------------------------------------------------------------
    # Cohort Overview, Groups, External Links, Analytics
    # ------------------------------------------------------------------
    def _get_cohort_or_404(cohort_id: str):
        try:
            return reg.get_cohort(cohort_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/cohorts/{cohort_id}/overview")
    def cohort_overview(cohort_id: str) -> Dict[str, Any]:
        return _get_cohort_or_404(cohort_id).get_overview()

    @router.put("/cohorts/{cohort_id}/groups")
    def update_groups(cohort_id: str, req: UpdateGroupsRequest) -> Dict[str, Any]:
        cohort = _get_cohort_or_404(cohort_id)
        updated = cohort.set_sample_groups(req.groups)
        return {"groups": updated, "unique_groups": sorted(set(updated.values()))}

    @router.put("/cohorts/{cohort_id}/links")
    def update_links(cohort_id: str, req: UpdateLinksRequest) -> Dict[str, Any]:
        try:
            cohort = reg.update_links(cohort_id, csrbin_dir=req.csrbin_dir, speclib_path=req.speclib_path)
            return cohort.get_overview()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/cohorts/{cohort_id}/analytics")
    def cohort_analytics(cohort_id: str) -> Dict[str, Any]:
        return _get_cohort_or_404(cohort_id).get_matrix_analytics()

    @router.get("/cohorts/{cohort_id}/volcano")
    def cohort_volcano(
        cohort_id: str,
        group_a: str = Query(...),
        group_b: str = Query(...),
        fc_threshold: float = Query(default=0.585, ge=0.0, le=10.0),
        fdr_threshold: float = Query(default=0.05, gt=0.0, le=1.0),
    ) -> Dict[str, Any]:
        return _get_cohort_or_404(cohort_id).compute_volcano(
            group_a=group_a,
            group_b=group_b,
            fc_threshold=fc_threshold,
            fdr_threshold=fdr_threshold,
        )

    # ------------------------------------------------------------------
    # Protein & Precursor Explorer
    # ------------------------------------------------------------------
    @router.get("/cohorts/{cohort_id}/proteins")
    def search_proteins(
        cohort_id: str,
        q: str = Query(default=""),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=50, ge=1, le=500),
        sort_by: str = Query(default="median_log2"),
        descending: bool = Query(default=True),
    ) -> Dict[str, Any]:
        return _get_cohort_or_404(cohort_id).search_proteins(
            query=q, offset=offset, limit=limit, sort_by=sort_by, descending=descending
        )

    @router.get("/cohorts/{cohort_id}/proteins/{protein_group}")
    def protein_detail(cohort_id: str, protein_group: str) -> Dict[str, Any]:
        cohort = _get_cohort_or_404(cohort_id)
        try:
            return cohort.get_protein_detail(protein_group)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Two-Tier Chromatographic Explainability Studio
    # ------------------------------------------------------------------
    @router.get("/cohorts/{cohort_id}/explain")
    def explain_precursor(
        cohort_id: str,
        precursor: str = Query(..., description="Precursor.Id string"),
        run: str = Query(..., description="Run stem name"),
        rank: Optional[int] = Query(default=None, ge=0, le=2),
    ) -> Dict[str, Any]:
        cohort = _get_cohort_or_404(cohort_id)
        return explain_precursor_in_run(cohort, precursor_str=precursor, run_name=run, selected_rank=rank)

    @router.get("/cohorts/{cohort_id}/provenance")
    def precursor_provenance(
        cohort_id: str,
        precursor: str = Query(..., description="Precursor.Id string"),
    ) -> Dict[str, Any]:
        cohort = _get_cohort_or_404(cohort_id)
        return get_precursor_cohort_provenance(cohort, precursor_str=precursor)

    @router.get("/cohorts/{cohort_id}/xic")
    def precursor_xic(
        cohort_id: str,
        precursor: str = Query(..., description="Precursor.Id string"),
        run: str = Query(..., description="Run stem name"),
        center_rt: Optional[float] = Query(default=None),
        half_win: float = Query(default=25.0, ge=5.0, le=120.0),
        ms2_tol_ppm: Optional[float] = Query(default=None, ge=1.0, le=50.0),
        ms1_tol_ppm: Optional[float] = Query(default=None, ge=1.0, le=50.0),
    ) -> Dict[str, Any]:
        cohort = _get_cohort_or_404(cohort_id)
        return extract_csr_xic(
            cohort,
            precursor_str=precursor,
            run_name=run,
            center_rt_sec=center_rt,
            half_win_sec=half_win,
            ms2_tol_ppm=ms2_tol_ppm,
            ms1_tol_ppm=ms1_tol_ppm,
        )

    # ------------------------------------------------------------------
    # File Downloads (Matrices & QC)
    # ------------------------------------------------------------------
    @router.get("/cohorts/{cohort_id}/download/{artifact}")
    def download_artifact(cohort_id: str, artifact: str):
        cohort = _get_cohort_or_404(cohort_id)
        mapping = {
            "pg_matrix": cohort.paths.pg_matrix_path,
            "pr_matrix": cohort.paths.pr_matrix_path,
            "qc_summary": cohort.paths.qc_summary_path,
            "staver_pg": cohort.paths.staver_pg_path,
        }
        target = mapping.get(artifact)
        if target is None or not target.is_file():
            raise HTTPException(status_code=404, detail=f"Artifact '{artifact}' not found in cohort.")
        return FileResponse(path=str(target), filename=target.name, media_type="text/tab-separated-values")

    # ------------------------------------------------------------------
    # Lightweight Search Launcher (Single-GPU FIFO Subprocess Queue)
    # ------------------------------------------------------------------
    @router.get("/search/capabilities")
    def search_capabilities() -> Dict[str, Any]:
        return detect_host_capabilities(cfg)

    @router.post("/search/preview")
    def preview_search(req: SearchJobRequest) -> Dict[str, Any]:
        try:
            plan = build_search_command(cfg, req, validate_inputs=False)
            return {
                "cli_preview": plan["cli_preview"],
                "out_dir": plan["out_dir"],
                "n_matched_files": plan["n_matched_files"],
                "matched_label": plan["matched_label"],
            }
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/search/jobs")
    def list_search_jobs() -> Dict[str, Any]:
        return {"jobs": job_mgr.list_jobs()}

    @router.post("/search/jobs")
    def submit_search_job(req: SearchJobRequest) -> Dict[str, Any]:
        try:
            rec = job_mgr.submit(req)
            return rec.to_dict(include_logs=True)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/search/jobs/{job_id}")
    def get_search_job(job_id: str) -> Dict[str, Any]:
        try:
            return job_mgr.get_job(job_id, include_logs=True)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/search/jobs/{job_id}/cancel")
    def cancel_search_job(job_id: str) -> Dict[str, Any]:
        try:
            return job_mgr.cancel_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return router


def create_app(config: Optional[AppConfig] = None) -> FastAPI:
    cfg = config or AppConfig()
    app = FastAPI(
        title="ImmeDIAte — Result Explorer & Chromatographic Explainability Studio",
        version="1.0.0",
        description="Read-only, engine-decoupled DIA proteomics result explorer and two-tier XIC explainability API.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(create_api_router(cfg))

    # Mount offline compiled frontend bundle (`webapp/frontend/dist`) if built
    dist_dir = cfg.frontend_dist_dir
    if dist_dir.is_dir() and (dist_dir / "index.html").is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str):
            # Serve exact static file if present (e.g. favicon.svg), else SPA fallback
            if full_path and not full_path.startswith("api/"):
                cand = (dist_dir / full_path).resolve()
                try:
                    cand.relative_to(dist_dir.resolve())
                    if cand.is_file():
                        return FileResponse(str(cand))
                except ValueError:
                    pass
            return FileResponse(str(dist_dir / "index.html"))

    return app


app = create_app()
