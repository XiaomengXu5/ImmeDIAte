# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""Configuration, path resolution, and persistent lightweight local state for ImmeDIAte Web."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

WEBAPP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = WEBAPP_ROOT.parent
ENGINE_DIR = REPO_ROOT / "engine"

# Ensure `rtdia` and `qc_plugin` are importable without requiring editable pip install
for _p in (str(ENGINE_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


@dataclass
class AppConfig:
    repo_root: Path = REPO_ROOT
    webapp_root: Path = WEBAPP_ROOT
    frontend_dist_dir: Path = WEBAPP_ROOT / "frontend" / "dist"
    demo_root_dir: Path = WEBAPP_ROOT / ".demo_cohort"
    state_file: Path = WEBAPP_ROOT / ".state.json"
    allowed_roots: List[Path] = field(default_factory=list)
    host: str = "0.0.0.0"
    port: int = 8080

    def __post_init__(self) -> None:
        env_roots = os.environ.get("IMMEDIATE_ALLOWED_ROOTS", "").strip()
        if env_roots and not self.allowed_roots:
            sep = ";" if os.name == "nt" else ":"
            self.allowed_roots = [Path(p).expanduser().resolve() for p in env_roots.split(sep) if p.strip()]
        elif self.allowed_roots:
            self.allowed_roots = [Path(p).expanduser().resolve() for p in self.allowed_roots]

    def default_browse_roots(self) -> List[Dict[str, str]]:
        """Return convenient starting roots for the server-side folder picker."""
        roots: List[Dict[str, str]] = []
        seen = set()

        def _add(label: str, path: Path) -> None:
            try:
                rp = path.expanduser().resolve()
                if rp.exists() and str(rp) not in seen:
                    seen.add(str(rp))
                    roots.append({"label": label, "path": str(rp)})
            except OSError:
                pass

        if self.allowed_roots:
            for idx, r in enumerate(self.allowed_roots):
                _add(r.name or f"Root {idx + 1}", r)
            return roots

        _add("Demo Cohorts", self.demo_root_dir)
        _add("Repository", self.repo_root)
        _add("Home", Path.home())
        if os.name == "nt":
            for drive in ("W:\\", "D:\\", "E:\\", "C:\\"):
                _add(f"Drive {drive[0]}:", Path(drive))
        else:
            for extra in (Path("/Volumes"), Path("/mnt"), Path("/data")):
                _add(extra.name, extra)
        return roots

    def is_path_allowed(self, target: Path) -> bool:
        if not self.allowed_roots:
            return True
        try:
            resolved = target.expanduser().resolve()
        except OSError:
            return False
        for root in self.allowed_roots:
            try:
                resolved.relative_to(root)
                return True
            except ValueError:
                continue
        return False


class LocalStateStore:
    """Tiny JSON file persistence for pinned cohorts, external links, and sample group maps."""

    def __init__(self, state_file: Path):
        self.state_file = state_file
        self._data: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        if self.state_file.exists():
            try:
                raw = json.loads(self.state_file.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return raw
            except (OSError, json.JSONDecodeError):
                pass
        return {
            "pinned_cohorts": [],
            "cohort_groups": {},
            "cohort_links": {},
        }

    def _save(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.state_file)

    def list_pinned(self) -> List[Dict[str, Any]]:
        return list(self._data.get("pinned_cohorts", []))

    def pin_cohort(self, cohort_id: str, path: str, label: str) -> None:
        pinned = [p for p in self._data.get("pinned_cohorts", []) if p.get("path") != path]
        pinned.insert(0, {"id": cohort_id, "path": path, "label": label})
        self._data["pinned_cohorts"] = pinned[:24]
        self._save()

    def unpin_cohort(self, path: str) -> None:
        self._data["pinned_cohorts"] = [
            p for p in self._data.get("pinned_cohorts", []) if p.get("path") != path
        ]
        self._save()

    def get_groups(self, cohort_key: str) -> Optional[Dict[str, str]]:
        val = self._data.get("cohort_groups", {}).get(cohort_key)
        return dict(val) if isinstance(val, dict) else None

    def set_groups(self, cohort_key: str, group_map: Dict[str, str]) -> None:
        self._data.setdefault("cohort_groups", {})[cohort_key] = dict(group_map)
        self._save()

    def get_links(self, cohort_key: str) -> Dict[str, str]:
        val = self._data.get("cohort_links", {}).get(cohort_key)
        return dict(val) if isinstance(val, dict) else {}

    def set_links(self, cohort_key: str, csrbin_dir: Optional[str] = None, speclib_path: Optional[str] = None) -> Dict[str, str]:
        links = self.get_links(cohort_key)
        if csrbin_dir is not None:
            if csrbin_dir.strip():
                links["csrbin_dir"] = csrbin_dir.strip()
            else:
                links.pop("csrbin_dir", None)
        if speclib_path is not None:
            if speclib_path.strip():
                links["speclib_path"] = speclib_path.strip()
            else:
                links.pop("speclib_path", None)
        self._data.setdefault("cohort_links", {})[cohort_key] = links
        self._save()
        return links
