"""Directory-backed registry with the same contract as the MLflow adapter."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from fdm.registry.base import ModelVersion
from fdm.training.models import ModelBundle


class LocalRegistry:
    def __init__(self, root: Path, name: str = "fraud-detector") -> None:
        self.name = name
        self.root = root / name
        self.index_path = self.root / "index.json"

    def _read(self) -> dict[str, Any]:
        if not self.index_path.exists():
            return {"versions": [], "aliases": {}}
        data: dict[str, Any] = json.loads(self.index_path.read_text())
        return data

    def _write(self, data: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(json.dumps(data, indent=2))

    def _to_mv(self, v: dict[str, Any], aliases: dict[str, str]) -> ModelVersion:
        return ModelVersion(
            name=self.name, version=str(v["version"]), model_id=v["model_id"], source=v["source"],
            run_id=v.get("run_id"), aliases=tuple(sorted(a for a, ver in aliases.items() if ver == str(v["version"]))),
            tags=dict(v.get("tags", {})),
        )

    def register(self, bundle: ModelBundle, bundle_path: Path, run_id: str | None) -> ModelVersion:
        data = self._read()
        version = str(len(data["versions"]) + 1)
        dest = self.root / f"v{version}"
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundle_path, dest / "bundle.joblib")
        entry = {"version": version, "model_id": bundle.model_id, "source": dest.as_posix(), "run_id": run_id,
                 "tags": {"kind": bundle.kind, "feature_version": bundle.feature_version},
                 "created_at": datetime.now().isoformat(timespec="seconds")}
        data["versions"].append(entry)
        self._write(data)
        return self._to_mv(entry, data["aliases"])

    def attach_model_card(self, version: str, card_markdown: str) -> None:
        mv = self.get_version(version)
        (Path(mv.source) / "MODEL_CARD.md").write_text(card_markdown, encoding="utf-8")

    def set_alias(self, alias: str, version: str) -> None:
        data = self._read()
        if not any(str(v["version"]) == version for v in data["versions"]):
            raise KeyError(f"unknown version {version}")
        data["aliases"][alias] = version
        self._write(data)

    def delete_alias(self, alias: str) -> None:
        data = self._read()
        data["aliases"].pop(alias, None)
        self._write(data)

    def get_by_alias(self, alias: str) -> ModelVersion | None:
        data = self._read()
        ver = data["aliases"].get(alias)
        return self.get_version(ver) if ver else None

    def get_version(self, version: str) -> ModelVersion:
        data = self._read()
        for v in data["versions"]:
            if str(v["version"]) == str(version):
                return self._to_mv(v, data["aliases"])
        raise KeyError(f"unknown version {version}")

    def list_versions(self) -> list[ModelVersion]:
        data = self._read()
        return [self._to_mv(v, data["aliases"]) for v in data["versions"]]

    def set_tag(self, version: str, key: str, value: str) -> None:
        data = self._read()
        for v in data["versions"]:
            if str(v["version"]) == str(version):
                v.setdefault("tags", {})[key] = value
        self._write(data)

    def load_bundle(self, mv: ModelVersion) -> ModelBundle:
        return ModelBundle.load(Path(mv.source) / "bundle.joblib")
