import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client._pydantic_compat import to_dict, model_fields
from qdrant_client.http import models

# from dotenv import load_dotenv



def _load_settings_path() -> tuple[Path | None, str | None]:
    try:
        from src.config.settings import settings  # type: ignore

        return settings.QDRANT_PATH, settings.QDRANT_COLLECTION_NAME
    except Exception:
        return None, None


def _find_local_path(target_collection: str) -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    env_local = os.getenv("LOCAL_QDRANT_PATH")
    env_qdrant = os.getenv("QDRANT_PATH")
    settings_path, settings_collection = _load_settings_path()

    candidates: list[Path] = []
    if env_local:
        candidates.append(Path(env_local))
    if env_qdrant:
        candidates.append(Path(env_qdrant))
    if settings_path:
        candidates.append(Path(settings_path))
    candidates.append(repo_root / "data" / "qdrant_db")

    # Dedupe while preserving order
    seen: set[Path] = set()
    unique_candidates: list[Path] = []
    for p in candidates:
        p = p.expanduser().resolve()
        if p not in seen:
            unique_candidates.append(p)
            seen.add(p)

    for path in unique_candidates:
        meta_path = path / "meta.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text())
            collections = set(meta.get("collections", {}).keys())
        except Exception:
            continue
        if target_collection in collections:
            return path

    # If target not found, show what is available in any candidate
    details = []
    for path in unique_candidates:
        meta_path = path / "meta.json"
        if not meta_path.exists():
            details.append(f"- {path} (no meta.json)")
            continue
        try:
            meta = json.loads(meta_path.read_text())
            collections = list(meta.get("collections", {}).keys())
            details.append(f"- {path} (collections: {collections})")
        except Exception as exc:
            details.append(f"- {path} (error reading meta.json: {exc})")

    raise SystemExit(
        "Could not find collection "
        f"'{target_collection}' in local Qdrant storage.\n"
        "Checked:\n" + "\n".join(details)
    )


def main() -> None:
    # Ensure .env is loaded when running as a standalone script.
    load_dotenv()
    default_src = "acme_paints_products"
    default_dest = "acme_paints_products_2026_01_29"
    # Prefer explicit env/config; avoid any hardcoded self-hosted URL.
    default_remote = os.getenv("QDRANT_URL", "https://e606102b-7479-43c8-85af-f677fa1f4fea.us-east4-0.gcp.cloud.qdrant.io:6333")
    default_timeout = 300
    default_batch_size = 50
    default_max_retries = 10
    default_sleep = 0.2

    src_collection = os.getenv("SRC_COLLECTION", default_src)
    dest_collection = os.getenv("DEST_COLLECTION", default_dest)
    remote_url = os.getenv("REMOTE_QDRANT_URL", default_remote)
    remote_api_key = "REDACTED"
    remote_timeout = int(os.getenv("REMOTE_QDRANT_TIMEOUT", default_timeout))
    batch_size = int(os.getenv("MIGRATE_BATCH_SIZE", default_batch_size))
    max_retries = int(os.getenv("MIGRATE_MAX_RETRIES", default_max_retries))
    sleep_between = float(os.getenv("MIGRATE_SLEEP", default_sleep))
    wait_insert = os.getenv("MIGRATE_WAIT", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
    }

    _, settings_collection = _load_settings_path()
    if settings_collection and os.getenv("SRC_COLLECTION") is None:
        src_collection = settings_collection

    local_path = _find_local_path(src_collection)

    if not remote_url:
        raise SystemExit("REMOTE_QDRANT_URL/QDRANT_URL is not set.")
    if "203.0.113.10" in remote_url:
        raise SystemExit(
            "Refusing to use self-hosted Qdrant URL. "
            "Set QDRANT_URL/REMOTE_QDRANT_URL to your Qdrant Cloud endpoint."
        )

    print(f"Local Qdrant path: {local_path}")
    print(f"Source collection: {src_collection}")
    print(f"Destination collection: {dest_collection}")
    print(f"Remote URL: {remote_url}")

    src = QdrantClient(path=str(local_path))
    dst = QdrantClient(
        url=remote_url,
        timeout=remote_timeout,
        api_key=remote_api_key or None,
        check_compatibility=False,
    )

    if dst.collection_exists(dest_collection):
        print(f"Destination collection exists, deleting: {dest_collection}")
        dst.delete_collection(dest_collection)

    info = src.get_collection(src_collection)
    cfg = info.config
    payload_schema = info.payload_schema

    strict_mode_config = None
    if cfg.strict_mode_config is not None:
        strict_mode_config = models.StrictModeConfig(
            **{
                k: v
                for k, v in to_dict(cfg.strict_mode_config).items()
                if k in model_fields(models.StrictModeConfig)
            }
        )

    dst.create_collection(
        collection_name=dest_collection,
        vectors_config=cfg.params.vectors,
        sparse_vectors_config=cfg.params.sparse_vectors,
        shard_number=cfg.params.shard_number,
        replication_factor=cfg.params.replication_factor,
        write_consistency_factor=cfg.params.write_consistency_factor,
        on_disk_payload=cfg.params.on_disk_payload,
        hnsw_config=models.HnswConfigDiff(**to_dict(cfg.hnsw_config)),
        optimizers_config=models.OptimizersConfigDiff(**to_dict(cfg.optimizer_config)),
        wal_config=models.WalConfigDiff(**to_dict(cfg.wal_config)),
        quantization_config=cfg.quantization_config,
        strict_mode_config=strict_mode_config,
    )

    for field_name, field_info in payload_schema.items():
        dst.create_payload_index(
            collection_name=dest_collection,
            field_name=field_name,
            field_schema=field_info.data_type
            if field_info.params is None
            else field_info.params,
        )

    offset = None
    total = 0
    while True:
        points, offset = src.scroll(
            collection_name=src_collection,
            limit=batch_size,
            offset=offset,
            with_vectors=True,
            with_payload=True,
        )
        if not points:
            break
        dst.upload_points(
            collection_name=dest_collection,
            points=points,
            wait=wait_insert,
            max_retries=max_retries,
        )
        total += len(points)
        if sleep_between > 0:
            time.sleep(sleep_between)
        if offset is None:
            break

    print("migrated points:", total)
    print("source count:", src.count(src_collection).count)
    print("dest count:", dst.count(dest_collection).count)


if __name__ == "__main__":
    main()
