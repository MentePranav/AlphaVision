"""Container & runtime bootstrapper that verifies or privately fetches restricted checkpoints."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

PUBLIC_CHECKPOINT_SHA256 = {
    "alphavision_cnn.pt": "dd969392286434f4dbfa7568342df5d6ba23787f46fbeee5720d448f6912d848",
}

PRIVATE_CHECKPOINT_SHA256 = {
    "alphavision_crnn.pt": "8f836e5186118f8a548e8e7f64034d747cfc324cee17b292e995710356f36070",
    "alphavision_crnn_v21.pt": "0eae73988b05df82b525b5b28c4e6e7dd70c802301f36365156754c1e3cc5457",
    "alphavision_crnn_v22.pt": "7aa9c1e8cbe8799e3f98a2d10655869130c44b6c41eedc7df1b674a5886d089e",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file(path: Path, expected_sha256: str) -> bool:
    if not path.is_file():
        return False
    return sha256_file(path) == expected_sha256


def _provision_from_local_dir(filename: str, expected_sha256: str, target: Path) -> bool:
    local_dir = os.environ.get("ALPHAVISION_PRIVATE_MODELS_DIR", "").strip()
    if not local_dir:
        return False
    cand = Path(local_dir) / filename
    if not cand.is_file():
        return False
    tmp = target.with_suffix(".pt.tmp")
    shutil.copy2(cand, tmp)
    if not verify_file(tmp, expected_sha256):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch copying private checkpoint {cand}")
    tmp.replace(target)
    return True


def _download_with_bearer(url: str, token: str | None, expected_sha256: str, target: Path) -> None:
    headers = {"User-Agent": "AlphaVision-Bootstrap/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    tmp = target.with_suffix(".pt.tmp")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
        if not verify_file(tmp, expected_sha256):
            raise RuntimeError(f"SHA-256 verification failed for downloaded checkpoint {target.name}")
        tmp.replace(target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def provision_private_checkpoints() -> list[str]:
    """Ensure restricted IAM-trained sequence checkpoints are provisioned privately if configured."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    for pub_name, pub_sha in PUBLIC_CHECKPOINT_SHA256.items():
        pub_path = ARTIFACTS_DIR / pub_name
        if not verify_file(pub_path, pub_sha):
            print(f"[alphavision] Warning: public checkpoint {pub_name} missing or hash mismatch.", file=sys.stderr)

    hf_repo = os.environ.get("HF_MODEL_REPO", "").strip().strip("/")
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    base_url = os.environ.get("ALPHAVISION_PRIVATE_MODELS_BASE_URL", "").strip().rstrip("/")
    bearer = os.environ.get("ALPHAVISION_PRIVATE_MODELS_BEARER_TOKEN", "").strip() or None

    missing: list[str] = []
    for filename, expected_sha in PRIVATE_CHECKPOINT_SHA256.items():
        target = ARTIFACTS_DIR / filename
        if verify_file(target, expected_sha):
            print(f"[alphavision] Verified local checkpoint: {filename}")
            continue

        if _provision_from_local_dir(filename, expected_sha, target):
            print(f"[alphavision] Provisioned {filename} from ALPHAVISION_PRIVATE_MODELS_DIR")
            continue

        if hf_repo and hf_token:
            url = f"https://huggingface.co/{hf_repo}/resolve/main/{filename}"
            print(f"[alphavision] Fetching {filename} from private Hugging Face repo {hf_repo}...")
            try:
                _download_with_bearer(url, hf_token, expected_sha, target)
                print(f"[alphavision] Provisioned & SHA-256 verified: {filename}")
                continue
            except (urllib.error.URLError, RuntimeError, OSError) as exc:
                print(f"[alphavision] Error fetching {filename} from HF_MODEL_REPO: {exc}", file=sys.stderr)

        if base_url:
            url = f"{base_url}/{filename}"
            print(f"[alphavision] Fetching {filename} from configured private storage...")
            try:
                _download_with_bearer(url, bearer, expected_sha, target)
                print(f"[alphavision] Provisioned & SHA-256 verified: {filename}")
                continue
            except (urllib.error.URLError, RuntimeError, OSError) as exc:
                print(f"[alphavision] Error fetching {filename} from private storage: {exc}", file=sys.stderr)

        missing.append(filename)

    if missing:
        print(
            "[alphavision] Private IAM-trained checkpoints not present in container: "
            + ", ".join(missing)
            + ". AlphaVision 1.0 remains operational; set HF_MODEL_REPO + HF_TOKEN (or "
            + "ALPHAVISION_PRIVATE_MODELS_DIR / ALPHAVISION_PRIVATE_MODELS_BASE_URL) in hosting "
            + "secrets to enable v2.0, v2.1, and v2.2.",
            file=sys.stderr,
        )
    return missing


def main() -> int:
    provision_private_checkpoints()
    port = os.environ.get("PORT") or os.environ.get("STREAMLIT_SERVER_PORT") or "7860"
    address = os.environ.get("STREAMLIT_SERVER_ADDRESS") or "0.0.0.0"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ROOT_DIR / "app.py"),
        "--server.port",
        str(port),
        "--server.address",
        address,
        "--server.headless",
        "true",
    ]
    if os.name == "posix":
        os.execv(sys.executable, cmd)
    return subprocess.call(cmd, cwd=str(ROOT_DIR))


if __name__ == "__main__":
    raise SystemExit(main())
