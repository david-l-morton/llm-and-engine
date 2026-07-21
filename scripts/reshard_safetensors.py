from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


def reshard(src_dir: Path, max_shard_bytes: int) -> None:
    src_file = src_dir / "model.safetensors"
    if not src_file.exists():
        raise FileNotFoundError(src_file)

    backup = src_dir / "model.safetensors.singlefile.bak"
    if not backup.exists():
        print(f"Backing up original to {backup.name}", flush=True)
        shutil.move(src_file, backup)
    else:
        print("Backup already exists, using it as source", flush=True)

    index_map: dict[str, str] = {}
    total_size = 0
    pending: dict = {}
    pending_bytes = 0
    shard_idx = 0
    written: list[tuple[str, int, int]] = []

    def flush(final: bool = False) -> None:
        nonlocal pending, pending_bytes, shard_idx
        if not pending:
            return
        shard_idx += 1
        temp_name = f"model-{shard_idx:05d}-of-PENDING.safetensors"
        out = src_dir / temp_name
        print(f"Writing shard {shard_idx} ({pending_bytes//1024**2} MiB, {len(pending)} tensors)", flush=True)
        save_file(pending, out, metadata={"format": "pt"})
        written.append((temp_name, pending_bytes, len(pending)))
        for k in pending:
            index_map[k] = temp_name
        pending = {}
        pending_bytes = 0

    with safe_open(backup, framework="pt") as f:
        keys = list(f.keys())
        print(f"Streaming {len(keys)} tensors...", flush=True)
        for i, k in enumerate(keys):
            t = f.get_tensor(k)
            nbytes = t.numel() * t.element_size()
            if pending_bytes + nbytes > max_shard_bytes and pending_bytes > 0:
                flush()
            pending[k] = t
            pending_bytes += nbytes
            total_size += nbytes
            if i % 200 == 0:
                print(f"  read {i}/{len(keys)} shard={shard_idx+1} cur_MB={pending_bytes//1024**2}", flush=True)
        flush(final=True)

    total = shard_idx
    rename_map: dict[str, str] = {}
    for old_name, _, _ in written:
        idx = int(old_name.split("-")[1])
        new_name = f"model-{idx:05d}-of-{total:05d}.safetensors"
        (src_dir / old_name).rename(src_dir / new_name)
        rename_map[old_name] = new_name
    index_map = {k: rename_map[v] for k, v in index_map.items()}

    index = {"metadata": {"total_size": total_size}, "weight_map": index_map}
    (src_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    print(f"Done. Total {total_size//1024**2} MiB across {total} shards.", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, default=Path("src/models/gemma4"))
    p.add_argument("--shard-gb", type=float, default=4.5)
    args = p.parse_args()
    reshard(args.dir, int(args.shard_gb * 1024**3))


if __name__ == "__main__":
    main()
