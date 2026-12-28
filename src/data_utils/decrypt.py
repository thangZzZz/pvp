import argparse
import gzip
from pathlib import Path

from cryptography.fernet import Fernet

KEY = b"eOVP7_nQ6YuVmk3yn6oU6BJQzFkd6C_sZ9tmdXcaHCc="


def decrypt_file(blob):
    compressed = Fernet(KEY).decrypt(blob.encode())
    packed = gzip.decompress(compressed)
    path, content = packed.split(b"\0", maxsplit=1)
    return path.decode(), content


def check_path_is_safe(path, out_dir):
    out_dir = Path(out_dir).resolve()
    target = (out_dir / path).resolve()
    if not target.is_relative_to(out_dir):
        raise ValueError(f"Unsafe path in dataset: {path}")


def decrypt_dataset(rows, out_dir="."):
    file_count = 0

    for row in rows:
        path, content = decrypt_file(row["blob"])
        check_path_is_safe(path, out_dir)

        target = Path(out_dir) / path
        if target.exists():
            raise FileExistsError(f"Will not overwrite existing file: {target}")

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        file_count += 1

    return file_count


def main():
    from datasets import load_dataset

    parser = argparse.ArgumentParser(description="Decrypt the dataset.")
    parser.add_argument(
        "dataset", help="Hugging Face dataset name, or a local encrypted folder"
    )
    parser.add_argument(
        "--out", default=".", help="folder to write into (default: current folder)"
    )
    args = parser.parse_args()

    rows = load_dataset(args.dataset, split="train")
    file_count = decrypt_dataset(rows, args.out)
    print(f"Restored {file_count} files into {args.out}")


if __name__ == "__main__":
    main()
