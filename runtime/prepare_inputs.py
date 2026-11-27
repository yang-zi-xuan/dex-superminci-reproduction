#!/usr/bin/env python3
"""核验并准备转笔复现所用的发布版源码与参考轨迹。"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
from urllib.request import Request, urlopen
import zipfile


HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / "audit" / "pen-catalog.json"
SOURCE_REMOTE = "https://github.com/CumulusAlpha/Dex-Supermimic.git"
SOURCE_TAG = "pretrained-wuji-v2"
SOURCE_COMMIT = "9d70d45501b82ddf0a2d715c05e1d2f3db271979"
SOURCE_TREE = "037d9ed352d7503680360f490efad7607d7b44b6"
UPSTREAM_PYTHON_SHA256 = "64da8fb76fc39458d4bc3cdcd04c7552d85d073d35b6aa5b3a5d09b756aec122"
COMMENT_PREFIX = b"# [coursework-zh] "
ASSET_URL = (
    "https://github.com/wuji-technology/wuji-mjlab/releases/download/"
    "v2026.10.22/wuji-mjlab-v2026.10.22-assets.zip"
)
ASSET_SHA256 = "3a2cc3362a2aec1df6db8ec1b4007174d2ccbf7595c968e33e2b542548d53654"
GROUP = "03_continuous_multi_axis"
ARCHIVE_GROUP = PurePosixPath("wuji-mjlab-v2026.10.22-assets/pen_spin/data/rawdata/clips") / GROUP


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def upstream_bytes(data: bytes) -> bytes:
    return b"".join(
        line for line in data.replace(b"\r\n", b"\n").splitlines(keepends=True)
        if not line.lstrip().startswith(COMMENT_PREFIX)
    )


def verify_source(root: Path) -> None:
    package = root / "src" / "dex_supermimic"
    accumulator = hashlib.sha256()
    for path in sorted(package.rglob("*.py"), key=lambda p: p.relative_to(package).parts):
        accumulator.update(path.relative_to(package).as_posix().encode() + b"\0")
        accumulator.update(hashlib.sha256(upstream_bytes(path.read_bytes())).digest())
    if accumulator.hexdigest() != UPSTREAM_PYTHON_SHA256:
        raise ValueError(f"转笔发布版 Python 源码指纹不匹配：{root}")


def annotate(source: Path) -> None:
    manifest = json.loads((HERE / "pen-comments.json").read_text(encoding="utf-8"))
    for name, change in manifest.items():
        path = source / name
        data = path.read_bytes().replace(b"\r\n", b"\n")
        original = upstream_bytes(data)
        if sha256(original) != change["sha256"]:
            raise ValueError(f"无法在不同的源码版本上插入注释：{name}")
        lines = original.splitlines(keepends=True)
        for insertion in reversed(change["insertions"]):
            before = insertion["before_line"] - 1
            lines[before:before] = [
                (line + "\n").encode("utf-8") for line in insertion["comments"]
            ]
        annotated = b"".join(lines)
        if (
            upstream_bytes(annotated) != original
            or ast.dump(ast.parse(annotated)) != ast.dump(ast.parse(original))
        ):
            raise ValueError(f"注释改变了 Python 源码内容或语义：{name}")
        if data != annotated:
            # 与目标文件同目录写入，进程中止时可以重试而不破坏现有源码。
            with tempfile.TemporaryDirectory(dir=path.parent, prefix=".note-") as temp:
                staged = Path(temp) / path.name
                staged.write_bytes(annotated)
                shutil.copymode(path, staged)
                os.replace(staged, path)


def prepare_source(destination: Path) -> None:
    target = destination / "source" / SOURCE_COMMIT[:8]
    if target.exists():
        verify_source(target)
        annotate(target)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".pen-source-") as folder:
        temp = Path(folder)
        checkout, archive, stage = temp / "git", temp / "snapshot.zip", temp / "source"
        subprocess.run(
            ["git", "clone", "--quiet", "--no-checkout", "--depth", "1",
             "--branch", SOURCE_TAG, SOURCE_REMOTE, str(checkout)],
            check=True,
        )
        commit_and_tree = subprocess.check_output(
            ["git", "-C", str(checkout), "show", "-s", "--format=%H %T", "HEAD"],
            text=True,
        ).split()
        if commit_and_tree != [SOURCE_COMMIT, SOURCE_TREE]:
            raise ValueError(f"上游标签提交或源码树不匹配：{commit_and_tree}")
        subprocess.run(
            ["git", "-C", str(checkout), "archive", f"--output={archive}",
             "--format=zip", SOURCE_COMMIT],
            check=True,
        )
        with zipfile.ZipFile(archive) as snapshot:
            snapshot.extractall(stage)
        verify_source(stage)
        annotate(stage)
        try:
            stage.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            verify_source(target)
            annotate(target)


def clip_index(data: bytes) -> dict[str, str]:
    catalog = json.loads(AUDIT.read_text(encoding="utf-8"))
    if sha256(data) != catalog["index_sha256"]:
        raise ValueError("转笔轨迹索引 SHA-256 不匹配")
    index = json.loads(data)
    if index["group_id"] != GROUP or index["clip_count"] != catalog["num_trajectories"]:
        raise ValueError("转笔轨迹分组或片段数不匹配")
    checksums = {item["file"]: item["sha256"] for item in index["clips"]}
    expected_names = {f"clip_{number:03}.npz" for number in range(1, catalog["num_trajectories"] + 1)}
    if checksums.keys() != expected_names:
        raise ValueError("转笔轨迹清单文件名不匹配")
    return checksums


def verify_clips(target: Path) -> None:
    for name, expected in clip_index((target / "index.json").read_bytes()).items():
        if file_sha256(target / name) != expected:
            raise ValueError(f"转笔轨迹 SHA-256 不匹配：{target / name}")


def extract_clips(archive: Path, stage: Path) -> None:
    with zipfile.ZipFile(archive) as assets:
        selected = {}
        for member in assets.infolist():
            path = PurePosixPath(member.filename)
            if not member.is_dir() and path.parent == ARCHIVE_GROUP:
                if path.name in selected:
                    raise ValueError(f"发布压缩包重复包含 {GROUP}/{path.name}")
                selected[path.name] = member
        index = assets.read(selected["index.json"])
        checksums = clip_index(index)
        for name, expected in checksums.items():
            data = assets.read(selected[name])
            if sha256(data) != expected:
                raise ValueError(f"发布压缩包中的转笔轨迹 SHA-256 不匹配：{name}")
            (stage / name).write_bytes(data)
        (stage / "index.json").write_bytes(index)


def prepare_clips(clips_root: Path) -> None:
    target = clips_root / GROUP
    if target.exists():
        verify_clips(target)
        return
    clips_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=clips_root, prefix=".pen-assets-") as folder:
        temp = Path(folder)
        archive, stage = temp / "assets.zip", temp / GROUP
        stage.mkdir()
        request = Request(ASSET_URL, headers={"User-Agent": "dex-supermimic-coursework"})
        print("下载 Wuji 官方动作资产包（约 235 MiB），仅保留复现使用的九段轨迹。", flush=True)
        with urlopen(request, timeout=90) as download, archive.open("wb") as file:
            shutil.copyfileobj(download, file, length=1024 * 1024)
        if file_sha256(archive) != ASSET_SHA256:
            raise ValueError("Wuji 官方动作资产包 SHA-256 不匹配")
        extract_clips(archive, stage)
        try:
            stage.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            verify_clips(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True, type=Path, help="复现数据目录")
    parser.add_argument("--clips", type=Path, help="轨迹目录，默认为目标目录的 assets/clips")
    args = parser.parse_args()
    clips_root = args.clips or args.destination / "assets" / "clips"
    prepare_source(args.destination)
    prepare_clips(clips_root)
    print(f"转笔源码与参考轨迹已核验：{args.destination} | {clips_root}")


if __name__ == "__main__":
    main()
