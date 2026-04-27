from pathlib import Path


SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}


def load_documents(data_dir: str | Path) -> list[tuple[str, str]]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"资料目录不存在: {root}")

    documents: list[tuple[str, str]] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            text = load_document(path)
            if text.strip():
                documents.append((str(path.relative_to(root)), text))
    return documents


def load_document(path: str | Path) -> str:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return _read_text_file(file_path)
    if suffix == ".pdf":
        return _read_pdf(file_path)
    raise ValueError(f"不支持的文件类型: {suffix}")


def _read_text_file(path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gbk"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("读取 PDF 需要安装 pypdf：pip install pypdf") from exc

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)

