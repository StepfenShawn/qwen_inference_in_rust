#!/usr/bin/env python3
"""
gguf_stats.py — Nicely summarize GGUF quantization types and tokenizer metadata.

Install:
    pip install gguf rich

Usage:
    python scripts/gguf_stats.py model.gguf
"""

import argparse
import sys
from collections import defaultdict
from math import prod
from pathlib import Path

from gguf import GGUFReader
from rich import box
from rich.console import Console
from rich.table import Table

console = Console()


def human_bytes(n) -> str:
    """Convert a byte count to a human-readable string."""
    if n is None:
        return "N/A"

    size = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.2f} {unit}"
        size /= 1024

    return f"{size:.2f} TiB"


def get_kv(reader: GGUFReader, key: str, default=None):
    """Safely read a GGUF metadata key."""
    field = reader.fields.get(key)
    if field is None:
        return default

    try:
        return field.contents()
    except Exception:
        return default


def kv_len(reader: GGUFReader, key: str):
    """Get the length of an array-valued GGUF metadata key."""
    field = reader.fields.get(key)
    if field is None:
        return None

    # Prefer field.data because it is usually already an array-like object.
    data = getattr(field, "data", None)
    if data is not None:
        try:
            return len(data)
        except TypeError:
            pass

    try:
        return len(field.contents())
    except TypeError:
        return None


def collect_quant_stats(reader: GGUFReader):
    """Aggregate tensor statistics by quantization type."""
    stats = defaultdict(
        lambda: {
            "tensors": 0,
            "elements": 0,
            "bytes": 0,
        }
    )

    for tensor in reader.tensors:
        tensor_type = getattr(tensor, "tensor_type", None)
        qtype = getattr(tensor_type, "name", None) or str(tensor_type or "UNKNOWN")

        n_elements = getattr(tensor, "n_elements", None)
        if n_elements is None:
            shape = getattr(tensor, "shape", None)
            n_elements = prod(shape) if shape is not None else 0

        n_bytes = getattr(tensor, "n_bytes", 0) or 0

        stats[qtype]["tensors"] += 1
        stats[qtype]["elements"] += int(n_elements)
        stats[qtype]["bytes"] += int(n_bytes)

    return stats


def print_overview(reader: GGUFReader, path: Path) -> None:
    """Print basic file/model information."""
    arch = get_kv(reader, "general.architecture")
    context_length = None

    if arch:
        context_length = get_kv(reader, f"{arch}.context_length")

    if context_length is None:
        context_length = get_kv(reader, "general.context_length")

    table = Table(
        title="📄 GGUF Overview",
        box=box.SIMPLE_HEAVY,
        header_style="bold yellow",
        title_style="bold magenta",
    )
    table.add_column("Property", style="bold")
    table.add_column("Value")

    table.add_row("File", str(path))
    table.add_row("File size", human_bytes(path.stat().st_size))
    table.add_row("GGUF version", str(getattr(reader, "version", "N/A")))
    table.add_row("Architecture", str(arch) if arch is not None else "N/A")
    table.add_row("Model name", str(get_kv(reader, "general.name", "N/A")))
    table.add_row(
        "Context length", str(context_length) if context_length is not None else "N/A"
    )
    table.add_row("File type", str(get_kv(reader, "general.file_type", "N/A")))
    table.add_row("Tensors", f"{len(reader.tensors):,}")
    table.add_row("Metadata keys", f"{len(reader.fields):,}")

    console.print(table)


def print_quant_table(stats) -> None:
    """Print quantization type statistics."""
    table = Table(
        title="📊 Quantization Type Statistics",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold cyan",
        title_style="bold magenta",
    )

    table.add_column("Quantization type", style="bold")
    table.add_column("Tensors", justify="right")
    table.add_column("Elements", justify="right")
    table.add_column("Bytes", justify="right")
    table.add_column("Bits / weight", justify="right")

    total_tensors = 0
    total_elements = 0
    total_bytes = 0

    for qtype, s in sorted(
        stats.items(),
        key=lambda item: (-item[1]["elements"], item[0]),
    ):
        elements = s["elements"]
        n_bytes = s["bytes"]

        bits_per_weight = n_bytes * 8 / elements if elements > 0 else None

        table.add_row(
            qtype,
            f"{s['tensors']:,}",
            f"{elements:,}",
            human_bytes(n_bytes),
            f"{bits_per_weight:.3f}" if bits_per_weight is not None else "N/A",
        )

        total_tensors += s["tensors"]
        total_elements += elements
        total_bytes += n_bytes

    total_bpw = total_bytes * 8 / total_elements if total_elements > 0 else None

    table.add_row(
        "[bold]Total[/bold]",
        f"[bold]{total_tensors:,}[/bold]",
        f"[bold]{total_elements:,}[/bold]",
        f"[bold]{human_bytes(total_bytes)}[/bold]",
        f"[bold]{total_bpw:.3f}[/bold]"
        if total_bpw is not None
        else "[bold]N/A[/bold]",
        style="bold",
    )

    console.print(table)


def print_tokenizer_table(reader: GGUFReader) -> None:
    """Print tokenizer metadata."""
    table = Table(
        title="🧠 Tokenizer Information",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold green",
        title_style="bold magenta",
    )

    table.add_column("Property", style="bold")
    table.add_column("Value", overflow="fold")

    model = get_kv(reader, "tokenizer.ggml.model")
    vocab_size = kv_len(reader, "tokenizer.ggml.tokens")
    token_type_count = kv_len(reader, "tokenizer.ggml.token_type")
    merges_count = kv_len(reader, "tokenizer.ggml.merges")
    scores_count = kv_len(reader, "tokenizer.ggml.scores")

    chat_template = get_kv(reader, "tokenizer.chat_template")
    bos = get_kv(reader, "tokenizer.ggml.bos_token_id")
    eos = get_kv(reader, "tokenizer.ggml.eos_token_id")
    unk = get_kv(reader, "tokenizer.ggml.unknown_token_id")
    pad = get_kv(reader, "tokenizer.ggml.padding_token_id")
    add_bos = get_kv(reader, "tokenizer.ggml.add_bos_token")
    add_eos = get_kv(reader, "tokenizer.ggml.add_eos_token")
    pre = get_kv(reader, "tokenizer.ggml.pre")

    table.add_row("Tokenizer model", str(model) if model is not None else "N/A")
    table.add_row(
        "Vocabulary size", f"{vocab_size:,}" if vocab_size is not None else "N/A"
    )
    table.add_row(
        "Token type entries",
        f"{token_type_count:,}" if token_type_count is not None else "N/A",
    )
    table.add_row(
        "BPE merges",
        f"{merges_count:,}" if merges_count is not None else "N/A",
    )
    table.add_row(
        "Tokenizer scores",
        f"{scores_count:,}" if scores_count is not None else "N/A",
    )
    table.add_row(
        "Chat template",
        "✅ present" if chat_template is not None else "❌ missing",
    )
    table.add_row("BOS token ID", str(bos) if bos is not None else "N/A")
    table.add_row("EOS token ID", str(eos) if eos is not None else "N/A")
    table.add_row("Unknown token ID", str(unk) if unk is not None else "N/A")
    table.add_row("Padding token ID", str(pad) if pad is not None else "N/A")
    table.add_row("Add BOS token", str(add_bos) if add_bos is not None else "N/A")
    table.add_row("Add EOS token", str(add_eos) if add_eos is not None else "N/A")
    table.add_row("Tokenizer pre", str(pre) if pre is not None else "N/A")

    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Nicely summarize quantization types and tokenizer metadata in a GGUF file."
    )
    parser.add_argument("gguf_file", type=Path, help="Path to the GGUF file")
    args = parser.parse_args()

    if not args.gguf_file.exists():
        console.print(f"[red]File not found: {args.gguf_file}[/red]")
        sys.exit(1)

    try:
        reader = GGUFReader(str(args.gguf_file))
    except Exception as exc:
        console.print(f"[red]Failed to read GGUF file: {exc}[/red]")
        sys.exit(1)

    console.rule("[bold magenta]GGUF Statistics Report[/bold magenta]")

    print_overview(reader, args.gguf_file)
    console.print()

    quant_stats = collect_quant_stats(reader)
    if quant_stats:
        print_quant_table(quant_stats)
    else:
        console.print(
            "[yellow]No tensors found; cannot compute quantization statistics.[/yellow]"
        )

    console.print()
    print_tokenizer_table(reader)


if __name__ == "__main__":
    main()
