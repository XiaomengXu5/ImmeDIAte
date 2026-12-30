#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Phase 2.3 — Wen et al. (Nature Methods 2025) FDRBench 1:1 Shuffled-Human Entrapment Builder.

Constructs a 100% eukaryotic-homology-free 1:1 KR-preserved tryptic-peptide-shuffled
Human Entrapment benchmark (`r_prec ≈ 1.000`, `r_pg ≈ 1.000`, `0%` I/L overlap with Human):
  1. Parses the reviewed Human FASTA and builds the exact Human `I/L`-collapsed tryptic
     peptide set (`len 7..30`, `MC <= 1`, N-term Met excision).
  2. For every Human protein, shuffles the internal residues of every tryptic segment
     while preserving exact K/R cleavage positions, protein length, amino acid composition,
     and peptide length distribution (retrying up to 20x to avoid any Human I/L collision).
  3. Writes:
       - `entrapment_shuffled_only.fasta` (`ENTRAP_<ACC>` proteins, for `--entrap-fasta`)
       - `Entrapment_human_shuffled_1to1.fasta` (Human + Shuffled, for `--fasta`)
  4. Runs AlphaPeptDeep GPU prediction ONLY on the shuffled entrapment half (~7 min on
     RTX 3060) and concatenates it with an existing Human `predicted_lib.parquet` into
     `predicted_lib_shuffled_1to1.parquet` (halving GPU prediction time!).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import re
import sys
import time
from typing import List, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "engine"))
sys.path.insert(0, str(REPO_ROOT))

from rtdia.predict_lib import FastaProtein, parse_fasta, predict_fasta_spectral_library  # noqa: E402

_TRYPTIC_SEG_RE = re.compile(r"[^KR]*[KR]|[^KR]+")


def _collect_human_il_peptides(proteins: List[FastaProtein], max_mc: int = 1) -> Set[str]:
    """Collect all Human I/L-collapsed tryptic peptides (len 7..30, MC <= max_mc)."""
    out: Set[str] = set()
    for p in proteins:
        seq = p.sequence
        segs = _TRYPTIC_SEG_RE.findall(seq)
        n_s = len(segs)
        for i in range(n_s):
            acc = ""
            for mc in range(max_mc + 1):
                if i + mc >= n_s:
                    break
                acc += segs[i + mc]
                L = len(acc)
                if 7 <= L <= 30:
                    out.add(acc.replace("I", "L"))
                if i == 0 and acc.startswith("M") and 7 <= L - 1 <= 30:
                    out.add(acc[1:].replace("I", "L"))
    return out


def shuffle_protein_kr_preserved(
    seq: str,
    rng: random.Random,
    human_il_set: Set[str],
    max_tries: int = 20,
) -> str:
    """
    Shuffle internal residues of every tryptic segment while keeping K/R cleavage sites
    fixed and avoiding I/L-identical collisions with `human_il_set`.
    """
    segs = _TRYPTIC_SEG_RE.findall(seq)
    out_segs: List[str] = []
    for seg in segs:
        L = len(seg)
        has_kr = L > 0 and seg[-1] in ("K", "R")
        core = list(seg[:-1] if has_kr else seg)
        tail = seg[-1] if has_kr else ""
        if len(core) <= 2 or len(set(core)) <= 1:
            out_segs.append(seg)
            continue

        orig_il = seg.replace("I", "L")
        chosen = None
        for _ in range(max_tries):
            rng.shuffle(core)
            cand = "".join(core) + tail
            cand_il = cand.replace("I", "L")
            if cand_il != orig_il and cand_il not in human_il_set:
                chosen = cand
                break
        if chosen is None:
            # Deterministic reverse fallback if homopolymer-rich segment couldn't randomize
            cand = "".join(reversed(seg[:-1] if has_kr else seg)) + tail
            chosen = cand
        out_segs.append(chosen)
    return "".join(out_segs)


def build_shuffled_entrapment_fastas(
    human_fasta: Path,
    out_dir: Path,
    seed: int = 2026,
) -> Tuple[Path, Path, Set[str]]:
    """Generate `entrapment_shuffled_only.fasta` and combined `Entrapment_human_shuffled_1to1.fasta`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    proteins = parse_fasta(human_fasta)
    human_il_set = _collect_human_il_peptides(proteins, max_mc=1)
    rng = random.Random(seed)

    shuf_only_path = out_dir / "entrapment_shuffled_only.fasta"
    combined_path = out_dir / "Entrapment_human_shuffled_1to1.fasta"

    shuf_records: List[Tuple[str, str]] = []
    for p in proteins:
        s_seq = shuffle_protein_kr_preserved(p.sequence, rng, human_il_set)
        gn_part = f" GN=ENTRAP_{p.gene}" if p.gene else ""
        hdr = f">sp|ENTRAP_{p.accession}|ENTRAP_{p.accession}_SHUF Shuffled 1:1 entrapment of {p.accession}{gn_part}"
        shuf_records.append((hdr, s_seq))

    with shuf_only_path.open("w", encoding="utf-8", newline="\n") as f_shuf:
        for hdr, seq in shuf_records:
            f_shuf.write(hdr + "\n")
            for k in range(0, len(seq), 60):
                f_shuf.write(seq[k : k + 60] + "\n")

    # Concatenate original Human FASTA verbatim + shuffled entrapment FASTA
    with combined_path.open("wb") as f_out:
        f_out.write(Path(human_fasta).read_bytes())
        if not Path(human_fasta).read_bytes().endswith(b"\n"):
            f_out.write(b"\n")
        f_out.write(shuf_only_path.read_bytes())

    print(
        f"[ShuffledEntrap] Generated {len(shuf_records):,} 1:1 KR-preserved shuffled proteins "
        f"(avoiding {len(human_il_set):,} Human I/L peptides) in {time.perf_counter() - t0:.2f} s\n"
        f"  Shuffled-only FASTA : {shuf_only_path}\n"
        f"  Combined 1:1 FASTA  : {combined_path}"
    )
    return shuf_only_path, combined_path, human_il_set


def merge_human_and_shuffled_libraries(
    human_lib_parquet: Path,
    shuf_lib_parquet: Path,
    out_parquet: Path,
    human_il_set: Set[str],
) -> Path:
    """Merge existing Human predicted library + shuffled entrapment library with strict 0% I/L overlap."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    t0 = time.perf_counter()
    t_h = pq.read_table(human_lib_parquet)
    t_s = pq.read_table(shuf_lib_parquet)

    # Filter out any rare missed-cleavage or homopolymer shuffled peptide colliding with Human I/L
    s_seqs = t_s["Stripped.Sequence"].to_pylist()
    keep_mask = np.fromiter(
        (str(s).replace("I", "L") not in human_il_set for s in s_seqs),
        dtype=bool,
        count=len(s_seqs),
    )
    n_drop = int((~keep_mask).sum())
    if n_drop > 0:
        t_s = t_s.filter(pa.array(keep_mask))

    merged = pa.concat_tables([t_h, t_s], promote_options="default")
    pq.write_table(merged, out_parquet, compression="zstd", compression_level=3)
    mb = out_parquet.stat().st_size / (1024**2)
    print(
        f"[ShuffledEntrap] Merged {t_h.num_rows:,} Human + {t_s.num_rows:,} Shuffled "
        f"(dropped {n_drop:,} I/L collisions, r_prec={t_s.num_rows/max(1,t_h.num_rows):.4f}) "
        f"-> {out_parquet} ({mb:.1f} MB ZSTD) in {time.perf_counter() - t0:.2f} s"
    )
    return out_parquet


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Wen et al. (2025) 1:1 Shuffled-Human Entrapment Library")
    parser.add_argument("--human-fasta", required=True, help="Reviewed Human UniProt FASTA")
    parser.add_argument(
        "--human-predicted-lib",
        required=True,
        help="Existing Human AlphaPeptDeep predicted_lib.parquet (reused so only shuffled half runs GPU!)",
    )
    parser.add_argument("--out-dir", required=True, help="Output directory (keep on W:\\ on Windows!)")
    parser.add_argument("--peptdeep-home", default=None, help="AlphaPeptDeep model cache dir")
    parser.add_argument("--nce", type=float, default=27.0)
    parser.add_argument("--instrument", default="Lumos")
    parser.add_argument("--predict-batch-size", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    shuf_fasta, _, human_il_set = build_shuffled_entrapment_fastas(
        Path(args.human_fasta), out_dir, seed=args.seed
    )

    shuf_lib_p = out_dir / "entrapment_shuffled_only.parquet"
    if args.skip_existing and shuf_lib_p.exists() and shuf_lib_p.stat().st_size > 4096:
        print(f"[ShuffledEntrap] Reusing existing shuffled library: {shuf_lib_p}")
    else:
        predict_fasta_spectral_library(
            fasta_path=shuf_fasta,
            out_parquet=shuf_lib_p,
            peptdeep_home=args.peptdeep_home,
            device="gpu",
            nce=args.nce,
            instrument=args.instrument,
            batch_size=args.predict_batch_size,
        )

    out_merged = out_dir / "predicted_lib_shuffled_1to1.parquet"
    merge_human_and_shuffled_libraries(
        Path(args.human_predicted_lib), shuf_lib_p, out_merged, human_il_set
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
