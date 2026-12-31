"""
Fast multi-core lossless PNG dataset packer for XDNA-TSR-1.5x (720p -> 1080p) on KonradPC.

Downloads and packs into sequential os.pread-friendly .bin + .idx.npy blobs (100% lossless PNG,
zero JPEG ringing artifacts in SR ground truth!):
  1. snah/REDS (train_sharp.zip + val_sharp.zip):
       -> reds_train.bin / .idx.npy  (~11,500 lossless 4-frame 576x324 real 120fps video clips)
       -> reds_val.bin   / .idx.npy  (150 unseen lossless 4-frame 576x324 val clips)
  2. ericphann/video-game-super-resolution (training-hr + validation-hr) + KnighTec/game-screenshots:
       -> games_train.bin / .idx.npy (~5,500 crisp 648x372 PC video game crops for 4-frame sub-pixel pan)
       -> games_val.bin   / .idx.npy (200 unseen lossless 648x372 PC game val crops)
  3. danjacobellis/LSDIR (first 24 shards, ~10.5K ultra-sharp 2K images):
       -> lsdir_train.bin / .idx.npy (~14,000 sharp 648x372 high-detail crops)
"""

import argparse
import glob
import io
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download

CLIP_W, CLIP_H = 576, 324      # 1.5x of 384x216 (192x108 S2D(2), exact 16:9)
STILL_W, STILL_H = 648, 372    # +72x48 pan/zoom margin around 576x324
PNG_PARAMS = [int(cv2.IMWRITE_PNG_COMPRESSION), 1]


def _encode_png(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr, PNG_PARAMS)
    if not ok:
        raise RuntimeError("cv2.imencode png failed")
    return buf.tobytes()


def _laplacian_score(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def _sample_rich_crops(bgr: np.ndarray, cw: int, ch: int, n_crops: int, rng: np.random.Generator, min_var: float = 45.0):
    H, W = bgr.shape[:2]
    if W < cw or H < ch:
        return []
    crops = []
    # Try 3x candidates and pick sharpest ones so we skip flat sky/black screens
    cand = []
    max_try = max(n_crops * 3, 6)
    for _ in range(max_try):
        x0 = int(rng.integers(0, W - cw + 1))
        y0 = int(rng.integers(0, H - ch + 1))
        patch = bgr[y0 : y0 + ch, x0 : x0 + cw]
        sc = _laplacian_score(patch)
        cand.append((sc, x0, y0, patch))
    cand.sort(key=lambda t: t[0], reverse=True)
    used = []
    for sc, x0, y0, patch in cand:
        if sc < min_var and len(crops) > 0:
            continue
        # Ensure crops aren't almost identical
        if any(abs(x0 - ux) < cw // 3 and abs(y0 - uy) < ch // 3 for ux, uy in used):
            continue
        used.append((x0, y0))
        crops.append(patch)
        if len(crops) >= n_crops:
            break
    return crops


# =============================================================================
# 1. REDS Lossless 120fps Video Sequences
# =============================================================================
def _pack_reds_video_worker(args):
    zip_path, seq_name, frame_names, is_val = args
    rng = np.random.default_rng(abs(hash(seq_name)) % (2**31 - 1))
    out_clips = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        n_frames = len(frame_names)
        if is_val:
            # 5 deterministic well-spaced 4-frame clips per unseen val video -> 150 clips total
            starts = [5, 25, 45, 65, 85]
            crop_pos = [(0, 0), (704, 0), (352, 198), (0, 396), (704, 396)]
            for idx_s, st in enumerate(starts):
                if st + 4 > n_frames:
                    continue
                x0, y0 = crop_pos[idx_s % len(crop_pos)]
                frames_png = []
                for k in range(4):
                    raw = zf.read(frame_names[st + k])
                    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        frames_png = []
                        break
                    H, W = img.shape[:2]
                    cx = min(x0, W - CLIP_W)
                    cy = min(y0, H - CLIP_H)
                    frames_png.append(_encode_png(img[cy : cy + CLIP_H, cx : cx + CLIP_W]))
                if len(frames_png) == 4:
                    out_clips.append(tuple(frames_png))
        else:
            # Extract ~48 diverse 4-frame clips per 100-frame train video (~11,500 clips total)
            # Mix stride=1 (normal 60/120fps motion) and stride=2 (faster camera pan)
            starts = list(range(0, n_frames - 4, 4))  # 24 temporal windows
            for st in starts:
                step = 2 if (st + 6 < n_frames and rng.random() < 0.30) else 1
                imgs = []
                for k in range(4):
                    raw = zf.read(frame_names[st + k * step])
                    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        imgs = []
                        break
                    imgs.append(img)
                if len(imgs) != 4:
                    continue
                H, W = imgs[0].shape[:2]
                # Pick 2 sharp spatial crops per temporal window
                cands = []
                for _ in range(5):
                    x0 = int(rng.integers(0, W - CLIP_W + 1))
                    y0 = int(rng.integers(0, H - CLIP_H + 1))
                    sc = _laplacian_score(imgs[1][y0 : y0 + CLIP_H, x0 : x0 + CLIP_W])
                    cands.append((sc, x0, y0))
                cands.sort(reverse=True)
                picked = []
                for sc, x0, y0 in cands:
                    if any(abs(x0 - px) < 180 and abs(y0 - py) < 120 for px, py in picked):
                        continue
                    picked.append((x0, y0))
                    clip = tuple(_encode_png(im[y0 : y0 + CLIP_H, x0 : x0 + CLIP_W]) for im in imgs)
                    out_clips.append(clip)
                    if len(picked) >= 2:
                        break
    return out_clips


def pack_reds(raw_dir: str, out_dir: str, workers: int = 12):
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    for split, fname in [("val", "val_sharp.zip"), ("train", "train_sharp.zip")]:
        bin_path = os.path.join(out_dir, f"reds_{split}.bin")
        idx_path = os.path.join(out_dir, f"reds_{split}.idx.npy")
        if os.path.exists(bin_path) and os.path.exists(idx_path):
            print(f"[pack] reds_{split} already packed, skipping.", flush=True)
            continue

        zpath = os.path.join(raw_dir, fname)
        if not os.path.exists(zpath):
            t0 = time.time()
            print(f"[pack] Downloading snah/REDS {fname}...", flush=True)
            zpath = hf_hub_download(
                repo_id="snah/REDS",
                repo_type="dataset",
                filename=fname,
                local_dir=raw_dir,
            )
            print(f"[pack] Downloaded {fname} in {time.time()-t0:.1f}s", flush=True)

        with zipfile.ZipFile(zpath, "r") as zf:
            seqs = {}
            for name in zf.namelist():
                if not name.endswith(".png"):
                    continue
                parts = name.split("/")
                if len(parts) < 2:
                    continue
                seq_key = "/".join(parts[:-1])
                seqs.setdefault(seq_key, []).append(name)
            for k in seqs:
                seqs[k].sort()

        tasks = [(zpath, k, v, split == "val") for k, v in sorted(seqs.items())]
        t0 = time.time()
        offsets = []
        cur = 0
        with open(bin_path + ".tmp", "wb") as bf, ProcessPoolExecutor(max_workers=workers) as ex:
            for i, clips in enumerate(ex.map(_pack_reds_video_worker, tasks)):
                for clip in clips:
                    row = []
                    for pb in clip:
                        bf.write(pb)
                        row.append((cur, len(pb)))
                        cur += len(pb)
                    offsets.append(row)
                if (i + 1) % 30 == 0 or i + 1 == len(tasks):
                    print(
                        f"[pack] reds_{split}: {i+1}/{len(tasks)} seqs -> {len(offsets):,} 4-frame clips "
                        f"({cur/1e9:.2f} GB) in {time.time()-t0:.1f}s",
                        flush=True,
                    )
        os.replace(bin_path + ".tmp", bin_path)
        np.save(idx_path, np.array(offsets, dtype=np.uint64))
        print(f"[pack] Saved {bin_path}: {len(offsets):,} clips", flush=True)
        # Clean up huge raw zip once packed!
        try:
            os.remove(zpath)
            print(f"[pack] Removed raw {zpath}", flush=True)
        except OSError:
            pass


# =============================================================================
# 2. Lossless PC Video Game Renders + Game Screenshots
# =============================================================================
def _process_game_img_file(args):
    fpath, n_crops, is_val = args
    rng = np.random.default_rng(abs(hash(fpath)) % (2**31 - 1))
    img = cv2.imread(fpath, cv2.IMREAD_COLOR)
    if img is None:
        return []
    H, W = img.shape[:2]
    # If ultra-high-res (>2K), downscale cleanly by AREA to ~1080p-1440p scale so pixel sharpness matches 1080p games
    if W > 2560:
        scale = 1920.0 / W
        img = cv2.resize(img, (1920, int(round(H * scale))), interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]
    if W < STILL_W or H < STILL_H:
        return []
    if is_val:
        cx = (W - STILL_W) // 2
        cy = (H - STILL_H) // 2
        return [_encode_png(img[cy : cy + STILL_H, cx : cx + STILL_W])]
    patches = _sample_rich_crops(img, STILL_W, STILL_H, n_crops, rng, min_var=35.0)
    return [_encode_png(p) for p in patches]


def _download_one_hf_file(args):
    repo_id, rel_path, dst_path = args
    if os.path.exists(dst_path) and os.path.getsize(dst_path) > 10000:
        return dst_path
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    import urllib.request
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{rel_path}"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ally-sr-trainer/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            tmp = dst_path + ".tmp"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dst_path)
            return dst_path
        except Exception:
            time.sleep(1.0 + attempt * 1.5)
    return None


def _pack_game_parquet(parquet_path: str, max_crops: int = 3500):
    rng = np.random.default_rng(777)
    table = pq.read_table(parquet_path, columns=["image"])
    imgs = table["image"].to_pylist()
    out = []
    for item in imgs:
        raw = item["bytes"] if isinstance(item, dict) else item
        if not raw:
            continue
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        H, W = bgr.shape[:2]
        if W < STILL_W or H < STILL_H:
            continue
        patches = _sample_rich_crops(bgr, STILL_W, STILL_H, 1, rng, min_var=40.0)
        for p in patches:
            out.append(_encode_png(p))
        if len(out) >= max_crops:
            break
    return out


def pack_games(raw_dir: str, out_dir: str, workers: int = 12):
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    tr_bin = os.path.join(out_dir, "games_train.bin")
    tr_idx = os.path.join(out_dir, "games_train.idx.npy")
    va_bin = os.path.join(out_dir, "games_val.bin")
    va_idx = os.path.join(out_dir, "games_val.idx.npy")
    if all(os.path.exists(p) for p in (tr_bin, tr_idx, va_bin, va_idx)):
        print("[pack] games_train/val already packed, skipping.", flush=True)
        return

    vgsr_dir = os.path.join(raw_dir, "vgsr")
    t0 = time.time()
    # Direct bounded subset (500 lossless train PNGs + 120 unseen val PNGs) avoids 12K-file HF rate limits!
    tr_rels = [f"training-hr/{i:05d}.png" for i in range(0, 1000, 2)]       # 500 lossless PC game PNGs
    va_rels = [f"validation-hr/{10000 + i:05d}.png" for i in range(0, 600, 5)]  # 120 unseen lossless PC game PNGs
    print(f"[pack] Downloading {len(tr_rels)} train + {len(va_rels)} val lossless PNGs from ericphann/video-game-super-resolution...", flush=True)
    dl_tasks = [
        ("ericphann/video-game-super-resolution", rel, os.path.join(vgsr_dir, rel))
        for rel in (va_rels + tr_rels)
    ]
    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_download_one_hf_file, dl_tasks):
            if res:
                done += 1
            if done % 100 == 0 and done > 0:
                print(f"[pack] VGSR downloaded {done}/{len(dl_tasks)} PNGs in {time.time()-t0:.1f}s", flush=True)
    print(f"[pack] Downloaded {done}/{len(dl_tasks)} VGSR PNGs in {time.time()-t0:.1f}s", flush=True)

    # Also grab single-file 99MB game_screenshots_11k parquet for extra PC game variety (1 HTTP request!)
    gs_pq = None
    try:
        gs_pq = hf_hub_download(
            repo_id="badigadiii/game_screenshots_11k",
            repo_type="dataset",
            filename="data/train-00000-of-00001.parquet",
            local_dir=os.path.join(raw_dir, "gs11k"),
        )
        print(f"[pack] Downloaded game_screenshots_11k parquet: {gs_pq}", flush=True)
    except Exception as e:
        print(f"[pack] Optional game_screenshots_11k skipped: {e}", flush=True)

    tr_files = sorted(glob.glob(os.path.join(vgsr_dir, "training-hr", "*.png")))
    va_files = sorted(glob.glob(os.path.join(vgsr_dir, "validation-hr", "*.png")))

    # Pack validation (unseen lossless PC game frames)
    va_tasks = [(p, 1, True) for p in va_files]
    offsets = []
    cur = 0
    with open(va_bin + ".tmp", "wb") as bf, ProcessPoolExecutor(max_workers=workers) as ex:
        for blobs in ex.map(_process_game_img_file, va_tasks):
            for pb in blobs:
                bf.write(pb)
                offsets.append((cur, len(pb)))
                cur += len(pb)
    os.replace(va_bin + ".tmp", va_bin)
    np.save(va_idx, np.array(offsets, dtype=np.uint64))
    print(f"[pack] Saved {va_bin}: {len(offsets):,} unseen game crops ({cur/1e6:.1f} MB)", flush=True)

    # Pack training (6 rich crops per lossless VGSR PNG + high-res game screenshots parquet)
    tr_tasks = [(p, 6, False) for p in tr_files]
    offsets = []
    cur = 0
    t0 = time.time()
    with open(tr_bin + ".tmp", "wb") as bf, ProcessPoolExecutor(max_workers=workers) as ex:
        for i, blobs in enumerate(ex.map(_process_game_img_file, tr_tasks)):
            for pb in blobs:
                bf.write(pb)
                offsets.append((cur, len(pb)))
                cur += len(pb)
            if (i + 1) % 100 == 0 or i + 1 == len(tr_tasks):
                print(
                    f"[pack] games_train (VGSR): {i+1}/{len(tr_tasks)} imgs -> {len(offsets):,} crops "
                    f"({cur/1e9:.2f} GB) in {time.time()-t0:.1f}s",
                    flush=True,
                )
        if gs_pq and os.path.exists(gs_pq):
            extra_blobs = _pack_game_parquet(gs_pq, max_crops=3000)
            for pb in extra_blobs:
                bf.write(pb)
                offsets.append((cur, len(pb)))
                cur += len(pb)
            print(f"[pack] games_train (+gs11k): total {len(offsets):,} crops ({cur/1e9:.2f} GB)", flush=True)
    os.replace(tr_bin + ".tmp", tr_bin)
    np.save(tr_idx, np.array(offsets, dtype=np.uint64))
    print(f"[pack] Saved {tr_bin}: {len(offsets):,} crops", flush=True)

    import shutil
    shutil.rmtree(vgsr_dir, ignore_errors=True)
    shutil.rmtree(os.path.join(raw_dir, "gs11k"), ignore_errors=True)


# =============================================================================
# 3. LSDIR Ultra-Sharp 2K Detail (subset of shards for crisp natural/edge textures)
# =============================================================================
def _process_lsdir_parquet(parquet_path: str):
    rng = np.random.default_rng(abs(hash(parquet_path)) % (2**31 - 1))
    table = pq.read_table(parquet_path, columns=["image"])
    imgs = table["image"].to_pylist()
    out = []
    for item in imgs:
        raw = item["bytes"] if isinstance(item, dict) else item
        if not raw:
            continue
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        patches = _sample_rich_crops(bgr, STILL_W, STILL_H, 1, rng, min_var=80.0)
        for p in patches:
            out.append(_encode_png(p))
    return out


def pack_lsdir(raw_dir: str, out_dir: str, n_shards: int = 24, workers: int = 10):
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    bin_path = os.path.join(out_dir, "lsdir_train.bin")
    idx_path = os.path.join(out_dir, "lsdir_train.idx.npy")
    if os.path.exists(bin_path) and os.path.exists(idx_path):
        print("[pack] lsdir_train already packed, skipping.", flush=True)
        return

    ls_dir = os.path.join(raw_dir, "lsdir")
    patterns = [f"data/train-{i:05d}-of-00195.parquet" for i in range(n_shards)]
    t0 = time.time()
    print(f"[pack] Downloading {n_shards} shards of danjacobellis/LSDIR...", flush=True)
    snapshot_download(
        repo_id="danjacobellis/LSDIR",
        repo_type="dataset",
        local_dir=ls_dir,
        allow_patterns=patterns,
        max_workers=8,
    )
    parqs = sorted(glob.glob(os.path.join(ls_dir, "data", "train-*.parquet")))
    print(f"[pack] Downloaded {len(parqs)} LSDIR shards in {time.time()-t0:.1f}s; packing...", flush=True)

    offsets = []
    cur = 0
    t0 = time.time()
    with open(bin_path + ".tmp", "wb") as bf, ProcessPoolExecutor(max_workers=workers) as ex:
        for i, blobs in enumerate(ex.map(_process_lsdir_parquet, parqs)):
            for pb in blobs:
                bf.write(pb)
                offsets.append((cur, len(pb)))
                cur += len(pb)
            if (i + 1) % 6 == 0 or i + 1 == len(parqs):
                print(
                    f"[pack] lsdir_train: {i+1}/{len(parqs)} shards -> {len(offsets):,} crops "
                    f"({cur/1e9:.2f} GB) in {time.time()-t0:.1f}s",
                    flush=True,
                )
    os.replace(bin_path + ".tmp", bin_path)
    np.save(idx_path, np.array(offsets, dtype=np.uint64))
    print(f"[pack] Saved {bin_path}: {len(offsets):,} crops", flush=True)

    import shutil
    shutil.rmtree(ls_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="/workspace/data_sr/raw")
    ap.add_argument("--out-dir", default="/workspace/data_sr/packed")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--lsdir-shards", type=int, default=24)
    ap.add_argument("--only", choices=["all", "reds", "games", "lsdir"], default="all")
    args = ap.parse_args()

    if args.only in ("all", "games"):
        pack_games(args.raw_dir, args.out_dir, workers=args.workers)
    if args.only in ("all", "lsdir"):
        pack_lsdir(args.raw_dir, args.out_dir, n_shards=args.lsdir_shards, workers=min(args.workers, 10))
    if args.only in ("all", "reds"):
        pack_reds(args.raw_dir, args.out_dir, workers=args.workers)


if __name__ == "__main__":
    main()
