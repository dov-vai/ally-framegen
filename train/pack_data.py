"""
Fast 16-thread dataset packer for XDNA-VFI on KonradPC.

Converts:
  1. danjacobellis/vimeo90k_triplet (71 Parquet shards, ~51,312 train + ~3,782 test triplets)
     -> /workspace/data/packed/triplets_train.bin + .idx  (fast sequential JPEG blob + offset index)
     -> /workspace/data/packed/triplets_val.bin   + .idx
  2. danjacobellis/vimeo1080p (3,000 train + 200 val 1080p videos)
     -> /workspace/data/packed/seq7_train.bin + .idx  (~45,000 sharp 7-frame 512x288 & 1:1 1080p-crop clips!)
     -> /workspace/data/packed/seq7_val.bin   + .idx

Binary pack format (.bin + .idx):
  - .bin: concatenated raw JPEG bytes (quality=95, ~18-25 KB/frame) -> zero inode bloat, fits in OS page cache!
  - .idx: numpy uint64 array of shape [N_samples, K_frames, 2] storing (byte_offset, byte_len) per frame!
  - Workers open .bin with os.pread (thread/process-safe, zero file-descriptor churn, >500 samples/sec!).
"""

import glob
import io
import os
import struct
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyarrow.parquet as pq
import cv2
import av


TARGET_W, TARGET_H = 512, 288
JPEG_PARAMS = [int(cv2.IMWRITE_JPEG_QUALITY), 95]


def encode_rgb_jpeg(rgb: np.ndarray) -> bytes:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, JPEG_PARAMS)
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return buf.tobytes()


def _process_triplet_parquet(parquet_path: str):
    """Read one vimeo90k_triplet parquet shard and group consecutive 3 rows with same label."""
    table = pq.read_table(parquet_path, columns=["image", "label"])
    imgs = table["image"].to_pylist()
    labels = table["label"].to_pylist()
    out = []
    n = len(labels)
    i = 0
    while i + 2 < n:
        if labels[i] == labels[i + 1] == labels[i + 2]:
            tri = []
            valid = True
            for j in range(3):
                item = imgs[i + j]
                raw = item["bytes"] if isinstance(item, dict) else item
                if not raw:
                    valid = False
                    break
                arr = np.frombuffer(raw, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    valid = False
                    break
                # Resize 448x256 -> 512x288 (1.5% aspect match, clean bicubic) so all samples share native 16:9
                if bgr.shape[1] != TARGET_W or bgr.shape[0] != TARGET_H:
                    bgr = cv2.resize(bgr, (TARGET_W, TARGET_H), interpolation=cv2.INTER_CUBIC)
                ok, jbuf = cv2.imencode(".jpg", bgr, JPEG_PARAMS)
                if not ok:
                    valid = False
                    break
                tri.append(jbuf.tobytes())
            if valid:
                out.append(tuple(tri))
            i += 3
        else:
            i += 1
    return out


def pack_vimeo90k_triplets(raw_dir: str, out_dir: str, workers: int = 12):
    os.makedirs(out_dir, exist_ok=True)
    all_train = sorted(glob.glob(os.path.join(raw_dir, "data", "train-*.parquet")))
    explicit_val = sorted(glob.glob(os.path.join(raw_dir, "data", "test-*.parquet"))) or sorted(
        glob.glob(os.path.join(raw_dir, "data", "validation-*.parquet"))
    )
    if explicit_val:
        split_map = [("train", all_train), ("val", explicit_val)]
    else:
        # Hold out last 3 shards (~2,200 unseen clips) as clean validation set
        split_map = [("train", all_train[:-3]), ("val", all_train[-3:])]

    for split, files in split_map:
        idx_path = os.path.join(out_dir, f"triplets_{split}.idx.npy")
        bin_path = os.path.join(out_dir, f"triplets_{split}.bin")
        if os.path.exists(idx_path) and os.path.exists(bin_path):
            print(f"[pack] {split} triplets already packed, skipping.", flush=True)
            continue
        if not files:
            print(f"[pack] No files for triplets {split} in {raw_dir}/data", flush=True)
            continue
        t0 = time.time()
        offsets = []
        cur_off = 0
        with open(bin_path + ".tmp", "wb") as bf, ProcessPoolExecutor(max_workers=workers) as ex:
            for shard_idx, tris in enumerate(ex.map(_process_triplet_parquet, files)):
                for t in tris:
                    row = []
                    for jb in t:
                        bf.write(jb)
                        row.append((cur_off, len(jb)))
                        cur_off += len(jb)
                    offsets.append(row)
                if (shard_idx + 1) % 10 == 0 or shard_idx + 1 == len(files):
                    print(
                        f"[pack] triplets_{split}: {shard_idx+1}/{len(files)} shards -> "
                        f"{len(offsets):,} triplets ({cur_off/1e9:.2f} GB) in {time.time()-t0:.1f}s",
                        flush=True,
                    )
        os.replace(bin_path + ".tmp", bin_path)
        np.save(idx_path, np.array(offsets, dtype=np.uint64))
        print(f"[pack] Saved {bin_path}: {len(offsets):,} triplets", flush=True)


def _extract_video_clips(video_bytes: bytes, max_clips_per_video: int = 14, rng_seed: int = 0):
    """
    Stream-decode a 1080p video in memory via PyAV with a tiny 15-frame sliding buffer
    (<90 MB peak RAM per worker instead of 2.2 GB!), sampling sharp 7-frame sequences
    with real motion (rejecting static frames & scene cuts).
    """
    from collections import deque

    rng = np.random.default_rng(rng_seed)
    clips = []
    try:
        container = av.open(io.BytesIO(video_bytes))
        stream = container.streams.video[0]
        stream.thread_type = "SLICE"
        buf = deque(maxlen=15)
        frame_idx = 0
        next_sample = 14
        for frame in container.decode(stream):
            if frame_idx >= 260 or len(clips) >= max_clips_per_video:
                break
            buf.append(frame.to_ndarray(format="bgr24"))
            frame_idx += 1
            if frame_idx < next_sample or len(buf) < 7:
                continue
            step = 2 if (len(buf) >= 13 and rng.random() < 0.25) else 1
            seq = [buf[len(buf) - 1 - (6 - k) * step] for k in range(7)]
            next_sample = frame_idx + int(rng.integers(10, 18))

            thumbs = [cv2.resize(f, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0) for f in seq]
            diffs = [float(np.mean(np.abs(thumbs[k + 1] - thumbs[k]))) for k in range(6)]
            med = float(np.median(diffs))
            if max(diffs) > 0.16 or med < 0.004 or max(diffs) > max(0.06, 3.8 * med):
                continue

            H, W = seq[0].shape[:2]
            use_crop = (W >= TARGET_W * 2 and H >= TARGET_H * 2 and rng.random() < 0.30)
            if use_crop:
                cw, ch = (TARGET_W, TARGET_H) if rng.random() < 0.5 else (768, 432)
                x0 = int(rng.integers(0, W - cw + 1))
                y0 = int(rng.integers(0, H - ch + 1))
                jpegs = []
                for f in seq:
                    crop = f[y0 : y0 + ch, x0 : x0 + cw]
                    if cw != TARGET_W:
                        crop = cv2.resize(crop, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
                    ok, jb = cv2.imencode(".jpg", crop, JPEG_PARAMS)
                    if not ok:
                        jpegs = []
                        break
                    jpegs.append(jb.tobytes())
            else:
                jpegs = []
                for f in seq:
                    ds = cv2.resize(f, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
                    ok, jb = cv2.imencode(".jpg", ds, JPEG_PARAMS)
                    if not ok:
                        jpegs = []
                        break
                    jpegs.append(jb.tobytes())
            if len(jpegs) == 7:
                clips.append(tuple(jpegs))
        container.close()
    except Exception:
        return clips
    return clips


def _process_1080p_parquet(args):
    parquet_path, max_clips, seed_base = args
    pf = pq.ParquetFile(parquet_path)
    all_clips = []
    idx = 0
    for batch in pf.iter_batches(batch_size=8, columns=["video"]):
        for vb in batch.column(0).to_pylist():
            if vb:
                all_clips.extend(_extract_video_clips(vb, max_clips_per_video=max_clips, rng_seed=seed_base + idx))
            idx += 1
    return all_clips


def pack_vimeo1080p(raw_dir: str, out_dir: str, workers: int = 12):
    os.makedirs(out_dir, exist_ok=True)
    for split, pattern, max_clips in [("train", "train-*.parquet", 16), ("val", "validation-*.parquet", 8)]:
        idx_path = os.path.join(out_dir, f"seq7_{split}.idx.npy")
        bin_path = os.path.join(out_dir, f"seq7_{split}.bin")
        if os.path.exists(idx_path) and os.path.exists(bin_path):
            print(f"[pack] seq7_{split} already packed, skipping.", flush=True)
            continue
        files = sorted(glob.glob(os.path.join(raw_dir, "data", pattern)))
        if not files:
            print(f"[pack] No files for vimeo1080p {split} in {raw_dir}/data", flush=True)
            continue
        t0 = time.time()
        offsets = []
        cur_off = 0
        tasks = [(fp, max_clips, i * 10000) for i, fp in enumerate(files)]
        with open(bin_path + ".tmp", "wb") as bf, ProcessPoolExecutor(max_workers=workers) as ex:
            for shard_idx, clips in enumerate(ex.map(_process_1080p_parquet, tasks)):
                for c in clips:
                    row = []
                    for jb in c:
                        bf.write(jb)
                        row.append((cur_off, len(jb)))
                        cur_off += len(jb)
                    offsets.append(row)
                if (shard_idx + 1) % 5 == 0 or shard_idx + 1 == len(files):
                    print(
                        f"[pack] seq7_{split}: {shard_idx+1}/{len(files)} shards -> "
                        f"{len(offsets):,} 7-frame clips ({cur_off/1e9:.2f} GB) in {time.time()-t0:.1f}s",
                        flush=True,
                    )
        os.replace(bin_path + ".tmp", bin_path)
        np.save(idx_path, np.array(offsets, dtype=np.uint64))
        print(f"[pack] Saved {bin_path}: {len(offsets):,} 7-frame clips", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="/workspace/data/raw")
    ap.add_argument("--out-dir", default="/workspace/data/packed")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", choices=["all", "triplets", "1080p"], default="all")
    args = ap.parse_args()
    if args.only in ("all", "triplets"):
        pack_vimeo90k_triplets(os.path.join(args.raw_dir, "vimeo90k_triplet"), args.out_dir, args.workers)
    if args.only in ("all", "1080p"):
        pack_vimeo1080p(os.path.join(args.raw_dir, "vimeo1080p"), args.out_dir, args.workers)
