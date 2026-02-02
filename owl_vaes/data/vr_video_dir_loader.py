import os
import glob
import random
from pathlib import Path
from fractions import Fraction
import numpy as np
import av

import torch
from torch.utils.data import IterableDataset, DataLoader, get_worker_info
import torchvision.transforms.functional as TF


class RandomVRRGBFromDirs:
    """
    Continuous iterator yielding random VR frames (H,W,6 uint8) representing
    concatenated left/right eye RGB images.

    Each data instance is assumed to be a folder containing a single side-by-side
    stereo mp4 which will be split in half horizontally.

    Selection is uniform across instance folders and uniform in time within a
    chosen recording. Metadata (duration, fps, eps) is cached per-path.
    """

    def __init__(self, source, seed=None, target_size=(360, 640), window_length=1, suppress_warnings=True):
        if isinstance(source, str):
            source = [source]
        self.target_size = target_size
        self.window_length = window_length
        self.paths = self._find_instances(source)
        if not self.paths:
            raise RuntimeError("No VR instances found in the supplied source.")
        self.rng = random.Random(seed)
        # meta: path -> dict with keys 'single_path', 'dur', 'fps', 'eps'
        self.meta = {}
        self.suppress_warnings = suppress_warnings

    @staticmethod
    def _find_instances(specs):
        """Return sorted list of instance Paths (mp4 files or directories)."""
        specs = [specs] if isinstance(specs, (str, Path)) else list(specs)
        out = []
        for s in specs:
            s = os.path.expanduser(str(s))
            p = Path(s)
            if p.exists() and p.is_dir():
                # consider immediate subdirectories as instances, also allow the dir itself
                # if it contains mp4s
                mp4s = list(p.glob("*.mp4"))
                if mp4s:
                    # treat each mp4 as a separate instance
                    out.extend(mp4s)
                else:
                    for d in sorted(p.iterdir()):
                        if d.is_dir():
                            if any(d.glob("**/*.mp4")):
                                out.append(d)
            elif p.exists() and p.is_file() and p.suffix.lower() == ".mp4":
                out.append(p)
            else:
                # treat as glob pattern matching directories that contain mp4s
                for g in glob.glob(s, recursive=True):
                    gp = Path(g)
                    if gp.is_file() and gp.suffix.lower() == ".mp4":
                        out.append(gp)
                    elif gp.is_dir() and any(gp.glob("**/*.mp4")):
                        out.append(gp)
        # unique sorted
        return [Path(x) for x in sorted({str(x) for x in out})]

    def __iter__(self):
        return self

    def __next__(self):
        max_attempts = 10
        for attempt in range(max_attempts):
            try:
                p = self.paths[self.rng.randrange(len(self.paths))]
                if p in self.meta:
                    info = self.meta[p]
                    max_t = max(0.0, info["dur"] - info["eps"] * self.window_length)
                    t = self.rng.random() * max_t
                    frames = self._decode_window_at_time(p, t, info)
                else:
                    # open files to read metadata
                    info = self._inspect_instance(p)
                    self.meta[p] = info
                    max_t = max(0.0, info["dur"] - info["eps"] * self.window_length)
                    t = self.rng.random() * max_t
                    frames = self._decode_window_at_time(p, t, info)

                # frames: list of (H,W,6) length == window_length
                if self.window_length == 1:
                    return self._resize_if_needed(frames[0])
                else:
                    return np.stack([self._resize_if_needed(f) for f in frames], axis=0)

            except Exception as e:
                if not self.suppress_warnings:
                    print(f"Error decoding {p}: {e}. Trying another instance...")
                if p in self.meta:
                    del self.meta[p]
                continue

        raise RuntimeError(f"Failed to decode a VR instance after {max_attempts} attempts")

    def _inspect_instance(self, path: Path):
        """Find the stereo file and compute duration/fps/eps for the instance.

        Returns a dict with keys:
          - 'single_path'
          - 'dur', 'fps', 'eps' (floats)
        """
        if path.is_file() and path.suffix.lower() == ".mp4":
            mp4s = [path]
        else:
            mp4s = sorted([p for p in path.glob("**/*.mp4") if p.is_file()])
        if len(mp4s) == 1:
            single = mp4s[0]
            with av.open(str(single)) as c:
                v = next(s for s in c.streams if s.type == "video")
                fps = float(v.average_rate) if v.average_rate else 30.0
                dur = (c.duration / 1e6) if c.duration is not None else ((float(v.frames) / fps) if (v.frames and fps) else 600.0)
                eps = 1.0 / max(1.0, fps)
            return {"single_path": single, "dur": float(dur), "fps": float(fps), "eps": float(eps)}

        if len(mp4s) == 0:
            raise RuntimeError(f"No mp4 files found under instance {path}")
        raise RuntimeError(f"Expected exactly 1 stereo mp4 under instance {path}, found {len(mp4s)}")

    @staticmethod
    def _decode_from_open(container: av.container.input.InputContainer, vstream: av.video.stream.VideoStream, t_sec: float) -> np.ndarray:
        """Decode single RGB frame from open container at or after t_sec."""
        tb: Fraction = vstream.time_base
        try:
            vstream.thread_type = "FRAME"
            vstream.codec_context.thread_count = 1
            vstream.codec_context.skip_loop_filter = "ALL"
        except Exception:
            pass
        if container.duration is not None:
            t_sec = min(max(0.0, t_sec), max(0.0, container.duration / 1e6 - 1e-3))
        try:
            vstream.codec_context.skip_frame = "NONKEY"
            container.seek(int(max(0.0, t_sec) / float(tb)), stream=vstream, backward=True, any_frame=False)
        finally:
            vstream.codec_context.skip_frame = "DEFAULT"

        last = None
        for pkt in container.demux(vstream):
            for fr in pkt.decode():
                last = fr
                if fr.time is not None and fr.time + 1e-6 >= t_sec:
                    return fr.to_ndarray(format="rgb24")
        if last is not None:
            return last.to_ndarray(format="rgb24")
        container.seek(0, stream=vstream)
        for pkt in container.demux(vstream):
            for fr in pkt.decode():
                return fr.to_ndarray(format="rgb24")
        raise RuntimeError("Decode failed")

    def _decode_window_from_single_split(self, single_path: Path, t_sec: float, fps: float) -> list:
        """Decode window from a single side-by-side video and split horizontally into left/right."""
        frames = []
        with av.open(str(single_path), options={"fflags": "fastseek+nobuffer"}) as c:
            v = next(s for s in c.streams if s.type == "video")
            tb: Fraction = v.time_base
            try:
                v.thread_type = "FRAME"
            except Exception:
                pass
            try:
                v.codec_context.skip_frame = "NONKEY"
                c.seek(int(max(0.0, t_sec) / float(tb)), stream=v, backward=True, any_frame=False)
            finally:
                v.codec_context.skip_frame = "DEFAULT"

            started = False
            for pkt in c.demux(v):
                for fr in pkt.decode():
                    if not started and fr.time is not None and fr.time + 1e-6 >= t_sec:
                        started = True
                    if started:
                        arr = fr.to_ndarray(format="rgb24")
                        h, w = arr.shape[:2]
                        mid = w // 2
                        left = arr[:, :mid, :]
                        right = arr[:, mid:mid + mid, :]
                        frames.append(np.concatenate([left, right], axis=2))
                        if len(frames) >= self.window_length:
                            return frames[:self.window_length]

        # fallback: if not enough frames
        if len(frames) < self.window_length:
            raise RuntimeError(f"Could not decode {self.window_length} frames from {single_path}, only got {len(frames)}")
        return frames[:self.window_length]

    def _decode_window_at_time(self, path: Path, t_sec: float, info: dict) -> list:
        return self._decode_window_from_single_split(info["single_path"], t_sec, info["fps"])

    def _resize_if_needed(self, frame: np.ndarray) -> np.ndarray:
        """Resize 6-channel HWC frame to target_size if needed. Uses bilinear downsampling via torchvision."""
        h, w = frame.shape[:2]
        target_h, target_w = self.target_size
        if h == target_h and w == target_w:
            return frame
        # Convert to tensor CHW (6, H, W)
        frame_tensor = torch.from_numpy(frame).permute(2, 0, 1)
        resized = TF.resize(frame_tensor, [target_h, target_w], interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
        return resized.permute(1, 2, 0).numpy()


class RandomVRDataset(IterableDataset):
    """
    IterableDataset producing concatenated left/right CHW frames.
    If window_length == 1 yields [C=6, H, W] per sample; otherwise [T, C, H, W].
    Values are converted to bfloat16 and scaled to [-1, 1].
    """

    def __init__(self, source, seed: int = 0, target_size=(360, 640), window_length=1, rank: int = 0, world_size: int = 1, suppress_warnings=True):
        super().__init__()
        self.source = source
        self.seed = int(seed)
        self.target_size = target_size
        self.window_length = window_length
        self.rank = rank
        self.world_size = world_size
        self.suppress_warnings = suppress_warnings

    def __iter__(self):
        info = get_worker_info()
        wid = info.id if info else 0
        wseed = (torch.initial_seed() + self.seed + wid + self.rank * 10000) % (2 ** 32)
        rng = RandomVRRGBFromDirs(
            self.source,
            seed=int(wseed),
            target_size=self.target_size,
            window_length=self.window_length,
            suppress_warnings=self.suppress_warnings,
        )
        for vr in rng:
            # vr: H,W,6 uint8
            if self.window_length == 1:
                # [H,W,6] -> [6,H,W]
                yield torch.from_numpy(vr).permute(2, 0, 1).contiguous().clone().bfloat16() / 127.5 - 1.0
            else:
                # [T,H,W,6] -> [T,6,H,W]
                yield torch.from_numpy(vr).permute(0, 3, 1, 2).contiguous().clone().bfloat16() / 127.5 - 1.0




def get_loader(batch_size, rank=0, world_size=1, **data_kwargs):
    if "seed" not in data_kwargs:
        data_kwargs["seed"] = 123
    data_kwargs["rank"] = rank
    data_kwargs["world_size"] = world_size
    ds = RandomVRDataset(**data_kwargs)
    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        drop_last=True,
        multiprocessing_context="spawn",
    )


if __name__ == "__main__":
    # Basic smoke test that mirrors video_dir_loader behaviour but writes left/right frames
    import time
    from PIL import Image

    default_source = Path(__file__).parent
    print(f"Testing VR loader on {default_source} (expects mp4 files or instance subdirectories)")
    loader = get_loader(
        1,
        source=str(default_source),
        target_size=(360, 640),
        window_length=8,
    )
    it = iter(loader)
    t0 = time.time()
    batch = next(it)
    t1 = time.time()
    print(f"Batch shape: {tuple(batch.shape)}, dtype: {batch.dtype}, load_time: {t1-t0:.4f}s")

    sample = batch[0]
    # sample shape: [T,6,H,W] or [6,H,W]
    if sample.ndim == 3:
        # [6,H,W]
        v = sample.float()
        v = ((v + 1.0) * 127.5).clamp(0, 255).byte()
        v = v.permute(1, 2, 0).cpu().numpy()
        # split channels
        left = v[:, :, :3]
        right = v[:, :, 3:6]
        Image.fromarray(left).save("test_left.png")
        Image.fromarray(right).save("test_right.png")
        print("Saved test_left.png and test_right.png")
    else:
        # [T,6,H,W]
        v = sample.float()
        v = ((v + 1.0) * 127.5).clamp(0, 255).byte()
        v = v.permute(0, 2, 3, 1).cpu().numpy()  # [T,H,W,6]
        frames_l = [Image.fromarray(f[:, :, :3]) for f in v]
        frames_r = [Image.fromarray(f[:, :, 3:6]) for f in v]

        frames_l[0].save("test_left.gif", save_all=True, append_images=frames_l[1:], duration=33, loop=0)
        frames_r[0].save("test_right.gif", save_all=True, append_images=frames_r[1:], duration=33, loop=0)
        print("Saved test_left.gif and test_right.gif")
