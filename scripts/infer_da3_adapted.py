#!/usr/bin/env python3
"""Standalone CLI for Depth Anything 3 + GlareShadowRefiner (step5a_anchored).

Examples:
  python infer_da3_adapted.py --input /path/to/images_or_video.mp4 --mode adapted
  python infer_da3_adapted.py --input /path/to/scene_folder --mode compare --max_frames 8
"""
import argparse, datetime, glob, importlib, json, os, shutil, sys, tempfile, time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

IMG_EXTS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".MP4", ".MOV")


def compute_illumination_cues(rgb_01: torch.Tensor):
    Y = 0.2126 * rgb_01[:, 0:1] + 0.7152 * rgb_01[:, 1:2] + 0.0722 * rgb_01[:, 2:3]
    glare = torch.clamp((rgb_01.max(dim=1, keepdim=True).values - 0.82) / 0.15, 0.0, 1.0) ** 2
    shadow = torch.clamp((0.18 - Y) / 0.16, 0.0, 1.0) ** 2
    dx = F.pad(Y[:, :, :, 1:] - Y[:, :, :, :-1], (0, 1, 0, 0))
    dy = F.pad(Y[:, :, 1:, :] - Y[:, :, :-1, :], (0, 0, 0, 1))
    grad = torch.clamp(torch.sqrt(dx * dx + dy * dy + 1e-8) * 4.0, 0.0, 1.0)
    return Y, glare, shadow, grad


class GlareShadowRefiner(nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        def block(ic, oc, d=1):
            return nn.Sequential(
                nn.Conv2d(ic, oc, 3, padding=d, dilation=d, padding_mode="replicate"),
                nn.GroupNorm(8, oc),
                nn.GELU(),
            )
        self.stem = block(6, hidden, 1)
        self.b1 = block(hidden, hidden, 1)
        self.b2 = block(hidden, hidden, 2)
        self.b3 = block(hidden, hidden, 4)
        self.b4 = block(hidden, hidden, 8)
        self.b5 = block(hidden, hidden, 12)
        self.depth_head = nn.Conv2d(hidden, 1, 1)
        self.gate_head = nn.Conv2d(hidden, 1, 1)
        self.conf_head = nn.Conv2d(hidden, 1, 1)

    def forward(self, raw_depth, raw_conf, rgb_01):
        eps = 1e-3
        log_d = torch.log(raw_depth.clamp(min=eps)).unsqueeze(1)
        log_d_rel = (log_d - log_d.flatten(1).median(dim=1).values.view(-1, 1, 1, 1)).clamp(-5.0, 5.0)
        conf_feat = torch.log1p(raw_conf.clamp(min=0.0)).unsqueeze(1)
        Y, glare, shadow, grad = compute_illumination_cues(rgb_01)
        h = self.stem(torch.cat([log_d_rel, conf_feat, Y, glare, shadow, grad], dim=1))
        for blk in (self.b1, self.b2, self.b3, self.b4, self.b5):
            h = h + blk(h)
        gate = torch.sigmoid(self.gate_head(h))
        delta_log_d = 1.5 * torch.tanh(self.depth_head(h)) * gate
        d_ref = torch.exp((log_d + delta_log_d).clamp(-10.0, 10.0)).squeeze(1)
        conf_ref = (raw_conf.unsqueeze(1).clamp(min=eps) * torch.exp(self.conf_head(h).clamp(-3.0, 2.0))).squeeze(1)
        return d_ref, conf_ref, delta_log_d.squeeze(1), gate.squeeze(1)


def _to_shw(t: torch.Tensor, s_len: int) -> torch.Tensor:
    t = t.float()
    if t.ndim == 5 and t.shape[-1] == 1: t = t.squeeze(-1)
    if t.ndim == 4 and t.shape[0] == 1: t = t.squeeze(0)
    if t.ndim == 4 and t.shape[1] == 1: t = t.squeeze(1)
    assert t.ndim == 3 and t.shape[0] == s_len, f"Unexpected tensor shape {tuple(t.shape)} for S={s_len}"
    return t


def collect_inputs(input_arg: str, max_frames: int, tmp_dir: str):
    if "," in input_arg:
        paths = [p.strip() for p in input_arg.split(",") if p.strip()]
    elif os.path.isdir(input_arg):
        paths = sorted(
            os.path.join(input_arg, fn) for fn in os.listdir(input_arg)
            if fn.endswith(IMG_EXTS) and os.path.isfile(os.path.join(input_arg, fn))
        )
        if max_frames > 0 and len(paths) > max_frames:
            idx = np.linspace(0, len(paths) - 1, max_frames, dtype=int)
            paths = [paths[i] for i in idx]
    elif os.path.isfile(input_arg) and input_arg.endswith(VIDEO_EXTS):
        cap = cv2.VideoCapture(input_arg)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {input_arg}")
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok: break
            frames.append(fr)
        cap.release()
        assert frames, f"No readable frames in {input_arg}"
        n = min(max_frames if max_frames > 0 else 12, len(frames))
        picks = [frames[i] for i in np.linspace(0, len(frames) - 1, n, dtype=int)]
        paths = []
        for k, bgr in enumerate(picks):
            h, w = bgr.shape[:2]
            sc = min(1.0, 1024.0 / float(max(h, w)))
            if sc < 1.0:
                bgr = cv2.resize(bgr, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
            fp = os.path.join(tmp_dir, f"frame_{k:04d}.png")
            cv2.imwrite(fp, bgr)
            paths.append(fp)
    elif os.path.isfile(input_arg):
        paths = [input_arg]
    else:
        raise FileNotFoundError(f"Input not found: {input_arg}")

    assert paths, f"No images found for input: {input_arg}"
    return paths


def run_pass(model, inner, image_paths, out_dir, device, args, ckpt=None, frozen_head_cpu=None):
    os.makedirs(out_dir, exist_ok=True)
    handle = None
    refiner = None
    try:
        if ckpt is not None:
            if "head" in ckpt:
                inner.head.load_state_dict({k: v.to(device) for k, v in ckpt["head"].items()})
            refiner = GlareShadowRefiner(hidden=32).to(device).eval()
            refiner.load_state_dict(ckpt["refiner"])
            mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

            def _hook(module, h_args, h_kwargs, output):
                x_in = h_args[0] if len(h_args) > 0 else next(
                    (v for v in h_kwargs.values() if torch.is_tensor(v) and v.ndim >= 4), None
                )
                if x_in is None or not isinstance(output, dict) or "depth" not in output:
                    return output
                rgb_norm = x_in[0] if x_in.ndim == 5 else x_in
                rgb_01 = (rgb_norm.float() * std + mean).clamp(0.0, 1.0)
                d_orig = output["depth"]
                c_key = "depth_conf" if "depth_conf" in output else ("conf" if "conf" in output else None)
                c_orig = output[c_key] if c_key is not None else None
                s_len = rgb_01.shape[0]
                d_shw = _to_shw(d_orig, s_len).clamp(min=1e-3)
                c_shw = _to_shw(c_orig, s_len).clamp(min=1e-3) if c_orig is not None else torch.ones_like(d_shw)
                if rgb_01.shape[-2:] != d_shw.shape[-2:]:
                    rgb_01 = F.interpolate(rgb_01, size=d_shw.shape[-2:], mode="bilinear", align_corners=False)
                with torch.amp.autocast("cuda", enabled=False):
                    d_ref, c_ref, _, _ = refiner(d_shw, c_shw, rgb_01)
                out_new = dict(output)
                out_new["depth"] = d_ref.reshape(d_orig.shape).to(dtype=d_orig.dtype)
                if c_orig is not None:
                    out_new[c_key] = c_ref.reshape(c_orig.shape).to(dtype=c_orig.dtype)
                return out_new

            handle = inner.register_forward_hook(_hook, with_kwargs=True)
        elif frozen_head_cpu is not None:
            inner.head.load_state_dict({k: v.to(device) for k, v in frozen_head_cpu.items()})

        inner.eval()
        t0 = time.time()
        use_cuda = (device.type == "cuda")
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            pred = model.inference(
                image=image_paths,
                export_dir=out_dir,
                export_format=args.export_format,
                process_res=args.process_res,
                use_ray_pose=args.use_ray_pose,
                ref_view_strategy="saddle_balanced",
                conf_thresh_percentile=args.conf_pct,
                num_max_points=args.max_points,
                show_cameras=True,
            )
        dt = round(time.time() - t0, 2)
        glbs = sorted(glob.glob(os.path.join(out_dir, "**", "*.glb"), recursive=True))
        return pred, {
            "elapsed_s": dt,
            "depth_shape": list(pred.depth.shape),
            "glb_path": glbs[0] if glbs else None,
            "glb_mb": round(os.path.getsize(glbs[0]) / 1e6, 2) if glbs else None,
        }
    finally:
        if handle is not None:
            handle.remove()


def main():
    ap = argparse.ArgumentParser(description="Depth Anything 3 + GlareShadowRefiner Inference CLI")
    ap.add_argument("--input", required=True, help="Image folder, single image, comma-separated paths, or video file")
    ap.add_argument("--checkpoint", default="/content/drive/MyDrive/DA3_Project/checkpoints/track1_step5a_anchored_best.pt")
    ap.add_argument("--repo_dir", default="/content/drive/MyDrive/DA3_Project/Depth-Anything-3")
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--mode", choices=["adapted", "frozen", "compare"], default="adapted")
    ap.add_argument("--model_id", default="depth-anything/DA3-BASE")
    ap.add_argument("--hf_cache", default="/content/da3_work/hf_cache" if os.path.isdir("/content") else os.path.expanduser("~/.cache/huggingface"))
    ap.add_argument("--max_frames", type=int, default=12, help="Cap frames when reading a video or large folder")
    ap.add_argument("--process_res", type=int, default=504)
    ap.add_argument("--conf_pct", type=float, default=40.0)
    ap.add_argument("--max_points", type=int, default=500000)
    ap.add_argument("--export_format", default="mini_npz-glb")
    ap.add_argument("--use_ray_pose", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.hf_cache, exist_ok=True)
    os.environ["HF_HOME"] = args.hf_cache
    src_dir = os.path.join(args.repo_dir, "src")
    if os.path.isdir(src_dir) and src_dir not in sys.path:
        sys.path.insert(0, src_dir)
        importlib.invalidate_caches()

    from depth_anything_3.api import DepthAnything3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DepthAnything3.from_pretrained(args.model_id, cache_dir=args.hf_cache).to(device).eval()
    inner = model.model

    ckpt = None
    if args.mode in ("adapted", "compare"):
        assert os.path.exists(args.checkpoint), f"Checkpoint missing: {args.checkpoint}"
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    frozen_head_cpu = (
        {k: v.detach().cpu().clone() for k, v in inner.head.state_dict().items()}
        if args.mode == "compare" else None
    )

    if args.output_dir is None:
        base_res = os.path.join(os.path.dirname(args.repo_dir), "results")
        args.output_dir = os.path.join(base_res, datetime.datetime.now().strftime(f"%Y%m%d_%H%M%S_cli_{args.mode}"))
    os.makedirs(args.output_dir, exist_ok=True)

    tmp_dir = tempfile.mkdtemp(prefix="da3_cli_")
    try:
        image_paths = collect_inputs(args.input, args.max_frames, tmp_dir)
        print(f"Loaded {len(image_paths)} frame(s) | device={device} | mode={args.mode}")
        summary = {"mode": args.mode, "num_views": len(image_paths), "checkpoint": args.checkpoint if ckpt else None}

        if args.mode == "adapted":
            pred_a, info_a = run_pass(model, inner, image_paths, args.output_dir, device, args, ckpt=ckpt)
            summary["adapted"] = info_a
            fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
            ax[0].imshow(Image.open(image_paths[0]).convert("RGB")); ax[0].set_title("Input (View 0)")
            ax[1].imshow(pred_a.depth[0], cmap="inferno"); ax[1].set_title("Adapted Depth")
            ax[2].imshow(pred_a.conf[0], cmap="viridis"); ax[2].set_title("Adapted Confidence")
            for a in ax: a.axis("off")
            plt.tight_layout(); plt.savefig(os.path.join(args.output_dir, "preview.png"), dpi=140); plt.close()
        elif args.mode == "frozen":
            pred_f, info_f = run_pass(model, inner, image_paths, args.output_dir, device, args, ckpt=None)
            summary["frozen"] = info_f
        else:
            pred_f, info_f = run_pass(model, inner, image_paths, os.path.join(args.output_dir, "frozen"),
                                      device, args, ckpt=None, frozen_head_cpu=frozen_head_cpu)
            pred_a, info_a = run_pass(model, inner, image_paths, os.path.join(args.output_dir, "adapted"),
                                      device, args, ckpt=ckpt)
            summary["frozen"], summary["adapted"] = info_f, info_a
            vmin, vmax = np.percentile(pred_f.depth[0], [2, 98])
            c_rat = np.log((pred_a.conf[0] + 1e-4) / (pred_f.conf[0] + 1e-4))
            fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
            ax[0].imshow(Image.open(image_paths[0]).convert("RGB")); ax[0].set_title("Input (View 0)")
            ax[1].imshow(pred_f.depth[0], cmap="inferno", vmin=vmin, vmax=vmax); ax[1].set_title("Frozen Depth")
            ax[2].imshow(pred_a.depth[0], cmap="inferno", vmin=vmin, vmax=vmax); ax[2].set_title("Adapted Depth")
            im = ax[3].imshow(c_rat, cmap="RdBu", vmin=-0.5, vmax=0.5); ax[3].set_title("log(Conf Adap/Froz)")
            plt.colorbar(im, ax=ax[3], fraction=0.046)
            for a in ax: a.axis("off")
            plt.tight_layout(); plt.savefig(os.path.join(args.output_dir, "preview_compare.png"), dpi=140); plt.close()

        with open(os.path.join(args.output_dir, "run_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(json.dumps(summary, indent=2))
        print("Saved CLI outputs to:", args.output_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
