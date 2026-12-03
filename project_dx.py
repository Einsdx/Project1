import argparse
import contextlib
import inspect
import os
import time
import qrcode
from pathlib import Path

import cv2
import numpy as np
import torch

from sam2.build_sam import build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

def info_print(msg: str) -> str:
	print(f"[INFO] {msg}") 

def error_print(msg: str) -> str:
	print(f"[ERROR] {msg}") 

def make_qr(context, save_dir="./qrcode", is_save=False):
	qr = qrcode.QRCode(
		box_size=10,
		border=4
	)
	qr.add_data(context)
	qr.make(fit=True)

	img = qr.make_image(fill_color='black', back_color='white')
	if(is_save):
		save_dir_path = Path(save_dir)
		save_dir_path.mkdir(parents=True, exist_ok=True)
		save_path = save_dir_path / f"{context}.png"
		img.save(save_path)
		info_print(f"QRcode have saved to: {save_path}")

def decode_qr(img_path="./qrcode/1.png"):
	img = cv2.imread(img_path)
	if img is None:
		error_print("QRcode not found!")
		return None

	detector = cv2.QRCodeDetector()
	data, points, _ = detector.detectAndDecode(img)

	if data:
		info_print(f"Decode successfully: {data}")
		return data
	else:
		error_print("Failed to decode...")
		return None

class Torch_Tuner:

    _applied = False
    _orig_compile = None
    _set_image_patched = False

    @classmethod
    def apply(cls, patch_set_image: bool = True, verbose: bool = True) -> None:
        if cls._applied:
            if verbose:
                info_print("Optimization has been applied, skipping redundant calls")
            return
        cls._setup_cudnn_tf32(verbose)
        cls._disable_inductor_cudagraph(verbose)
        cls._patch_torch_compile(verbose)
        if patch_set_image:
            cls._patch_set_image_view(verbose)
        cls._applied = True

    @staticmethod
    def _setup_cudnn_tf32(verbose: bool) -> None:
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        if verbose:
            info_print("Enabled cuDNN benchmark + TF32")

    @staticmethod
    def _disable_inductor_cudagraph(verbose: bool) -> None:
        try:
            import torch._inductor.config as _inductor_config
            _inductor_config.triton.cudagraphs = False
            if verbose:
                info_print("Closed inductor CUDA Graph (Keep torch.compile)")
        except Exception as e:
            error_print(f"Failed to close CUDA Graph: {e}")

    @classmethod
    def _patch_torch_compile(cls, verbose: bool) -> None:
        if cls._orig_compile is not None:
            return
        try:
            orig = torch.compile

            def _compile_no_cudagraph(*args, **kwargs):
                if kwargs.get("mode") == "max-autotune":
                    kwargs["mode"] = "max-autotune-no-cudagraphs"
                return orig(*args, **kwargs)

            torch.compile = _compile_no_cudagraph
            cls._orig_compile = orig
            if verbose:
                info_print("max-autotune --> no-cudagraphs")
        except Exception as e:
            error_print(f"Patch torch.compile failed: {e}")

    @classmethod
    def restore_compile(cls) -> None:
        if cls._orig_compile is not None:
            torch.compile = cls._orig_compile
            cls._orig_compile = None
            info_print("Restored torch.compile")

    @classmethod
    def _patch_set_image_view(cls, verbose: bool) -> bool:
        # Fix SAM2 bugs: permute(1,2,0).view( -> .reshape(

        if cls._set_image_patched:
            return True
        try:
            import re
            import textwrap
            import sam2.sam2_image_predictor as _sip
            src = inspect.getsource(SAM2ImagePredictor.set_image)
            src2, n = re.subn(
                r"(\.permute\(\s*1\s*,\s*2\s*,\s*0\s*\)\.)(view)(\()",
                r"\1reshape\3",
                src,
            )
            if n == 0:
                return False
            src2 = textwrap.dedent(src2)
            ns = dict(vars(_sip)) 
            exec(src2, ns)
            SAM2ImagePredictor.set_image = ns["set_image"]
            cls._set_image_patched = True
            if verbose:
                info_print(f"Have patched SAM2ImagePredictor.set_image: view -> reshape ({n} fixed)")
            return True
        except Exception as e:
            error_print(f"Patch set_image failed: {e}")
            return False

Torch_Tuner.apply()

class SAM2_RoadSegmenter:

    def __init__(
        self,
        config_path: str,
        checkpoint_path: str,
        device: str = None,
        vos_optimized: bool = True,
        image_size: int = None,
        points_per_side: int = 16,
        pred_iou_thresh: float = 0.7,
        stability_score_thresh: float = 0.85,
        min_mask_region_area: int = 10000,
        area_ratio_thresh: float = 0.05,
        bottom_rows: int = 50,
        enable_resize: bool = False,
        max_video_width: int = 1920,
        propagate_scale: float = 1.0,
        frame_stride: int = 1,
        amp_dtype: str = "float16",
        warmup_frames: int = 3,
        num_mem_frames: int = 4,
    ):
        self.config_path = config_path
        self.checkpoint_path = checkpoint_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.vos_optimized = vos_optimized
        self.image_size = image_size

        self.area_ratio_thresh = area_ratio_thresh
        self.bottom_rows = bottom_rows
        self.enable_resize = enable_resize
        self.max_video_width = max_video_width
        self.propagate_scale = propagate_scale
        self.frame_stride = max(1, int(frame_stride))
        self.amp_dtype = amp_dtype
        self.warmup_frames = max(0, int(warmup_frames))
        self.video_predictor = self._build_predictor(
            config_path, checkpoint_path, self.device, compile_model=self.vos_optimized
        )

        self.num_mem_frames = max(2, int(num_mem_frames))
        if hasattr(self.video_predictor, "num_maskmem"):
            self.video_predictor.num_maskmem = self.num_mem_frames
            info_print(f"Memory frames num_maskmem: 7 -> {self.num_mem_frames}")

        if "VOS" in type(self.video_predictor).__name__:
            self.amg_model = self._build_predictor(
                config_path, checkpoint_path, self.device, compile_model=False
            )
        else:
            self.amg_model = self.video_predictor 
        self.image_predictor = SAM2ImagePredictor(self.amg_model)
        self.stream_predictor = SAM2ImagePredictor(self.video_predictor)
        self.mask_generator = SAM2AutomaticMaskGenerator(
            model=self.amg_model,
            points_per_side=points_per_side,
            pred_iou_thresh=pred_iou_thresh,
            stability_score_thresh=stability_score_thresh,
            min_mask_region_area=min_mask_region_area,
        )
        info_print(f"Model loaded: {self.checkpoint_path}, device: {self.device}")
        info_print(f"Predictor Class: {type(self.video_predictor).__name__}")
        info_print(f"AMG Model: {type(self.amg_model).__name__}")

    def _build_predictor(self, config_path, checkpoint_path, device, compile_model=True):
        sig = inspect.signature(build_sam2_video_predictor)
        build_kwargs = {}

        if compile_model and "vos_optimized" in sig.parameters:
            build_kwargs["vos_optimized"] = True
            info_print("Enable official full model torch.compile (vos_optimized=True)")
        elif compile_model:
            info_print("Current SAM2 version is not supported vos_optimized")

        if self.image_size is not None and "hydra_overrides_extra" in sig.parameters:
            build_kwargs["hydra_overrides_extra"] = [
                f"++model.image_size={int(self.image_size)}"
            ]
            info_print(f"The internal inference image size is changed to {self.image_size}")

        try:
            return build_sam2_video_predictor(
                config_path, checkpoint_path, device=device, **build_kwargs
            )
        except TypeError as e:
            error_print(f"Construction with parameters failed ({e})")
            return build_sam2_video_predictor(
                config_path, checkpoint_path, device=device
            )

    def _amp_ctx(self):
        if self.device == "cuda":
            dtype = torch.bfloat16 if self.amp_dtype == "bfloat16" else torch.float16
            return torch.autocast(device_type="cuda", dtype=dtype)
        return contextlib.nullcontext()

    def _clear_cuda(self):
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def _select_road_mask(self, masks, width, height):
        best_mask, best_score = None, -1.0
        min_area = width * height * self.area_ratio_thresh
        for m in masks:
            mask = m["segmentation"]
            area = int(mask.sum())
            if area < min_area:
                continue
            if mask[-self.bottom_rows:, :].sum() == 0:
                continue

            row_sum = mask.sum(axis=1)
            nz = np.flatnonzero(row_sum)
            if nz.size == 0:
                continue
            center_y = float((nz * row_sum[nz]).sum() / row_sum[nz].sum())
            score = center_y / height + area / (width * height)
            if score > best_score:
                best_score, best_mask = score, mask
        return best_mask

    @staticmethod
    def _overlay(frame_bgr, mask, color=(255, 120, 0), alpha=0.4):
        if mask is None:
            return frame_bgr
        m = np.asarray(mask)
        if m.ndim == 3:
            m = m[..., 0]
        h, w = frame_bgr.shape[:2]
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        mask_bool = m.astype(bool)
        color_arr = np.asarray(color, dtype=np.float32)
        px = frame_bgr[mask_bool].astype(np.float32)
        frame_bgr[mask_bool] = np.clip(
            px * (1.0 - alpha) + color_arr * alpha, 0, 255
        ).astype(np.uint8)
        contours, _ = cv2.findContours(
            mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(frame_bgr, contours, -1, (255, 200, 0), 2)
        return frame_bgr

    def _resize(self, frame_bgr):
        if not self.enable_resize:
            return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = frame_bgr.shape[:2]
        if w <= self.max_video_width:
            return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        new_h = int(h * self.max_video_width / w)
        return cv2.cvtColor(
            cv2.resize(frame_bgr, (self.max_video_width, new_h)), cv2.COLOR_BGR2RGB
        )

    def detect_road(self, frame_rgb):
        h, w = frame_rgb.shape[:2]
        with torch.inference_mode(), self._amp_ctx():
            masks = self.mask_generator.generate(frame_rgb)
        return self._select_road_mask(masks, w, h)

    def _load_frames(self, input_video):
        cap = cv2.VideoCapture(input_video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        idx = 0
        first_frame = None
        frames_rgb = []
        key_frames = []
        w = h = 0
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            frame_rgb = self._resize(frame_bgr)
            if self.propagate_scale != 1.0:
                nh = int(frame_rgb.shape[0] * self.propagate_scale)
                nw = int(frame_rgb.shape[1] * self.propagate_scale)
                frame_rgb = cv2.resize(frame_rgb, (nw, nh))
            if idx == 0:
                first_frame = frame_rgb
                h, w = frame_rgb.shape[:2]
            if idx % self.frame_stride == 0:
                key_frames.append(frame_rgb)
            frames_rgb.append(frame_rgb)
            idx += 1
        cap.release()
        return fps, w, h, idx, first_frame, frames_rgb, key_frames

    @contextlib.contextmanager
    def _in_memory_frames(self, key_frames):

        import sam2.utils.misc as _misc
        import sam2.sam2_video_predictor as _vp

        image_size = int(getattr(self.video_predictor, "image_size", 1024))
        orig_h, orig_w = key_frames[0].shape[:2]

        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        imgs = torch.empty((len(key_frames), 3, image_size, image_size), dtype=torch.float32)
        for i, f in enumerate(key_frames):
            r = cv2.resize(f, (image_size, image_size), interpolation=cv2.INTER_CUBIC)
            t = torch.from_numpy(np.ascontiguousarray(r)).permute(2, 0, 1).float().div_(255.0)
            imgs[i].copy_(t)
        imgs.sub_(mean).div_(std)
        if self.device == "cuda":
            imgs = imgs.to(self.device, non_blocking=True)

        def _fake_load(*args, **kwargs):
            return imgs, orig_h, orig_w

        old_misc = getattr(_misc, "load_video_frames", None)
        old_vp = getattr(_vp, "load_video_frames", None)
        _misc.load_video_frames = _fake_load
        _vp.load_video_frames = _fake_load
        try:
            yield
        finally:
            if old_misc is not None:
                _misc.load_video_frames = old_misc
            if old_vp is not None:
                _vp.load_video_frames = old_vp
            del imgs

    def _warmup(self, key_frames, first_mask, n_frames):
        state = None
        try:
            with self._in_memory_frames(key_frames[:n_frames]):
                with torch.inference_mode(), self._amp_ctx():
                    state = self.video_predictor.init_state(video_path="__in_memory__")
                    self.video_predictor.add_new_mask(
                        inference_state=state, frame_idx=0, obj_id=1, mask=first_mask
                    )
                    for _ in self.video_predictor.propagate_in_video(state):
                        pass
        finally:
            if state is not None:
                del state
            self._clear_cuda()

    def process_video_streaming(
        self,
        input_video,
        output_video=None,
        display=False,
        save_result=True,
        display_every=1,
        window="SAM2 Road Seg",
        keep_masks=False,
    ):
        if not os.path.exists(input_video):
            raise FileNotFoundError(f"Video not exist: {input_video}")

        t_start = time.perf_counter()

        t0 = time.perf_counter()
        (fps, w, h, total, first_frame, frames_rgb, key_frames
         ) = self._load_frames(input_video)
        t_decode = time.perf_counter() - t0
        if total == 0:
            raise RuntimeError("No valid frames")
        info_print(f"Totally {total} frames, {w}x{h}, fps={fps:.1f}")
        info_print(f"Watching videos + frame extraction: {t_decode:.2f}s ")

        t0 = time.perf_counter()
        first_mask = self.detect_road(first_frame)
        if first_mask is None:
            raise RuntimeError("The road surface was not detected in the first frame. Please adjust the parameters --> area_ratio_thresh / bottom_rows")
        info_print(f"Percentage of first frame road surface: {first_mask.sum() / (w * h) * 100:.1f}%")
        t_first = time.perf_counter() - t0
        info_print(f"First frame automatic masking: {t_first:.2f}s")

        t_warmup = 0.0
        if self.warmup_frames > 0 and len(key_frames) > self.warmup_frames:
            t0 = time.perf_counter()
            self._warmup(key_frames, first_mask, self.warmup_frames)
            t_warmup = time.perf_counter() - t0
            info_print(f"Warm-up (trigger compilation): {t_warmup:.2f}s ")
        else:
            info_print("No Warm-up")

        writer = None
        if save_result:
            output_video = output_video or "output_streaming.mp4"
            writer = cv2.VideoWriter(
                output_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
            )
            if not writer.isOpened():
                raise RuntimeError(f"Failed to create video: {output_video}")

        state = None
        all_masks = {}
        t_infer = t_draw = t_write = 0.0
        n_draw = n_write = 0
        n_processed = 0
        stride = self.frame_stride
        stopped = False

        try:
            with self._in_memory_frames(key_frames):
                with torch.inference_mode(), self._amp_ctx():
                    state = self.video_predictor.init_state(video_path="__in_memory__")
                    self.video_predictor.add_new_mask(
                        inference_state=state, frame_idx=0, obj_id=1, mask=first_mask
                    )

                    t_loop_start = time.perf_counter()
                    for f_idx, _, logits in self.video_predictor.propagate_in_video(state):
                        if stopped:
                            break
                        ta = time.perf_counter()
                        mask = (logits[0] > 0.0).cpu().numpy()[0]
                        t_infer += time.perf_counter() - ta
                        n_processed += 1

                        k = int(f_idx)
                        g_start = k * stride
                        g_end = min(g_start + stride, total)

                        if keep_masks:
                            all_masks[g_start] = mask

                        if not (save_result or display):
                            continue

                        for gi in range(g_start, g_end):
                            fb = cv2.cvtColor(frames_rgb[gi], cv2.COLOR_RGB2BGR)
                            td = time.perf_counter()
                            self._overlay(fb, mask)
                            cv2.putText(
                                fb, f"{gi + 1}/{total}", (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
                            )
                            t_draw += time.perf_counter() - td
                            n_draw += 1

                            if save_result and writer is not None:
                                tw = time.perf_counter()
                                writer.write(fb)
                                t_write += time.perf_counter() - tw
                                n_write += 1

                            if display and (gi % display_every == 0):
                                cv2.imshow(window, fb)
                                if cv2.waitKey(1) & 0xFF == 27:
                                    info_print("ESC pressed, stop early")
                                    stopped = True
                                    break
                    t_loop = time.perf_counter() - t_loop_start

            info_print("Propagation done")
        finally:
            if state is not None:
                del state
            if writer is not None:
                writer.release()
                info_print(f"Video saved to : {output_video}")
            if display:
                cv2.destroyAllWindows()
            self._clear_cuda()

        t_total = time.perf_counter() - t_start
        n = max(n_processed, 1)

        print("\n" + "=" * 64)
        print("||                     [STATS] 性能统计")
        print("=" * 64)
        print(f"|| 处理帧数        : {total}")
        print(f"|| 抽帧步长        : {stride}   (每 {stride} 帧仅推理 1 次，掩码在组内复用)")
        print(f"|| 实际推理帧数    : {n_processed}")
        print(f"|| 全模型编译      : {'开' if self.vos_optimized else '关'}"
              f"   (predictor={type(self.video_predictor).__name__})")
        print(f"|| 混合精度        : {self.amp_dtype}")
        print(f"|| 内部分辨率      : {self.image_size if self.image_size else 'config 默认(1024)'}")
        print(f"|| 记忆帧数        : {getattr(self, 'num_mem_frames', '默认(7)')}")
        print(f"|| 总耗时          : {t_total:.2f} s   ({total / max(t_total, 1e-6):.2f} FPS 端到端)")
        print(f"||   读视频+抽帧   : {t_decode:.2f} s   ({t_decode / max(total, 1) * 1000:.1f} ms/帧)")
        print(f"||   首帧自动掩码  : {t_first:.2f} s")
        print(f"||   预热(触发编译): {t_warmup:.2f} s   (不含在传播统计内)")
        print(f"||   传播循环总时长: {t_loop:.2f} s   "
              f"({t_loop / max(n_processed, 1) * 1000:.1f} ms/推理帧, "
              f"|| 折算 {t_loop / max(total, 1) * 1000:.1f} ms/原始帧)")
        print(f"||     其中 推理(取mask): {t_infer:.2f} s   ({t_infer / n * 1000:.1f} ms/推理帧)")
        print(f"||     其中 叠加绘制   : {t_draw:.2f} s   "
              f"({t_draw / max(n_draw, 1) * 1000:.1f} ms/帧, 共 {n_draw} 帧)")
        print(f"||     其中 写盘       : {t_write:.2f} s   "
              f"({t_write / max(n_write, 1) * 1000:.1f} ms/帧, 共 {n_write} 帧)")
        print("=" * 64)

        return all_masks

    def process_stream(
        self,
        source=0,
        display=True,
        save_result=False,
        output_video=None,
        reset_interval=30,
        stride=None,
    ):

        stride = max(1, int(stride if stride is not None else self.frame_stride))
        cap = cv2.VideoCapture(source)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        writer = None
        if save_result:
            output_video = output_video or "./camera_result.mp4"
            writer = cv2.VideoWriter(
                output_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
            )

        prev_mask = None  
        idx = 0
        n_infer = 0
        t_infer = t_draw = t_write = 0.0
        t_start = time.perf_counter()
        info_print(
            f"Camera streaming: source={source}, {w}x{h}@{fps:.0f}fps, "
            f"stride={stride}, reset_interval={reset_interval}"
        )
        try:
            while True:
                ret, fb = cap.read()
                if not ret:
                    break

                need_infer = (idx % stride == 0) or (prev_mask is None)
                need_redetect = (idx % reset_interval == 0) or (prev_mask is None)

                if need_infer:
                    frgb = cv2.cvtColor(fb, cv2.COLOR_BGR2RGB)
                    ta = time.perf_counter()
                    if need_redetect:
                        m = self.detect_road(frgb)
                        if m is not None:
                            prev_mask = m.astype(np.float32)
                    elif prev_mask is not None:
                        sp = cv2.resize(prev_mask, (256, 256))
                        with torch.inference_mode(), self._amp_ctx():
                            self.stream_predictor.set_image(frgb)
                            p, _, _ = self.stream_predictor.predict(
                                mask_input=sp[None, None].astype(np.float32),
                                multimask_output=False,
                            )
                        prev_mask = p[0].astype(np.float32)
                    t_infer += time.perf_counter() - ta
                    n_infer += 1

                if prev_mask is not None:
                    td = time.perf_counter()
                    self._overlay(fb, prev_mask > 0.5)
                    t_draw += time.perf_counter() - td

                cv2.putText(
                    fb, f"{idx}  infer:{n_infer}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
                )
                if save_result and writer is not None:
                    tw = time.perf_counter()
                    writer.write(fb)
                    t_write += time.perf_counter() - tw
                if display:
                    cv2.imshow("SAM2 Road Seg", fb)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        info_print("q pressed, stop early")
                        break
                idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()
                info_print(f"video saved to: {output_video}")
            if display:
                cv2.destroyAllWindows()
            self._clear_cuda()

        t_total = time.perf_counter() - t_start
        print("\n" + "=" * 64)
        print("[STREAM STATS] 摄像头实时统计")
        print("=" * 64)
        print(f"处理帧数        : {idx}")
        print(f"实际推理帧数    : {n_infer}   (stride={stride}，中间帧复用 mask)")
        print(f"逐帧推理模型    : {type(self.stream_predictor.model).__name__}"
              f"{'  <- 编译版' if 'VOS' in type(self.stream_predictor.model).__name__ else ''}")
        print(f"混合精度        : {self.amp_dtype}")
        print(f"总耗时          : {t_total:.2f} s   ({idx / max(t_total, 1e-6):.2f} FPS 端到端)")
        print(f"  推理(取mask)  : {t_infer:.2f} s   ({t_infer / max(n_infer, 1) * 1000:.1f} ms/推理帧)")
        print(f"  叠加绘制      : {t_draw:.2f} s   ({t_draw / max(idx, 1) * 1000:.1f} ms/帧)")
        print(f"  写盘          : {t_write:.2f} s   ({t_write / max(idx, 1) * 1000:.1f} ms/帧)")
        print("=" * 64 + "\n")


def SAM2_run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="sam2_hiera_t.yaml")
    ap.add_argument("--ckpt", default="sam2_weight/sam2_hiera_tiny.pt")
    ap.add_argument("--input", default="video/2.mp4")
    ap.add_argument("--output", default="video/2_.mp4")

    ap.add_argument("--vos-optimized", dest="vos_optimized", action="store_true")
    ap.add_argument("--no-vos-optimized", dest="vos_optimized", action="store_false")
    ap.set_defaults(vos_optimized=True)

    ap.add_argument("--image-size", type=int, default=None)
    ap.add_argument("--amp-dtype", choices=["float16", "bfloat16"], default="float16")
    ap.add_argument("--frame-stride", type=int, default=3)
    ap.add_argument("--warmup-frames", type=int, default=3)
    ap.add_argument("--num-mem-frames", type=int, default=4)

    ap.add_argument("--enable-resize", dest="enable_resize", action="store_true")
    ap.add_argument("--no-resize", dest="enable_resize", action="store_false")
    ap.set_defaults(enable_resize=True)
    ap.add_argument("--max-width", type=int, default=480)
    ap.add_argument("--propagate-scale", type=float, default=1.0)
    ap.add_argument("--display", dest="display", action="store_true")
    ap.add_argument("--no-display", dest="display", action="store_false")
    ap.set_defaults(display=True)
    ap.add_argument("--display-every", type=int, default=5)
    ap.add_argument("--keep-masks", action="store_true")

    # Camera streaming
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--source", default="0")
    ap.add_argument("--reset-interval", type=int, default=30)

    args = ap.parse_args()

    seg = SAM2_RoadSegmenter(
        config_path=args.config,
        checkpoint_path=args.ckpt,
        vos_optimized=args.vos_optimized,
        image_size=args.image_size,
        enable_resize=args.enable_resize,
        max_video_width=args.max_width,
        propagate_scale=args.propagate_scale,
        frame_stride=args.frame_stride,
        amp_dtype=args.amp_dtype,
        warmup_frames=args.warmup_frames,
        num_mem_frames=args.num_mem_frames,
    )

    if args.stream:
        source = int(args.source) if args.source.isdigit() else args.source
        seg.process_stream(
            source=source,
            display=True,          
            save_result=False,     
            reset_interval=args.reset_interval,
            stride=args.frame_stride,
        )
    else:
        seg.process_video_streaming(
            input_video=args.input,
            output_video=args.output,
            display=args.display,
            save_result=True,
            display_every=args.display_every,
            keep_masks=args.keep_masks,
        )

if __name__ == "__main__":
    SAM2_run()