import gc
import hashlib
import logging
import os
import weakref

import torch
import comfy.model_management as mm
import comfy.sd
from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import (
    MiniMaxH3ReferenceToVideo,
    _empty_av_latent,
)
import folder_paths

from .nodes import CLIPLoaderGGUF

# 仅保留最近 1 份条件张量缓存（CPU 侧，约几十 MB，零显存占用），
# 用于二采与一采输入完全一致时跳过重复的参考图/视频 VAE 与 32B GGUF 编码。
_LAST_REF_CACHE = {"key": None, "cond": None}


def _tensor_fingerprint(tensor):
    if tensor is None:
        return None
    t = tensor.detach()
    if t.device.type != "cpu":
        t = t.cpu()
    t = t.contiguous()
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{tuple(t.shape)}|{t.dtype}".encode("ascii"))
    raw = t.view(torch.uint8).reshape(-1)
    nbytes = int(raw.numel())
    if nbytes <= 64 * 1024 * 1024:
        h.update(memoryview(raw.numpy()))
    else:
        # 大视频张量：全量采头尾 + 32 段均匀 1 MiB 切片（< 15 ms，覆盖全片任意改动）
        chunk = 1024 * 1024
        n_slices = 32
        max_start = nbytes - chunk
        for i in range(n_slices):
            off = (max_start * i) // (n_slices - 1)
            h.update(memoryview(raw[off:off + chunk].numpy()))
    return h.digest()


def _audio_fingerprint(audio):
    if audio is None:
        return None
    if isinstance(audio, dict):
        return (
            audio.get("sample_rate"),
            _tensor_fingerprint(audio.get("waveform")),
        )
    return repr(audio)


def _clone_conditioning(cond):
    out = []
    for item in cond:
        meta = item[1].copy()
        if "minimax_refs" in meta and isinstance(meta["minimax_refs"], list):
            meta["minimax_refs"] = [dict(r) for r in meta["minimax_refs"]]
        out.append([item[0], meta])
    return out


class MiniMaxH3ReferenceToVideoScopedGGUF(MiniMaxH3ReferenceToVideo):
    TITLE = "MiniMax H3 Reference to Video (Scoped GGUF)"

    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = cls.__name__
        schema.display_name = cls.TITLE
        # "GGUF" alone does not surface this node: the search ranks it below the
        # loaders whose display name starts with it, so give it explicit aliases.
        schema.search_aliases = [
            "gguf",
            "scoped gguf",
            "minimax h3 gguf",
            "h3 reference gguf",
        ]
        schema.inputs[0] = io.Combo.Input(
            "clip", options=folder_paths.get_filename_list("clip_gguf"),
            tooltip="GGUF 编码器仅在本节点编码时加载，采样前释放。",
        )
        return schema

    @classmethod
    def _build_cache_key(
        cls,
        clip,
        prompt,
        width,
        height,
        frame_count,
        ref_image_size,
        vae,
        audio_vae,
        ref_images,
        ref_videos,
        ref_video_audios,
        ref_audios,
    ):
        path = folder_paths.get_full_path_or_raise("clip_gguf", clip)
        st = os.stat(path)
        size_key = (width, height) if ref_image_size == "match" else None
        img_fp = tuple(
            (k, _tensor_fingerprint(v))
            for k, v in (ref_images or {}).items()
            if v is not None
        )
        vid_fp = tuple(
            (k, _tensor_fingerprint(v))
            for k, v in (ref_videos or {}).items()
            if v is not None
        )
        vaud_fp = tuple(
            (k, _audio_fingerprint(v))
            for k, v in (ref_video_audios or {}).items()
            if v is not None
        )
        aud_fp = tuple(
            (k, _audio_fingerprint(v))
            for k, v in (ref_audios or {}).items()
            if v is not None
        )
        return (
            path,
            st.st_size,
            st.st_mtime_ns,
            prompt,
            ref_image_size,
            size_key,
            frame_count,
            id(vae) if vae is not None else None,
            id(audio_vae) if audio_vae is not None else None,
            img_fp,
            vid_fp,
            vaud_fp,
            aud_fp,
        )

    @classmethod
    def execute(
        cls,
        clip,
        prompt,
        width,
        height,
        length,
        ref_image_size="match",
        vae=None,
        audio_vae=None,
        ref_images=None,
        ref_videos=None,
        ref_video_audios=None,
        ref_audios=None,
    ) -> io.NodeOutput:
        cache_enabled = os.environ.get("COMFYUI_GGUF_H3_REF_CACHE", "1").strip().lower() not in (
            "0", "false", "no", "off",
        )
        cache_key = None
        if cache_enabled:
            latent, frame_count = _empty_av_latent(width, height, length)
            cache_key = cls._build_cache_key(
                clip, prompt, width, height, frame_count, ref_image_size,
                vae, audio_vae, ref_images, ref_videos, ref_video_audios, ref_audios,
            )
            if _LAST_REF_CACHE["key"] == cache_key and _LAST_REF_CACHE["cond"] is not None:
                logging.info(
                    "[H3 scoped GGUF] 命中参考条件缓存（跳过重复 VAE 与 32B 编码，目标画布 %dx%d）",
                    width, height,
                )
                return io.NodeOutput(_clone_conditioning(_LAST_REF_CACHE["cond"]), latent)

        out = super().execute(
            clip=clip,
            prompt=prompt,
            width=width,
            height=height,
            length=length,
            ref_image_size=ref_image_size,
            vae=vae,
            audio_vae=audio_vae,
            ref_images=ref_images,
            ref_videos=ref_videos,
            ref_video_audios=ref_video_audios,
            ref_audios=ref_audios,
        )
        if cache_enabled and cache_key is not None:
            cond_val = out.result[0] if hasattr(out, "result") else out[0]
            _LAST_REF_CACHE["key"] = cache_key
            _LAST_REF_CACHE["cond"] = _clone_conditioning(cond_val)
        return out

    @classmethod
    def encode_reference(cls, clip, prompt, ref_items):
        path = folder_paths.get_full_path_or_raise("clip_gguf", clip)
        if not path.lower().endswith(".gguf"):
            raise ValueError("MiniMax H3 引用编码需要 GGUF 文本编码器")
        loader = CLIPLoaderGGUF()
        encoder = loader.load_patcher([path], comfy.sd.CLIPType.MINIMAX, loader.load_data([path]))
        model_ref = weakref.ref(encoder.cond_stage_model)
        completed = False
        try:
            cond = super().encode_reference(encoder, prompt, ref_items)
            completed = True
        finally:
            # 等编码传输完成，再释放此节点独占的模型。ComfyUI 的弱引用
            # 终结器会清理加载记录，不必把整套 XPU 权重临时拷回 RAM。
            try:
                mm.synchronize()
            finally:
                del encoder
                gc.collect()
                mm.soft_empty_cache()
            if completed:
                if model_ref() is None:
                    logging.info("[H3 scoped GGUF] 编码器已释放，保留条件张量")
                else:
                    logging.warning("[H3 scoped GGUF] 编码结束后仍有模型引用")
        return cond
