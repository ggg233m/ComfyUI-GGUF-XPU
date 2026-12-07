import gc
import hashlib
import itertools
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
# Single-slot cache holding (key, conditioning) as one tuple: reading the two
# fields separately is a TOCTOU race that can hand a reader the conditioning of
# a different key. One atomic tuple reference cannot.
_LAST_REF_CACHE = [None]   # [(key, cond)] or [None]

# Cache-key identity for VAE objects: a WeakKeyDictionary plus a monotonic
# counter, so a token is handed out once and never recycled (see _object_token).
_OBJECT_TOKENS = weakref.WeakKeyDictionary()
_OBJECT_TOKEN_COUNTER = itertools.count(1)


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
    # Hash every byte. An earlier version sampled 32 evenly spaced 1 MiB slices
    # and claimed that covered the whole tensor; it does not - at 4 GiB the
    # slices sit 132 MiB apart, so 99.2% of the buffer was unchecked and an
    # edit landing in a gap silently reused stale conditioning. blake2b runs at
    # roughly 1 GB/s, so a 4 GiB reference video costs a few seconds once;
    # _fingerprint_cached keeps that to a single pass per tensor object.
    h.update(memoryview(raw.numpy()))
    return h.digest()


def _fingerprint_cached(tensor):
    """_tensor_fingerprint memoised on the tensor object.

    Hashing a multi-GiB reference video is affordable once but not on every
    execute() of a two-pass workflow. The memo lives on the tensor itself, so it
    dies with the tensor and can never outlive the data it describes, and it is
    keyed on _version so an in-place edit to the same tensor (an upstream node
    resizing or overwriting a cached IMAGE) re-hashes instead of reusing the
    fingerprint of the old contents.

    Only tensors with a version counter are memoised. Measured here, blake2b
    runs at about 450 MiB/s, so a 370 MiB reference video costs ~0.8 s per pass
    and ~0.01 ms on a memo hit. Inference tensors pay that per execute(), which
    is the price of not being able to detect an edit at all; ordinary tensors
    pay it once.
    """
    if tensor is None:
        return None
    # Inference tensors (created under torch.inference_mode, which is how
    # ComfyUI runs every node) do not track a version counter, so there is no
    # way to tell whether their contents changed since the last call. Caching
    # the digest on one would freeze it at the first value it ever had, and a
    # later node editing that IMAGE in place - which inference mode allows -
    # would silently reuse the old fingerprint and return stale conditioning.
    # Hash them on every call instead: the memo below only covers tensors whose
    # version counter actually proves the contents did not change.
    try:
        version = tensor._version
    except RuntimeError:
        return _tensor_fingerprint(tensor)
    cached = getattr(tensor, "_gguf_fp", None)
    if cached is not None and cached[0] == version:
        return cached[1]
    digest = _tensor_fingerprint(tensor)
    try:
        tensor._gguf_fp = (version, digest)
    except Exception:
        pass
    return digest


def _object_token(obj):
    """Monotonic per-object id for cache keys - never reused.

    id() is unsafe here: once the VAE is unloaded and collected CPython reuses
    the address, so a freshly built VAE can collide with a stale entry and the
    cache hands back conditioning from the old encoder. A sentinel object() has
    the same flaw one level down, because its own id is recycled too.

    A WeakKeyDictionary maps each live object to a counter value, so a value is
    only ever handed out once. The entry disappears with the object, and the
    next object gets the next integer, which cannot collide with a key still
    sitting in _LAST_REF_CACHE.

    Returns None when no stable identity exists, and the caller then skips the
    cache rather than risk a collision:

      * unhashable objects - WeakKeyDictionary cannot key on them, and falling
        back to id() would reintroduce the reuse this function prevents;
      * objects that cannot be weakly referenced - same reason.

    Known limitation: WeakKeyDictionary keys on equality, not identity, so two
    distinct objects that define __eq__/__hash__ to compare equal share a token.
    comfy.sd.VAE defines neither and therefore compares by identity, so this
    does not arise in practice; a value-semantics object substituted for it
    would be treated as the same encoder, which can only ever cause a cache hit
    between objects the program itself considers interchangeable.
    """
    if obj is None:
        return None
    try:
        return _OBJECT_TOKENS[obj]
    except KeyError:
        pass
    except TypeError:
        # Unhashable, so it cannot be tracked by identity. Returning id() would
        # reintroduce the very reuse this function exists to prevent, so signal
        # "no stable identity" and let the caller skip caching instead.
        return None
    token = next(_OBJECT_TOKEN_COUNTER)
    try:
        _OBJECT_TOKENS[obj] = token
    except TypeError:
        return None
    return token


def _audio_fingerprint(audio):
    """Identity of an AUDIO value, hashing the waveform rather than its repr.

    ComfyUI's AUDIO is always {"waveform": tensor, "sample_rate": int}, so the
    dict branch is the real path. The fallback used to be repr(audio), which for
    most objects is the class name plus an address - two different waveforms
    could share a fingerprint and reuse stale conditioning. Prefer an attribute
    the object exposes; only fall back to repr when there is nothing to hash,
    and include the length so two same-class objects do not collide for free.
    """
    if audio is None:
        return None
    if isinstance(audio, dict):
        return (
            audio.get("sample_rate"),
            _fingerprint_cached(audio.get("waveform")),
        )
    waveform = getattr(audio, "waveform", None)
    if waveform is not None:
        return (
            getattr(audio, "sample_rate", None),
            _fingerprint_cached(waveform),
        )
    return (type(audio).__name__, repr(audio))


def _clone_conditioning(cond):
    """Copy a conditioning list deeply enough that the cache cannot be mutated.

    The tensors themselves are shared on purpose: cloning a reference latent
    would duplicate tens of megabytes per execute() for no benefit, and nothing
    downstream writes to them in place. What must not be shared is the
    structure - the outer list, each meta dict, and each minimax_refs entry -
    because a later node is free to attach keys or reorder those.
    """
    out = []
    for item in cond:
        meta = item[1].copy()
        if "minimax_refs" in meta and isinstance(meta["minimax_refs"], list):
            meta["minimax_refs"] = [dict(r) for r in meta["minimax_refs"]]
        out.append([item[0], meta])
    return out


class _ScopedGGUFClip:
    """A stand-in for a CLIP object that owns the GGUF encoder for one encode.

    Upstream execute() calls clip.tokenize(...) and then
    clip.encode_from_tokens_scheduled(...) as two separate statements, so the
    encoder has to stay alive across both. Holding it here keeps that lifetime
    explicit and lets us release it deterministically afterwards, instead of
    leaving a 32B text encoder resident for the rest of the graph.

    Only the two methods upstream actually calls are implemented; anything else
    is forwarded so a future upstream change fails loudly rather than silently.
    """

    def __init__(self, path):
        self._path = path
        self._encoder = None
        self._model_ref = None

    def _load(self):
        loader = CLIPLoaderGGUF()
        encoder = loader.load_patcher(
            [self._path], comfy.sd.CLIPType.MINIMAX, loader.load_data([self._path]))
        self._encoder = encoder
        self._model_ref = weakref.ref(encoder.cond_stage_model)
        return encoder

    def tokenize(self, prompt, **kwargs):
        return self._load().tokenize(prompt, **kwargs)

    def encode_from_tokens_scheduled(self, tokens, **kwargs):
        encoder = self._encoder
        if encoder is None:
            raise RuntimeError("encode_from_tokens_scheduled called before tokenize")
        completed = False
        try:
            cond = encoder.encode_from_tokens_scheduled(tokens, **kwargs)
            completed = True
        finally:
            # Wait for the transfer to land before dropping the model: ComfyUI's
            # weakref finaliser then cleans the load record without copying the
            # XPU weights back to host RAM.
            try:
                mm.synchronize()
            finally:
                self._encoder = None
                del encoder
                gc.collect()
                mm.soft_empty_cache()
            if completed:
                if self._model_ref is not None and self._model_ref() is None:
                    logging.info("[H3 scoped GGUF] encoder released, conditioning kept")
                else:
                    logging.warning("[H3 scoped GGUF] a model reference survived the encode")
        return cond

    def __getattr__(self, name):
        encoder = self._encoder
        if encoder is None:
            raise AttributeError(
                f"{type(self).__name__} has no {name!r} before tokenize(); "
                "upstream execute() called an unexpected CLIP method")
        return getattr(encoder, name)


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
        length,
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
            (k, _fingerprint_cached(v))
            for k, v in (ref_images or {}).items()
            if v is not None
        )
        vid_fp = tuple(
            (k, _fingerprint_cached(v))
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
        # `length` is part of the key even though the latent only depends on
        # frame_count: several requested lengths snap onto the same frame grid,
        # and reusing a cached conditioning across them would hand back a result
        # for a different requested duration.
        #
        # A None token means the object has no stable identity (unhashable or
        # not weak-referenceable), so a key built from it could collide. Skip
        # caching entirely rather than risk returning stale conditioning.
        vae_token = _object_token(vae)
        audio_vae_token = _object_token(audio_vae)
        if vae is not None and vae_token is None:
            return None
        if audio_vae is not None and audio_vae_token is None:
            return None
        return (
            path,
            st.st_size,
            st.st_mtime_ns,
            prompt,
            ref_image_size,
            size_key,
            length,
            frame_count,
            vae_token,
            audio_vae_token,
            img_fp,
            vid_fp,
            vaud_fp,
            aud_fp,
        )

    @classmethod
    def execute(cls, clip, prompt, width, height, length, ref_image_size="match",
                vae=None, audio_vae=None, ref_images=None, ref_videos=None,
                ref_video_audios=None, ref_audios=None) -> io.NodeOutput:
        """Same as upstream, but the encoder is scoped to this node.

        Upstream takes a CLIP object, so a 32B GGUF encoder has to be loaded up
        front and stays resident through sampling. Here `clip` is a filename and
        _ScopedGGUFClip loads the encoder on first use, then releases it once the
        conditioning is produced - before any sampling happens.

        The reference-conditioning cache sits on top: a second pass with identical
        inputs skips both the VAE encode and the text encode entirely.
        """
        cache_enabled = os.environ.get("COMFYUI_GGUF_H3_REF_CACHE", "1").strip().lower() not in (
            "0", "false", "no", "off",
        )
        cache_key = None
        if cache_enabled:
            latent, frame_count = _empty_av_latent(width, height, length)
            cache_key = cls._build_cache_key(
                clip, prompt, width, height, length, frame_count, ref_image_size,
                vae, audio_vae, ref_images, ref_videos, ref_video_audios, ref_audios,
            )
            if cache_key is None:
                cache_enabled = False
            else:
                # One read, so a concurrent writer cannot swap the entry between
                # the key check and the conditioning read.
                entry = _LAST_REF_CACHE[0]
                if entry is not None and entry[0] == cache_key:
                    logging.info(
                        "[H3 scoped GGUF] reference cache hit (skipped VAE + 32B encode, %dx%d)",
                        width, height,
                    )
                    return io.NodeOutput(_clone_conditioning(entry[1]), latent)

        path = folder_paths.get_full_path_or_raise("clip_gguf", clip)
        if not path.lower().endswith(".gguf"):
            raise ValueError("MiniMax H3 reference encoding needs a GGUF text encoder")

        out = super().execute(
            clip=_ScopedGGUFClip(path),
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
            _LAST_REF_CACHE[0] = (cache_key, _clone_conditioning(cond_val))
        return out