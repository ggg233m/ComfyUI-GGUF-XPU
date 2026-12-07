# (c) City96 || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
import os
import torch
import logging
import inspect
import collections

import nodes
import comfy.sd
import comfy.lora
import comfy.float
import comfy.utils
import comfy.model_patcher
import comfy.model_management
import folder_paths

from .ops import GGMLOps, GGMLTensor, move_patch_to_device
from .loader import gguf_sd_loader, gguf_clip_loader
from .dequant import is_quantized, is_torch_compatible

def update_folder_names_and_paths(key, targets=[]):
    # check for existing key
    base = folder_paths.folder_names_and_paths.get(key, ([], {}))
    base = base[0] if isinstance(base[0], (list, set, tuple)) else []
    # find base key & add w/ fallback, sanity check + warning
    target = next((x for x in targets if x in folder_paths.folder_names_and_paths), targets[0])
    orig, _ = folder_paths.folder_names_and_paths.get(target, ([], {}))
    folder_paths.folder_names_and_paths[key] = (orig or base, {".gguf"})
    if base and base != orig:
        logging.warning(f"Unknown file list already present on key {key}: {base}")

# Add a custom keys for files ending in .gguf
update_folder_names_and_paths("unet_gguf", ["diffusion_models", "unet"])
update_folder_names_and_paths("clip_gguf", ["text_encoders", "clip"])

def _detach_cpu_mmap_module(module, offload_device):
    """Detach mmap-backed CPU weights directly in RAM without bouncing through GPU VRAM."""
    for name, param in list(module._parameters.items()):
        if param is None or param.device != offload_device:
            continue
        raw = torch.Tensor.clone(torch.Tensor._make_subclass(torch.Tensor, param, False))
        if isinstance(param, GGMLTensor):
            raw = GGMLTensor(
                raw,
                tensor_type=getattr(param, "tensor_type", None),
                tensor_shape=getattr(param, "tensor_shape", raw.shape),
                patches=getattr(param, "patches", []).copy(),
            )
        module._parameters[name] = torch.nn.Parameter(raw, requires_grad=param.requires_grad)
    for name, buf in list(module._buffers.items()):
        if buf is None or buf.device != offload_device:
            continue
        raw = torch.Tensor.clone(torch.Tensor._make_subclass(torch.Tensor, buf, False))
        if isinstance(buf, GGMLTensor):
            raw = GGMLTensor(
                raw,
                tensor_type=getattr(buf, "tensor_type", None),
                tensor_shape=getattr(buf, "tensor_shape", raw.shape),
                patches=getattr(buf, "patches", []).copy(),
            )
        module._buffers[name] = raw


class GGUFModelPatcher(comfy.model_patcher.ModelPatcher):
    patch_on_device = False

    def patch_weight_to_device(self, key, device_to=None, inplace_update=False):
        if key not in self.patches:
            return
        weight = comfy.utils.get_attr(self.model, key)

        patches = self.patches[key]
        if is_quantized(weight):
            out_weight = weight.to(device_to)
            patches = move_patch_to_device(patches, self.load_device if self.patch_on_device else self.offload_device)
            # TODO: do we ever have legitimate duplicate patches? (i.e. patch on top of patched weight)
            out_weight.patches = [(patches, key)]
        else:
            inplace_update = self.weight_inplace_update or inplace_update
            if key not in self.backup:
                self.backup[key] = collections.namedtuple('Dimension', ['weight', 'inplace_update'])(
                    weight.to(device=self.offload_device, copy=inplace_update), inplace_update
                )

            if device_to is not None:
                temp_weight = comfy.model_management.cast_to_device(weight, device_to, torch.float32, copy=True)
            else:
                temp_weight = weight.to(torch.float32, copy=True)

            out_weight = comfy.lora.calculate_weight(patches, temp_weight, key)
            out_weight = comfy.float.stochastic_rounding(out_weight, weight.dtype)

        if inplace_update:
            comfy.utils.copy_to_param(self.model, key, out_weight)
        else:
            comfy.utils.set_attr_param(self.model, key, out_weight)

    def unpatch_model(self, device_to=None, unpatch_weights=True):
        if unpatch_weights:
            for p in self.model.parameters():
                if is_torch_compatible(p):
                    continue
                patches = getattr(p, "patches", [])
                if len(patches) > 0:
                    p.patches = []
        # TODO: Find another way to not unload after patches
        return super().unpatch_model(device_to=device_to, unpatch_weights=unpatch_weights)


    def pin_weight_to_device(self, key):
        op_key = key.rsplit('.', 1)[0]
        if not self.mmap_released and op_key in self.named_modules_to_munmap:
            mod = self.named_modules_to_munmap[op_key]
            if getattr(self.offload_device, "type", None) == "cpu":
                _detach_cpu_mmap_module(mod, self.offload_device)
            else:
                mod.to(self.load_device).to(self.offload_device)
            del self.named_modules_to_munmap[op_key]
        super().pin_weight_to_device(key)

    mmap_released = False
    named_modules_to_munmap = {}

    def _load_list(self, for_dynamic=False, default_device=None):
        loading = super()._load_list(for_dynamic=for_dynamic, default_device=default_device)
        if (
            for_dynamic
            or not loading
            or getattr(self.offload_device, "type", None) != "cpu"
            or os.environ.get("COMFYUI_GGUF_TE_RESIDENCY_OPT", "1").strip().lower() in ("0", "false", "no", "off")
        ):
            return loading

        # VLM 文本编码器（如 Qwen3-VL-32B）：
        # 1) 巨型反量化词表（embed_tokens，~1.5 GB）全流程只查 1 次表，留 CPU 行查即可，腾出显存；
        # 2) 视觉分支（.visual.，~736 MB）会连跑 11+ 遍，优先装入显存避免反复 PCIe 搬运。
        def _is_visual_name(name):
            return ".visual." in name or name.startswith("visual.")

        visual_mem = sum(x[1] for x in loading if _is_visual_name(x[2]))
        has_visual = 0 < visual_mem < 2 * 1024 ** 3
        has_large_embed = False
        out = []
        visual_boost = 1 << 28  # 256 MiB：高于单层 LLM 线性层，但远小于总显存预算
        for item in loading:
            module_offload_mem, module_mem, name, mod, params = item
            if (
                isinstance(mod, torch.nn.Embedding)
                and module_mem >= 256 * 1024 * 1024
                and mod.weight is not None
                and mod.weight.device.type == "cpu"
                and not is_quantized(mod.weight)
                and f"{name}.weight" not in self.patches
                and not getattr(mod.weight, "patches", None)
            ):
                has_large_embed = True
                # 该词表已在 loader.py 中反量化为匿名 CPU 张量，非 mmap 映射，无需 munmap 拷贝
                self.named_modules_to_munmap.pop(name, None)
                continue
            if has_visual and _is_visual_name(name):
                out.append((module_offload_mem + visual_boost, module_mem, name, mod, params))
            else:
                out.append(item)

        if has_large_embed or has_visual:
            logging.info(
                "[ComfyUI-GGUF] TE residency opt: keep_cpu_embed=%s, prioritize_visual=%s (visual=%.1f MiB)",
                has_large_embed, has_visual, visual_mem / (1024 ** 2),
            )
        return out

    def load(self, *args, force_patch_weights=False, **kwargs):
        if not self.mmap_released:
            self.named_modules_to_munmap = dict(self.model.named_modules())

        # always call `patch_weight_to_device` even for lowvram
        super().load(*args, force_patch_weights=True, **kwargs)

        # make sure nothing stays linked to mmap after first load
        if not self.mmap_released:
            linked = []
            if kwargs.get("lowvram_model_memory", 0) > 0:
                for n, m in self.named_modules_to_munmap.items():
                    if hasattr(m, "weight"):
                        device = getattr(m.weight, "device", None)
                        if device == self.offload_device:
                            linked.append((n, m))
                            continue
                    if hasattr(m, "bias"):
                        device = getattr(m.bias, "device", None)
                        if device == self.offload_device:
                            linked.append((n, m))
                            continue
            if linked and self.load_device != self.offload_device:
                logging.info(f"Attempting to release mmap ({len(linked)})")
                if getattr(self.offload_device, "type", None) == "cpu":
                    for n, m in linked:
                        _detach_cpu_mmap_module(m, self.offload_device)
                else:
                    for n, m in linked:
                        # TODO: possible to OOM, find better way to detach
                        m.to(self.load_device).to(self.offload_device)
            self.mmap_released = True
            self.named_modules_to_munmap = {}

    def clone(self, *args, **kwargs):
        src_cls = self.__class__
        self.__class__ = GGUFModelPatcher
        n = super().clone(*args, **kwargs)
        n.__class__ = GGUFModelPatcher
        self.__class__ = src_cls
        # GGUF specific clone values below
        n.patch_on_device = getattr(self, "patch_on_device", False)
        n.mmap_released = getattr(self, "mmap_released", False)
        if src_cls != GGUFModelPatcher:
            n.size = 0 # force recalc
        return n

class UnetLoaderGGUF:
    @classmethod
    def INPUT_TYPES(s):
        unet_names = [x for x in folder_paths.get_filename_list("unet_gguf")]
        return {
            "required": {
                "unet_name": (unet_names,),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"
    CATEGORY = "bootleg"
    TITLE = "Unet Loader (GGUF)"

    def load_unet(self, unet_name, dequant_dtype=None, patch_dtype=None, patch_on_device=None):
        ops = GGMLOps()

        if dequant_dtype in ("default", None):
            ops.Linear.dequant_dtype = None
        elif dequant_dtype in ["target"]:
            ops.Linear.dequant_dtype = dequant_dtype
        else:
            ops.Linear.dequant_dtype = getattr(torch, dequant_dtype)

        if patch_dtype in ("default", None):
            ops.Linear.patch_dtype = None
        elif patch_dtype in ["target"]:
            ops.Linear.patch_dtype = patch_dtype
        else:
            ops.Linear.patch_dtype = getattr(torch, patch_dtype)

        # init model
        unet_path = folder_paths.get_full_path("unet", unet_name)
        sd, extra = gguf_sd_loader(unet_path)

        kwargs = {}
        valid_params = inspect.signature(comfy.sd.load_diffusion_model_state_dict).parameters
        if "metadata" in valid_params:
            kwargs["metadata"] = extra.get("metadata", {})

        model = comfy.sd.load_diffusion_model_state_dict(
            sd, model_options={"custom_operations": ops}, **kwargs,
        )
        if model is None:
            logging.error("ERROR UNSUPPORTED UNET {}".format(unet_path))
            raise RuntimeError("ERROR: Could not detect model type of: {}".format(unet_path))
        model = GGUFModelPatcher.clone(model)
        model.patch_on_device = patch_on_device
        return (model,)

class UnetLoaderGGUFAdvanced(UnetLoaderGGUF):
    @classmethod
    def INPUT_TYPES(s):
        unet_names = [x for x in folder_paths.get_filename_list("unet_gguf")]
        return {
            "required": {
                "unet_name": (unet_names,),
                "dequant_dtype": (["default", "target", "float32", "float16", "bfloat16"], {"default": "default"}),
                "patch_dtype": (["default", "target", "float32", "float16", "bfloat16"], {"default": "default"}),
                "patch_on_device": ("BOOLEAN", {"default": False}),
            }
        }
    TITLE = "Unet Loader (GGUF/Advanced)"

def _reload_gguf_clip_patcher(clip_paths, clip_type, disable_dynamic=False):
    """Rebuild a GGUF text-encoder patcher straight from disk.

    Used as ``ModelPatcher.cached_patcher_init``. ClipProj's hard free drops
    the weight storage so the OS can reclaim it; this factory is how the
    weights come back on the next encode.
    """
    loader = CLIPLoaderGGUF()
    clip = loader.load_patcher(clip_paths, clip_type, loader.load_data(clip_paths))
    return clip.patcher


_TE_CAP_ENV = "COMFY_TE_VRAM_CAP_GB"
# Above this an encoder cannot leave room for activations on a 16 GB card, so an
# unset cap means the pass spills into shared memory.
_LARGE_ENCODER_BYTES = 12 * 1024 ** 3


def _report_te_cap(ckpt_paths):
    """Log the encoder VRAM cap, and warn when a large encoder has none.

    The cap lives in an environment variable rather than a node input: the value
    is a property of the machine, not of the workflow, and the load itself
    happens in load_models_gpu() after this node has returned, so a widget here
    could not reach it. Staying silent would leave the symptom - a slow encoder
    pass - with no pointer to the cause.
    """
    cap = os.environ.get(_TE_CAP_ENV, "").strip()
    try:
        total = sum(os.path.getsize(x) for x in ckpt_paths if x and os.path.exists(x))
    except OSError:
        total = 0
    if cap:
        logging.info("[ComfyUI-GGUF] %s=%s (encoder %.0f MB)", _TE_CAP_ENV, cap, total / (1024 ** 2))
        return
    if total > _LARGE_ENCODER_BYTES:
        logging.warning(
            "[ComfyUI-GGUF] %.0f MB text encoder with %s unset: it will try to keep the "
            "whole weight set resident and leave no room for activations, which roughly "
            "doubles the encoder pass. Set %s to about 10 on a 16 GB card - see "
            "ComfyUI-OmniXPU/docs/INSTALL.md for the measured sweep.",
            total / (1024 ** 2), _TE_CAP_ENV, _TE_CAP_ENV,
        )


class CLIPLoaderGGUF:
    @classmethod
    def INPUT_TYPES(s):
        base = nodes.CLIPLoader.INPUT_TYPES()
        return {
            "required": {
                "clip_name": (s.get_filename_list(),),
                "type": base["required"]["type"],
            }
        }

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load_clip"
    CATEGORY = "bootleg"
    TITLE = "CLIPLoader (GGUF)"

    @classmethod
    def get_filename_list(s):
        files = []
        files += folder_paths.get_filename_list("clip")
        files += folder_paths.get_filename_list("clip_gguf")
        return sorted(files)

    def load_data(self, ckpt_paths):
        clip_data = []
        for p in ckpt_paths:
            if p.endswith(".gguf"):
                sd = gguf_clip_loader(p)
            else:
                sd = comfy.utils.load_torch_file(p, safe_load=True)
                if "scaled_fp8" in sd: # NOTE: Scaled FP8 would require different custom ops, but only one can be active
                    raise NotImplementedError(f"Mixing scaled FP8 with GGUF is not supported! Use regular CLIP loader or switch model(s)\n({p})")
            clip_data.append(sd)
        return clip_data

    def load_patcher(self, clip_paths, clip_type, clip_data):
        clip = comfy.sd.load_text_encoder_state_dicts(
            clip_type = clip_type,
            state_dicts = clip_data,
            model_options = {
                "custom_operations": GGMLOps,
                "initial_device": comfy.model_management.text_encoder_offload_device()
            },
            embedding_directory = folder_paths.get_folder_paths("embeddings"),
        )
        clip.patcher = GGUFModelPatcher.clone(clip.patcher)
        # Register a disk-backed reload factory so a hard-freed encoder can be
        # rebuilt from the GGUF file instead of being resurrected from empty
        # storage. ClipProj's hard free drops the weight storage to return the
        # RAM to the OS; without this factory ComfyUI has no way to bring the
        # weights back and the next encode silently uses garbage.
        clip.patcher.cached_patcher_init = (
            _reload_gguf_clip_patcher,
            (clip_paths, clip_type),
        )
        return clip

    def load_clip(self, clip_name, type="stable_diffusion"):
        clip_path = folder_paths.get_full_path("clip", clip_name)
        _report_te_cap([clip_path])
        clip_type = getattr(comfy.sd.CLIPType, type.upper(), comfy.sd.CLIPType.STABLE_DIFFUSION)
        return (self.load_patcher([clip_path], clip_type, self.load_data([clip_path])),)

class DualCLIPLoaderGGUF(CLIPLoaderGGUF):
    @classmethod
    def INPUT_TYPES(s):
        base = nodes.DualCLIPLoader.INPUT_TYPES()
        file_options = (s.get_filename_list(), )
        return {
            "required": {
                "clip_name1": file_options,
                "clip_name2": file_options,
                "type": base["required"]["type"],
            }
        }

    TITLE = "DualCLIPLoader (GGUF)"

    def load_clip(self, clip_name1, clip_name2, type):
        clip_path1 = folder_paths.get_full_path("clip", clip_name1)
        clip_path2 = folder_paths.get_full_path("clip", clip_name2)
        clip_paths = (clip_path1, clip_path2)
        _report_te_cap(clip_paths)
        clip_type = getattr(comfy.sd.CLIPType, type.upper(), comfy.sd.CLIPType.STABLE_DIFFUSION)
        return (self.load_patcher(clip_paths, clip_type, self.load_data(clip_paths)),)

class TripleCLIPLoaderGGUF(CLIPLoaderGGUF):
    @classmethod
    def INPUT_TYPES(s):
        file_options = (s.get_filename_list(), )
        return {
            "required": {
                "clip_name1": file_options,
                "clip_name2": file_options,
                "clip_name3": file_options,
            }
        }

    TITLE = "TripleCLIPLoader (GGUF)"

    def load_clip(self, clip_name1, clip_name2, clip_name3, type="sd3"):
        clip_path1 = folder_paths.get_full_path("clip", clip_name1)
        clip_path2 = folder_paths.get_full_path("clip", clip_name2)
        clip_path3 = folder_paths.get_full_path("clip", clip_name3)
        clip_paths = (clip_path1, clip_path2, clip_path3)
        _report_te_cap(clip_paths)
        clip_type = getattr(comfy.sd.CLIPType, type.upper(), comfy.sd.CLIPType.STABLE_DIFFUSION)
        return (self.load_patcher(clip_paths, clip_type, self.load_data(clip_paths)),)

class QuadrupleCLIPLoaderGGUF(CLIPLoaderGGUF):
    @classmethod
    def INPUT_TYPES(s):
        file_options = (s.get_filename_list(), )
        return {
            "required": {
            "clip_name1": file_options,
            "clip_name2": file_options,
            "clip_name3": file_options,
            "clip_name4": file_options,
        }
    }

    TITLE = "QuadrupleCLIPLoader (GGUF)"

    def load_clip(self, clip_name1, clip_name2, clip_name3, clip_name4, type="stable_diffusion"):
        clip_path1 = folder_paths.get_full_path("clip", clip_name1)
        clip_path2 = folder_paths.get_full_path("clip", clip_name2)
        clip_path3 = folder_paths.get_full_path("clip", clip_name3)
        clip_path4 = folder_paths.get_full_path("clip", clip_name4)
        clip_paths = (clip_path1, clip_path2, clip_path3, clip_path4)
        _report_te_cap(clip_paths)
        clip_type = getattr(comfy.sd.CLIPType, type.upper(), comfy.sd.CLIPType.STABLE_DIFFUSION)
        return (self.load_patcher(clip_paths, clip_type, self.load_data(clip_paths)),)

class UnloadTextEncoderGGUF:
    """Release a loaded GGUF text encoder and reclaim its memory.

    ComfyUI keeps a model resident until something else needs the VRAM, so a
    14.6 GB encoder that was only needed for one conditioning pass sits in the
    card - and in RAM - for the rest of the graph. Dropping it explicitly costs
    a reload if it is used again, which is why it is opt-in rather than
    automatic.

    Two modes:
      aggressive=False  evict from VRAM, keep the CLIP object usable. The next
                        encode reloads transparently; RAM may still hold the
                        mmap-backed weights.
      aggressive=True   also drop the reference, so gc can free the weights and
                        the RAM with them. The returned clip is None - nothing
                        downstream may use it.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "clip": ("CLIP",),
                "aggressive": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Also drop the CLIP reference so the weights leave RAM. "
                               "The clip cannot be used afterwards; the output is None.",
                }),
            }
        }

    RETURN_TYPES = ("CLIP",)
    RETURN_NAMES = ("clip",)
    FUNCTION = "unload"
    CATEGORY = "bootleg"
    TITLE = "Unload Text Encoder (GGUF)"
    DESCRIPTION = "Release a GGUF text encoder to reclaim VRAM (and optionally RAM)."

    def unload(self, clip, aggressive=False):
        import gc
        import sys as _sys
        import comfy.model_management as mm

        # Wait for any in-flight transfer before dropping anything, otherwise the
        # last copy can land after the buffers are gone.
        mm.synchronize()

        # ComfyUI caches node outputs, so two branches that both consume this
        # loader receive the *same* CLIP object. Aggressive mode detaches the
        # model from that object, which would break every other consumer - so
        # refuse unless this call is provably the only one holding it.
        #
        # Reference count accounting: clip (argument), the caller's own binding,
        # this frame, and getrefcount's own temporary. Anything beyond that means
        # another branch still points at the object.
        if aggressive:
            _raw = _sys.getrefcount(clip)
            refs = _raw - 4
            if refs > 0:
                raise ValueError(
                    "Unload Text Encoder (GGUF): this CLIP is still referenced by "
                    f"{refs} other branch(es). Aggressive unload would leave them "
                    "holding a detached clip. Either connect aggressive=False, or "
                    "make sure every other consumer of this CLIP has already run."
                )

        # Find the load records that belong to this clip. cond_stage_model is the
        # model the record wraps, so identity comparison is enough.
        target = getattr(clip, "cond_stage_model", None)
        evicted = 0
        for lm in list(mm.current_loaded_models):
            inner = getattr(lm.model, "model", None)
            if target is not None and inner is not target:
                continue
            if target is None:
                name = type(inner).__name__
                if "TEModel" not in name and "ClipModel" not in name:
                    continue
            mm.current_loaded_models.remove(lm)
            try:
                lm.model_unload(lm.model.loaded_size())
            except Exception as exc:
                logging.warning("[ComfyUI-GGUF] unload failed for %s: %s",
                                type(inner).__name__, exc)
            evicted += 1

        if aggressive:
            # Only reached when this call is the sole holder, so detaching cannot
            # strand anyone. Dropping the patcher is what lets gc reclaim the
            # weights; without it the CLIP object keeps the model alive and only
            # the VRAM copy goes away.
            try:
                clip.patcher = None
            except Exception:
                pass
            gc.collect()
            mm.soft_empty_cache()
            gc.collect()
            logging.info("[ComfyUI-GGUF] text encoder released (aggressive): "
                         "%d load record(s), weights dropped", evicted)
            return (None,)

        gc.collect()
        mm.soft_empty_cache()
        logging.info("[ComfyUI-GGUF] text encoder evicted from VRAM: "
                     "%d load record(s); reloads on next use", evicted)
        return (clip,)

NODE_CLASS_MAPPINGS = {
    "UnetLoaderGGUF": UnetLoaderGGUF,
    "CLIPLoaderGGUF": CLIPLoaderGGUF,
    "DualCLIPLoaderGGUF": DualCLIPLoaderGGUF,
    "TripleCLIPLoaderGGUF": TripleCLIPLoaderGGUF,
    "QuadrupleCLIPLoaderGGUF": QuadrupleCLIPLoaderGGUF,
    "UnetLoaderGGUFAdvanced": UnetLoaderGGUFAdvanced,
    "UnloadTextEncoderGGUF": UnloadTextEncoderGGUF,
}

