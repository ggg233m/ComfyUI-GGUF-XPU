import logging

# only import if running as a custom node
try:
    import comfy.utils
except ImportError:
    pass
else:
    from .nodes import NODE_CLASS_MAPPINGS
    try:
        from .h3_reference import MiniMaxH3ReferenceToVideoScopedGGUF
    except ImportError as _h3_exc:
        # 较旧的 ComfyUI 没有 H3 引用节点，保留普通 GGUF 加载器。
        # 但如果是本模块自身的错误，静默会让人以为节点丢了，所以记一条。
        logging.warning("ComfyUI-GGUF: H3 reference node unavailable: %s", _h3_exc)
    else:
        NODE_CLASS_MAPPINGS[MiniMaxH3ReferenceToVideoScopedGGUF.__name__] = MiniMaxH3ReferenceToVideoScopedGGUF
    NODE_DISPLAY_NAME_MAPPINGS = {k:v.TITLE for k,v in NODE_CLASS_MAPPINGS.items()}
    __all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
