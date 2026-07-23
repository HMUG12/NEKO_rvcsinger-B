"""
Python 3.13 兼容补丁: fairseq dataclass + torch.load weights_only 修复

1. fairseq 0.12.2 在 Python 3.13 上因 dataclass mutable default 崩溃
2. PyTorch 2.6+ torch.load 默认 weights_only=True，无法加载 fairseq checkpoint

使用方法:
    import _fairseq_compat  # noqa  必须在导入 fairseq / torch 之前!
    from fairseq import checkpoint_utils
"""

import dataclasses
from dataclasses import MISSING as _M, field as _field, Field as _FieldType

_orig_get_field = dataclasses._get_field
_patch_count = 0

def _patched_get_field(cls, a_name, a_type, default_kw_only=_M):
    """
    Python 3.13 _get_field 猴子补丁

    注意: default_kw_only 设为可选参数，兼容以下两种调用:
    - Python 3.12:  _get_field(cls, name, type)           → 3 参数
    - Python 3.13:  _get_field(cls, name, type, kw_only)  → 4 参数
    Cython 编译的库(如 av)可能仍按旧签名调用，不加默认值会 TypeError。
    """
    global _patch_count
    try:
        if default_kw_only is _M:
            # 3-arg 旧签名调用 → 兜底传给原函数（原函数默认值处理）
            return _orig_get_field(cls, a_name, a_type)
        return _orig_get_field(cls, a_name, a_type, default_kw_only)
    except (ValueError, TypeError) as e:
        err_msg = str(e)
        if 'mutable default' not in err_msg and 'positional argument' not in err_msg:
            raise

        orig_value = getattr(cls, a_name, _M)
        kw = isinstance(default_kw_only, bool) and default_kw_only

        if isinstance(orig_value, _FieldType):
            # 场景: field(default=MUTABLE_CONFIG())
            f = _field(
                default=_M,
                default_factory=lambda: type(orig_value.default)(),
                metadata=None,
                init=orig_value.init,
                repr=orig_value.repr,
                hash=orig_value.hash,
                compare=orig_value.compare,
                kw_only=orig_value.kw_only if orig_value.kw_only is not _M else kw,
            )
            _patch_count += 1
        else:
            # 场景: field_name: Type = Config()
            f = _field(
                default=_M,
                default_factory=lambda: type(orig_value)(),
                kw_only=kw,
            )
            _patch_count += 1

        f.name = a_name
        f.type = a_type
        f._field_type = dataclasses._FIELD
        return f


# 全局应用补丁
dataclasses._get_field = _patched_get_field

# ═══════════════════════════════════════════════════════════
# PyTorch 2.6+ 兼容: torch.load 默认 weights_only=True
# fairseq checkpoint 包含自定义类（如 Dictionary），无法通过安全检查
# ═══════════════════════════════════════════════════════════

def _patch_torch_load():
    """猴子补丁: 将 torch.load 默认 weights_only 改为 False"""
    import torch
    _orig = torch.load
    def _patched_load(f, map_location=None, weights_only=False, **kwargs):
        return _orig(f, map_location=map_location, weights_only=weights_only, **kwargs)
    torch.load = _patched_load
    # 同时注册 fairseq 关键类（双保险）
    try:
        import fairseq.data.dictionary
        torch.serialization.add_safe_globals([fairseq.data.dictionary.Dictionary])
    except Exception:
        pass

try:
    _patch_torch_load()
except Exception:
    pass  # 无 torch 环境无需此补丁

__all__ = ["_patched_get_field", "_patch_count"]
