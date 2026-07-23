"""
参数验证 — 类型检查、业务逻辑验证
"""

import re
from typing import Any, Tuple


def validate_string(value: Any, field_name: str, min_len: int = 1, 
                   max_len: int = 255, pattern: str = None) -> Tuple[bool, str]:
    """验证字符串参数
    
    返回: (是否有效, 错误信息)
    """
    if not isinstance(value, str):
        return False, f"{field_name} 必须是字符串"
    
    if len(value) < min_len:
        return False, f"{field_name} 长度 < {min_len}"
    
    if len(value) > max_len:
        return False, f"{field_name} 长度 > {max_len}"
    
    if pattern and not re.match(pattern, value):
        return False, f"{field_name} 不符合格式: {pattern}"
    
    return True, ""


def validate_int(value: Any, field_name: str, min_val: int = None, 
                max_val: int = None) -> Tuple[bool, str]:
    """验证整数参数"""
    if not isinstance(value, int) or isinstance(value, bool):
        return False, f"{field_name} 必须是整数"
    
    if min_val is not None and value < min_val:
        return False, f"{field_name} < {min_val}"
    
    if max_val is not None and value > max_val:
        return False, f"{field_name} > {max_val}"
    
    return True, ""


def validate_float(value: Any, field_name: str, min_val: float = None,
                  max_val: float = None) -> Tuple[bool, str]:
    """验证浮点数参数"""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False, f"{field_name} 必须是数字"
    
    fval = float(value)
    if min_val is not None and fval < min_val:
        return False, f"{field_name} < {min_val}"
    
    if max_val is not None and fval > max_val:
        return False, f"{field_name} > {max_val}"
    
    return True, ""


def validate_choice(value: Any, field_name: str, choices: list) -> Tuple[bool, str]:
    """验证选择字段"""
    if value not in choices:
        return False, f"{field_name} 必须为 {choices} 之一"
    return True, ""


def validate_model_name(name: str) -> Tuple[bool, str]:
    """验证模型名称（RVC 模型文件名规范）"""
    # 允许: 字母、数字、下划线、中划线，不允许路径穿越
    if not re.match(r"^[a-zA-Z0-9_\-]+$", name):
        return False, "模型名称只允许字母、数字、下划线、中划线"
    
    if ".." in name or "/" in name or "\\" in name:
        return False, "模型名称禁止包含路径分隔符"
    
    return True, ""


def validate_task_id(task_id: str) -> Tuple[bool, str]:
    """验证任务 ID 格式"""
    if not re.match(r"^[a-zA-Z0-9\-]+$", task_id):
        return False, "任务 ID 格式无效"
    return True, ""
