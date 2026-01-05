import torch
import torch.nn as nn

_supported_layers = {'Linear', 'Conv2d'}

def _layer_type(layer):
    return layer.__class__.__name__

def add_hooks(model: nn.Module):
    """注册钩子函数以保存 activations 和 backprops"""
    for layer in model.modules():
        if _layer_type(layer) in _supported_layers:
            layer.activations = None
            layer.backprops_list = []

            def forward_hook(module, input, output):
                module.activations = input[0].detach()

            def backward_hook(module, grad_input, grad_output):
                module.backprops_list.append(grad_output[0].detach())

            layer.register_forward_hook(forward_hook)
            layer.register_backward_hook(backward_hook)

def clear_backprops(model: nn.Module):
    """清空反向传播记录"""
    for layer in model.modules():
        if hasattr(layer, 'backprops_list'):
            layer.backprops_list.clear()





