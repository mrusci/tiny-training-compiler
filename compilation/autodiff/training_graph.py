TRAINING_LAYER_MAP = {}

def register_training(op_name, level=10):
    def _register_fn(fn):
        global TRAINING_LAYER_MAP
        TRAINING_LAYER_MAP[op_name] = fn
        def _call(*args, **kwargs):
            return fn(*args, **kwargs)
        return _call
    return _register_fn

from .diff_ops import GRAD_OP_MAP


from pprint import pprint
from pydoc import visiblename
import numpy as np

import json

import torch
import torch.nn as nn
import torch.nn.functional as F

import tvm
from tvm import relay
from tvm.relay import ExprFunctor, ExprMutator, ExprVisitor
from tvm.relay.op.reduce import sum as _sum
from tvm.relay.op import nn as _nn
from tvm.relay.op.tensor import (
    shape_of,
)

from tvm.topi.nn.utils import get_pad_tuple
from tvm.topi.utils import get_const_tuple
from tvm.error import OpError


from tvm.relay.expr import Tuple, TupleGetItem, const, Var
from tvm.relay.ty import TensorType
from tvm.relay.loops import while_loop
from tvm.relay.op import nn as _nn

# from tvm.relay.op.op import register_gradient
from .op2grad import register_gradient
from tvm.relay.op.reduce import sum as _sum
from tvm.relay.op.reduce import mean as _mean
from tvm.relay.op.tensor import (
    cos,
    cosh,
    exp,
    less,
    negative,
    ones_like,
    power,
    sin,
    sinh,
    sqrt,
    zeros_like,
    equal,
    shape_of,
    log,
    concatenate,
    add,
    subtract,
    divide,
    multiply

)
from tvm.relay.op.transform import (
    broadcast_to_like,
    collapse_sum_like,
    cast_like,
    reshape,
    reshape_like,
    strided_slice,
    take,
    tile,
    transpose,
    where,
    repeat,
    expand_dims,
    full_like,
    split,
    squeeze,
    strided_set,
    arange,
    scatter_nd,
)

# map with the generic gradient calls all the gradient layers whose output only depends from the input gradient,
# i.e. no forward activation is needed for the computation
@register_training("reshape")
@register_training("subtract")
@register_training("cast")
@register_training("nn.bias_add")
def wrapper_generic_grad(orig, grad, call_op, call_name):
    grad_fn = GRAD_OP_MAP[call_op]
    gs = grad_fn(orig, grad)
    # no extra fw graphs or arguments are exported
    return [], gs, [], []


# other functions requires some reworks to export activations 
# fw_mod, bw_mod, new_vars = wapper_training_func 

@register_training("nn.cross_entropy_with_logits")
def wrapper_cross_entropy_with_logits_grad(orig, grad, call_op, call_name):
    x, y = orig.args
    batch_size = const(int(x.checked_type.shape[0])).astype(x.checked_type.dtype)
    grad = grad / batch_size

    #redefine new vars for the backward graph
    new_x_name = call_name+'_pred'
    new_x = relay.var(new_x_name, shape=x.checked_type.shape, dtype=x.checked_type.dtype)

    # y is the label
    #new_y = relay.var(call_name+'_label', shape=y.checked_type.shape, dtype=x.checked_type.dtype)
    return [x], [-grad * y, -grad * new_x], [new_x], [new_x_name]   

@register_training("nn.log_softmax")
def wrapper_log_softmax_grad(orig, grad, call_op, call_name):
    """Gradient of log_softmax"""

    new_orig_name = call_name+'_y'
    new_orig = relay.var(new_orig_name, shape=orig.checked_type.shape, dtype=orig.checked_type.dtype)
    return [orig], [grad - _sum(grad, axis=orig.attrs.axis, keepdims=True) * exp(new_orig)], [new_orig], [new_orig_name]

@register_training("nn.batch_flatten")
def wrapper_batch_flatten_grad(orig, grad, call_op, call_name):
    """Returns grad reshaped to data dims"""
    x = orig.args[0]
    new_x_name = call_name+'_x'
    new_x = relay.var(new_x_name, shape=x.checked_type.shape, dtype=x.checked_type.dtype)
    return [x], [reshape_like(grad, new_x)], [new_x], [new_x_name]

@register_training("nn.dense")
def dense_grad(orig, grad, call_op, call_name):
    x, w = orig.args
    #redefine new vars for the backward graph
    new_x_name = call_name+'_x'
    new_x = relay.var(new_x_name, shape=x.checked_type.shape, dtype=x.checked_type.dtype)
    new_w = relay.var(w.name_hint, shape=w.checked_type.shape, dtype=w.checked_type.dtype)

    dydx = relay.nn.matmul(grad, w)
    dydw = relay.nn.matmul(relay.transpose(grad), new_x)
    return [x], [dydx, dydw], [new_x], [new_x_name]


def manual_collapse_sum_like(data, data_shape, like_shape):
    # Determine reduction axes
    print(data_shape, like_shape)
    axes = []
    l_dim = 0
    for i,d_dim in enumerate(data_shape):
        if d_dim > 1:
            l_now = l_dim
            print('..',i,d_dim,l_now)
            while like_shape[l_now] != d_dim:
                print(i, l_now)
                l_now += 1
                print('--', l_now, len(like_shape))
                if l_now == len(like_shape):
                    axes.append(i)
                    break
            if l_now+1 < len(like_shape):
                l_dim = l_now+1
        print('ax:', axes)

    print(axes)
    if len(axes) == 0:
        return data

    return _sum(data, axis=axes, keepdims=True)

@register_training("add")
def add_grad(orig, grad, call_op, call_name):
    """Returns [grad, grad]"""
    #gs = [ collapse_sum_like(grad, orig.args[0]), collapse_sum_like(grad, orig.args[1]) ]
    data_shape = orig.checked_type.shape
    
    gs = [ manual_collapse_sum_like(grad, data_shape, orig.args[0].checked_type.shape), 
          manual_collapse_sum_like(grad, data_shape, orig.args[1].checked_type.shape) ]
    return [], gs, [], []

@register_training("multiply")
def wrapper_multiply_grad(orig, grad, call_op, call_name):
    """Returns [grad * y, grad * x]"""
    x, y = orig.args

    fwd_tensors = []
    new_fwd_tensors = []
    new_fwd_tensors_names = []

    if not isinstance(x, relay.Var):
        new_x_name = call_name+'_x'
        new_x = relay.var(new_x_name, shape=x.checked_type.shape, dtype=x.checked_type.dtype)
        fwd_tensors.append(x)
        new_fwd_tensors.append(new_x)
        new_fwd_tensors_names.append(new_x_name)
    else:
        new_x = x

    if not isinstance(y, relay.Var):
        new_y_name = call_name+'_y'
        new_y = relay.var(new_y_name, shape=y.checked_type.shape, dtype=y.checked_type.dtype)
        fwd_tensors.append(y)
        new_fwd_tensors.append(new_y)
        new_fwd_tensors_names.append(new_y_name)
    else:
        new_y = y

    
    #data_shape = [int(s) for s in data.checked_type.shape]
    #like_shape = [int(s) for s in like.checked_type.shape]
    print(orig.checked_type.shape)
    print(x.checked_type.shape)
    print(y.checked_type.shape)
    #print(x.attrs.axis)
    #print(y.attrs.axis)
    #exit()
    #gs = []
    #if isinstance(x, relay.Var):
    #    gs += []
    #else:
    #    gs += [grad * new_y]

    #if isinstance(y, relay.Var):
    #    gs += []
    #else:
    #    gs += [grad * new_x]

    gs = [manual_collapse_sum_like(grad * new_y, orig.checked_type.shape, x.checked_type.shape), manual_collapse_sum_like(grad * new_x,orig.checked_type.shape,  y.checked_type.shape)]
    #gs = [grad * new_y, grad * new_x]
    return fwd_tensors, gs, new_fwd_tensors, new_fwd_tensors_names



@register_training("nn.max_pool2d")
def max_pool2d_grad(orig, grad, call_op, call_name):
    attrs = orig.attrs
    x = orig.args[0]
    new_x_name = call_name+'_x'
    new_x = relay.var(new_x_name, shape=x.checked_type.shape, dtype=x.checked_type.dtype)
    pool_grad = _nn.max_pool2d_grad(
        grad,
        new_x,
        pool_size=attrs.pool_size,
        strides=attrs.strides,
        padding=attrs.padding,
        layout=attrs.layout,
        ceil_mode=attrs.ceil_mode,
    )
    return [x], [pool_grad], [new_x], [new_x_name]

@register_training("nn.avg_pool2d")
def avg_pool2d_grad(orig, grad, call_op, call_name):
    """Returns the gradient of avg_pool2d."""
    attrs = orig.attrs
    x = orig.args[0]
        

    new_x_name = call_name+'_x'
    new_x = relay.var(new_x_name, shape=x.checked_type.shape, dtype=x.checked_type.dtype)
    pool_grad = _nn.avg_pool2d_grad(
        grad,
        new_x,
        pool_size=attrs.pool_size,
        strides=attrs.strides,
        padding=attrs.padding,
        layout=attrs.layout,
        ceil_mode=attrs.ceil_mode,
        count_include_pad=attrs.count_include_pad,
    )
    return [x], [pool_grad], [new_x], [new_x_name]


@register_training("nn.pad")
def pad_grad(orig, grad, call_op, call_name):
    attrs = orig.attrs
    x = orig.args[0]
    pad_value = orig.args[1]


    data_shape = get_const_tuple(x.checked_type.shape)
    _, _, grad_h, grad_w = get_const_tuple(orig.checked_type.shape)
    #print(data_shape)
    #print(grad_h, grad_w)
    #print(len(orig.args), pad_value)

    # backward grad computation of the nn.pad operator
    # Remove the padding added in the forward pass
    pad_width = attrs.pad_width
    begin = [pad[0] for pad in pad_width]
    end = [-(pad[1]) if pad[1] != 0 else None for pad in pad_width]
    #print(f"Pad begin : {begin} and end {end}")
    grad_unpad = strided_slice(grad, begin=begin, end=end)
    return [], [grad_unpad,zeros_like(orig.args[1])], [], []


@register_training("nn.dropout")
def wrapper_dropout_grad(orig, grad, call_op, call_name):
    # FIXME : this is not correct: grad must be multiplied by the mask stored during the forward pass
    # hence we need x <- mask, but it is not doable with the current opset version
    # however the implementation below is memory and compuatationally equivalent
    x = orig.args[0]
    new_x_name = call_name+'_y'
    new_x = relay.var(new_x_name, shape=x.checked_type.shape, dtype=x.checked_type.dtype)
    gs = [grad * new_x]
    return [x], gs, [new_x], [new_x_name]


@register_training("nn.relu")
def relu_grad(orig, grad, call_op, call_name):
    """Returns grad * (select(x < 0, 0, 1))."""
    x = orig.args[0]
    new_x_name = call_name+'_x'
    new_x = relay.var(new_x_name, shape=x.checked_type.shape, dtype=x.checked_type.dtype)
    zeros = relay.zeros_like(new_x)
    gs = [
        relay.op.transform.where(relay.less(new_x, zeros), zeros, grad),
    ]
    return [x], gs, [new_x], [new_x_name]

@register_training("nn.instance_norm")
def instance_norm_grad(orig, grad, call_op, call_name):
    # Gradient of instance_norm
    attrs = orig.attrs
    # print attrs
    #print("instance_norm_grad attrs:", attrs.axis, attrs.epsilon, attrs.center, attrs.scale, len(orig.args))
    x = orig.args[0]
    new_x_name = call_name+'_x'
    new_x = relay.var(new_x_name, shape=x.checked_type.shape, dtype=x.checked_type.dtype)

    # get the axis from the forward pass
    axis = orig.attrs.axis
    
    # get the data type from the forward pass
    dtype = orig.checked_type.dtype
    # get the shape of the input
    data_shape = get_const_tuple(x.checked_type.shape)


    #print('data_shape:', data_shape, dtype )
    batch, channel, spatial_shape = data_shape

    # get the batch size
    batch_size = data_shape[0]
    # get the number of channels
    num_channels = data_shape[1]
    # elements
    #in_h, in_w = data_shape[2], data_shape[3]


    # reshape vectors
    grad_flat = reshape(grad, (batch_size * num_channels, spatial_shape))
    newx_flat = reshape(new_x, (batch_size * num_channels, spatial_shape))

    # compute mean and variance
    mean = _mean(newx_flat, axis=[1], keepdims=True)
    xmu  = subtract(newx_flat, mean)
#    x_squared = power(xmu, relay.const(2.0, "float32"))
    x_squared = xmu * xmu
    var = _mean(x_squared, axis=[1], keepdims=True)
    xmu_flat = xmu
    

    # get the epsilon from the forward pass
    epsilon = relay.const(attrs.epsilon, dtype=dtype) 
    m = spatial_shape

    # compute std_inv: 1 / sqrt(var + eps) -> (C,) -> (N*C, 1)
    var_eps = add(var, epsilon)
    std = sqrt(var_eps)
    std_inv = divide(relay.const(1.0, "float32"), std)
    std_inv_expanded = repeat(std_inv, repeats=batch_size, axis=0)
    std_inv_expanded = reshape(std_inv_expanded, (batch_size * num_channels, 1))

    # dxmu1 = dxh_flat * std_inv
    dxmu1 = multiply(grad_flat, std_inv_expanded)

    # divar = sum(dx_hat * xmu, axis=1, keepdims=True)
    mult = multiply(grad_flat, xmu_flat)
    divar = _sum(mult, axis=1, keepdims=True)

    # dvar = -0.5 * divar * std_inv^3
    #std_inv_cubed = power(std_inv_expanded, relay.const(3.0, "float32"))
    std_inv_cubed = std_inv_expanded * std_inv_expanded * std_inv_expanded
    neg_half = relay.const(-0.5, "float32")
    dvar = multiply(multiply(neg_half, divar), std_inv_cubed)

    # dsq = dvar / m
    inv_m = relay.const(1.0 / m, "float32")
    dsq = multiply(dvar, inv_m)

    # dxmu2 = 2 * xmu_flat * dsq
    two = relay.const(2.0, "float32")
    dxmu2 = multiply(multiply(xmu_flat, dsq), two)


    # dx1 = dxmu1 + dxmu2
    dx1 = add(dxmu1, dxmu2)

    # du = -sum(dx1, axis=1, keepdims=True)
    sum_dx1 = _sum(dx1, axis=1, keepdims=True)
    du = negative(sum_dx1)

    # dx2 = du / m
    dx2 = multiply(du, inv_m)

    # dx_flat = dx1 + dx2
    dx_flat = add(dx1, dx2)

    # this one is for test
    grad_input = reshape(dx_flat, (batch_size, num_channels, spatial_shape))
    return [x], [grad_input, zeros_like(mean), zeros_like(var)], [new_x], [new_x_name]


'''
############################################
# function with native gradient computation
############################################
@register_training("nn.conv2d")
def conv2d_grad(orig, grad, call_op, call_name):
    """Gradient of conv2d"""
    attrs = orig.attrs
    data, weight = orig.args
    
    new_x_name = call_name+'_x'
    new_x = relay.var(new_x_name, shape=data.checked_type.shape, dtype=data.checked_type.dtype)
    
    data_shape = get_const_tuple(data.checked_type.shape)
    weight_shape = get_const_tuple(weight.checked_type.shape)
    _, _, grad_h, grad_w = get_const_tuple(orig.checked_type.shape)
    _, _, in_h, in_w = data_shape
    _, _, filter_h, filter_w = weight_shape

    # infer output_padding
    fpad_top, fpad_left, fpad_bottom, fpad_right = get_pad_tuple(
        get_const_tuple(attrs.padding), (filter_h, filter_w)
    )
    stride_h, stride_w = get_const_tuple(attrs.strides)
    out_h = (grad_h - 1) * stride_h - fpad_top - fpad_bottom + filter_h
    out_w = (grad_w - 1) * stride_w - fpad_left - fpad_right + filter_w
    output_padding = (in_h - out_h, in_w - out_w)

    assert attrs.data_layout == "NCHW", "only support NCHW data layout"
    assert attrs.kernel_layout == "OIHW", "only support OIHW kernel layout"
    assert attrs.out_layout in ["", "NCHW"], "only support NCHW output layout"

    if attrs.out_dtype in ["", None]:
        assert data.checked_type, "Call InferType first."
        out_dtype = data.checked_type.dtype
    else:
        out_dtype = attrs.out_dtype

    backward_data = _nn.conv2d_transpose(
        grad,
        weight,
        strides=attrs.strides,
        padding=attrs.padding,
        dilation=attrs.dilation,
        groups=attrs.groups,
        output_padding=output_padding,
        out_dtype=out_dtype,
    )

    backward_weight = _nn.conv2d_backward_weight(
        grad,
        new_x,
        strides=attrs.strides,
        padding=attrs.padding,
        dilation=attrs.dilation,
        groups=attrs.groups,
        channels=attrs.channels,
        kernel_size=(filter_h, filter_w),
        grad_layout=attrs.out_layout if attrs.out_layout else attrs.data_layout,
        data_layout=attrs.data_layout,
        kernel_layout=attrs.kernel_layout,
        out_dtype=out_dtype,
    )

    return [data], [backward_data, backward_weight], [new_x], [new_x_name]

'''


'''
############################################
#  baseline function 
############################################
@register_training("nn.conv2d")
def conv2d_grad(orig, grad, call_op, call_name):
    """Gradient of conv2d"""
    attrs = orig.attrs
    data, weight = orig.args
    #redefine new vars for the backward graph

    # remove '.' from call_name if present
    new_x_name = call_name+'_x'
    new_x = relay.var(new_x_name, shape=data.checked_type.shape, dtype=data.checked_type.dtype)
    #new_w = relay.var(weight.name_hint, shape=weight.checked_type.shape, dtype=weight.checked_type.dtype)

    data_shape = get_const_tuple(data.checked_type.shape)
    weight_shape = get_const_tuple(weight.checked_type.shape)
    _, _, grad_h, grad_w = get_const_tuple(orig.checked_type.shape)
    batch, in_channel, in_h, in_w = data_shape
    out_channel, _, filter_h, filter_w = weight_shape

    # infer output_padding
    fpad_top, fpad_left, fpad_bottom, fpad_right = get_pad_tuple(
        get_const_tuple(attrs.padding), (filter_h, filter_w)
    )
    stride_h, stride_w = get_const_tuple(attrs.strides)
    dilation_h, dilation_w = get_const_tuple(attrs.dilation)
    out_h = (grad_h - 1) * stride_h - fpad_top - fpad_bottom + filter_h
    out_w = (grad_w - 1) * stride_w - fpad_left - fpad_right + filter_w
    output_padding = (in_h - out_h, in_w - out_w)

    assert attrs.data_layout == "NCHW", "only support NCHW data layout"
    assert attrs.kernel_layout == "OIHW", "only support OIHW kernel layout"
    assert attrs.out_layout in ["", "NCHW"], "only support NCHW output layout"

    if attrs.out_dtype in ["", None]:
        assert data.checked_type, "Call InferType first."
        out_dtype = data.checked_type.dtype
    else:
        out_dtype = attrs.out_dtype

    backward_data = _nn.conv2d_transpose(
        grad,
        weight,
        strides=attrs.strides,
        padding=attrs.padding,
        dilation=attrs.dilation,
        groups=attrs.groups,
        output_padding=output_padding,
        # to fix codegen bug
        # TODO(lyken17): figure out why missing default value leads to error
        kernel_size=(filter_h, filter_w),
        channels=in_channel,
    )

    grad = tile(grad, [1, in_channel // attrs.groups, 1, 1])
    grad = reshape(grad, [-1, 1, 0, 0])  # batch * oc * ic // groups, 1, oh, ow
    new_x_resh = reshape(new_x, [1, -1, 0, 0])  # 1, batch * ic, ih, iw

    backward_weight = _nn.conv2d(
        new_x_resh,
        grad,
        strides=attrs.dilation,
        padding=attrs.padding,
        dilation=attrs.strides,
        groups=in_channel * batch,
        # to fix codegen bug
        # TODO(lyken17): figure out why missing default value leads to error
        kernel_size=(grad_h, grad_w),
        channels=batch * out_channel * in_channel // attrs.groups,
    )
    # infer shape of backward_weight
    padded_weight_grad_h = (
        in_h - (grad_h - 1) * stride_h - 1 + fpad_top + fpad_bottom
    ) // dilation_h + 1
    padded_weight_grad_w = (
        in_w - (grad_w - 1) * stride_w - 1 + fpad_left + fpad_right
    ) // dilation_w + 1
    backward_weight = reshape(
        backward_weight,
        [
            batch,
            in_channel // attrs.groups,
            out_channel,
            padded_weight_grad_h,
            padded_weight_grad_w,
        ],
    )
    backward_weight = _sum(backward_weight, axis=0)
    backward_weight = transpose(backward_weight, [1, 0, 2, 3])

    assert padded_weight_grad_h >= filter_h
    assert padded_weight_grad_w >= filter_w
    if padded_weight_grad_h > filter_h or padded_weight_grad_w > filter_w:
        backward_weight = strided_slice(
            backward_weight,
            begin=[0, 0, 0, 0],
            end=[out_channel, in_channel // attrs.groups, filter_h, filter_w],
        )

    return [data], [backward_data, backward_weight], [new_x], [new_x_name]
'''

############################################
#  baseline function 
############################################
@register_training("nn.conv2d")
def conv2d_grad(orig, grad, call_op, call_name):
    """Gradient of conv2d"""
    attrs = orig.attrs
    data, weight = orig.args
    #redefine new vars for the backward graph

    # remove '.' from call_name if present
    new_x_name = call_name+'_x'
    new_x = relay.var(new_x_name, shape=data.checked_type.shape, dtype=data.checked_type.dtype)
    #new_w = relay.var(weight.name_hint, shape=weight.checked_type.shape, dtype=weight.checked_type.dtype)

    data_shape = get_const_tuple(data.checked_type.shape)
    weight_shape = get_const_tuple(weight.checked_type.shape)
    _, _, grad_h, grad_w = get_const_tuple(orig.checked_type.shape)
    batch, in_channel, in_h, in_w = data_shape
    out_channel, _, filter_h, filter_w = weight_shape

    # infer output_padding
    fpad_top, fpad_left, fpad_bottom, fpad_right = get_pad_tuple(
        get_const_tuple(attrs.padding), (filter_h, filter_w)
    )
    stride_h, stride_w = get_const_tuple(attrs.strides)
    dilation_h, dilation_w = get_const_tuple(attrs.dilation)
    out_h = (grad_h - 1) * stride_h - fpad_top - fpad_bottom + filter_h
    out_w = (grad_w - 1) * stride_w - fpad_left - fpad_right + filter_w
    output_padding = (in_h - out_h, in_w - out_w)

    assert attrs.data_layout == "NCHW", "only support NCHW data layout"
    assert attrs.kernel_layout == "OIHW", "only support OIHW kernel layout"
    assert attrs.out_layout in ["", "NCHW"], "only support NCHW output layout"

    if attrs.out_dtype in ["", None]:
        assert data.checked_type, "Call InferType first."
        out_dtype = data.checked_type.dtype
    else:
        out_dtype = attrs.out_dtype

    backward_data = _nn.conv2d_transpose(
        grad,
        weight,
        strides=attrs.strides,
        padding=attrs.padding,
        dilation=attrs.dilation,
        groups=attrs.groups,
        output_padding=output_padding,
        # to fix codegen bug
        # TODO(lyken17): figure out why missing default value leads to error
        kernel_size=(filter_h, filter_w),
        channels=in_channel,
    )
    #print( attrs.strides)
    #print(attrs.padding)
    #print(attrs.groups)
    if attrs.groups == 1: # normal conv
    
        # The trick: use conv2d with input and grad_output swapped and appropriately shaped
        # Output channels become input channels and vice versa
        # We need to accumulate across batch dimension
        #batch, in_channel, in_h, in_w = data_shape
        #out_channel, _, filter_h, filter_w = weight_shape
        # Transpose input: (N, C_in, H, W) -> (C_in, N, H, W)
        input_T = transpose(new_x, axes=[1, 0, 2, 3])  # C_in, N, H, W
        input_T = reshape(input_T, (in_channel * batch, 1, in_h, in_w))

        out_h = grad_h
        out_w = grad_w
        # Transpose grad_output: (N, C_out, H_out, W_out) -> (C_out, N, H_out, W_out)
        grad_T = transpose(grad, axes=[1, 0, 2, 3])
        grad_T = reshape(grad_T, (out_channel * batch, 1, out_h, out_w))
        
        '''
        print(grad_T)
        print('*mark')
        print(fpad_top, fpad_left, fpad_bottom, fpad_right)
        print(stride_h, stride_w)
        print(dilation_h, dilation_w)
        print('grad;', grad_h, grad_w)
        print(batch, in_channel, in_h, in_w)
        print(in_channel * batch, 1, in_h, in_w)
        print(out_channel * batch, 1, out_h, out_w)
        '''

        # Perform convolution
        backward_weight = _nn.conv2d(
            data=input_T,
            weight=grad_T,
            strides=attrs.dilation,
            padding=attrs.padding,
            dilation=attrs.strides,
            channels=out_channel * batch,
            kernel_size=(out_h, out_w),
            groups=1,
        )
        # Reshape to (C_out, C_in, K_h, K_w)
        # this code should be simplified!
        if stride_h == 1 and stride_w == 1:
            backward_weight = transpose(backward_weight, axes=[1, 0, 2, 3])
            backward_weight = reshape(backward_weight, (in_channel, batch, out_channel, filter_h, filter_w))
            backward_weight = _sum(backward_weight, axis=1)  # sum over batch
            backward_weight = reshape(backward_weight, ( out_channel, in_channel, filter_h, filter_w))
        else:

            # infer shape of backward_weight
            padded_weight_grad_h = (
                in_h - (grad_h - 1) * stride_h - 1 + fpad_top + fpad_bottom
            ) // dilation_h + 1
            padded_weight_grad_w = (
                in_w - (grad_w - 1) * stride_w - 1 + fpad_left + fpad_right
            ) // dilation_w + 1
            backward_weight = reshape(
                backward_weight,
                [
                    batch,
                    in_channel // attrs.groups,
                    out_channel,
                    padded_weight_grad_h,
                    padded_weight_grad_w,
                ],
            )
            backward_weight = _sum(backward_weight, axis=0)
            backward_weight = transpose(backward_weight, [1, 0, 2, 3])

            assert padded_weight_grad_h >= filter_h
            assert padded_weight_grad_w >= filter_w
            if padded_weight_grad_h > filter_h or padded_weight_grad_w > filter_w:
                backward_weight = strided_slice(
                    backward_weight,
                    begin=[0, 0, 0, 0],
                    end=[out_channel, in_channel // attrs.groups, filter_h, filter_w],
                )            


    else: # depth conv
        # note that the following code also works on normal conv but demands a high mem requirements because of the tile operator!
        grad = tile(grad, [1, in_channel // attrs.groups, 1, 1])
        grad = reshape(grad, [-1, 1, 0, 0])  # batch * oc * ic // groups, 1, oh, ow
        new_x_resh = reshape(new_x, [1, -1, 0, 0])  # 1, batch * ic, ih, iw

        backward_weight = _nn.conv2d(
            new_x_resh,
            grad,
            strides=attrs.dilation,
            padding=attrs.padding,
            dilation=attrs.strides,
            groups=in_channel * batch,
            # to fix codegen bug
            # TODO(lyken17): figure out why missing default value leads to error
            kernel_size=(grad_h, grad_w),
            channels=batch * out_channel * in_channel // attrs.groups,
        )
        # infer shape of backward_weight
        padded_weight_grad_h = (
            in_h - (grad_h - 1) * stride_h - 1 + fpad_top + fpad_bottom
        ) // dilation_h + 1
        padded_weight_grad_w = (
            in_w - (grad_w - 1) * stride_w - 1 + fpad_left + fpad_right
        ) // dilation_w + 1
        backward_weight = reshape(
            backward_weight,
            [
                batch,
                in_channel // attrs.groups,
                out_channel,
                padded_weight_grad_h,
                padded_weight_grad_w,
            ],
        )
        backward_weight = _sum(backward_weight, axis=0)
        backward_weight = transpose(backward_weight, [1, 0, 2, 3])

        assert padded_weight_grad_h >= filter_h
        assert padded_weight_grad_w >= filter_w
        if padded_weight_grad_h > filter_h or padded_weight_grad_w > filter_w:
            backward_weight = strided_slice(
                backward_weight,
                begin=[0, 0, 0, 0],
                end=[out_channel, in_channel // attrs.groups, filter_h, filter_w],
            )

    return [data], [backward_data, backward_weight], [new_x], [new_x_name]

