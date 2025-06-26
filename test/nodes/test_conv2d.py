import sys
import os


# import tvm and tinytrainin
# this must change later
TVM_HOME='/home/manuele/Work/tools/tiny-training/third_party/tvm-hack'
# this generally done with the export
# export PYTHONPATH=$TVM_HOME/python:$PYTHONPATH
sys.path.insert(0,TVM_HOME+'/python')
import tvm
from tvm import relay


# import compilation.autodiff.auto_diff
AUTODIFF_HOME = '/home/manuele/Work/tools/tiny-training'
sys.path.insert(0,AUTODIFF_HOME)
from compilation.autodiff.auto_diff import compute_autodiff



import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
import onnx
import numpy as np


'''
out_ch, in_ch, in_h, in_w = 64, 64, 25, 5
kernel_size=(1,1)
stride=(1,1)
padding=(0,0)
dilation=(1,1)
groups=1
use_biases = False
versions = 0
torch.randn(1, 64, 25, 5, requires_grad=True)
'''


# config vector [[in_ch, out_ch, kernel_size, stride, padding, dilation, groups, use_biases],[[in_h1, in_w1], [in_h2, in_w2], ...]]
configs = [
    [[64, 64, (1, 1), (1, 1), (0, 0), (1, 1), 1, False],[[25, 5]]],
    [[64, 64, (3, 3), (1, 1), (1, 1), (1, 1), 1, False],[[32, 32]]],

    # vww %0 = nn.conv2d(%data_0, %param1_weight, strides=[2, 2], padding=[1, 1, 1, 1], channels=8, kernel_size=[3, 3]) /* ty=Tensor[(1, 8, 48, 48), float32] */;
    [[3, 8, (3, 3), (2, 2), (1, 1), (1, 1), 1, False],[[96, 96]]],

    # vww %7 = nn.conv2d(%6, %param6_weight, padding=[1, 1, 1, 1], groups=8, channels=8, kernel_size=[3, 3]) /* ty=Tensor[(1, 8, 48, 48), float32] */;
    [[8, 8, (3, 3), (1, 1), (1, 1), (1, 1), 8, False],[[48, 48]]],
    # vww %14 = nn.conv2d(%13, %param11_weight, padding=[0, 0, 0, 0], channels=16, kernel_size=[1, 1]) /* ty=Tensor[(1, 16, 48, 48), float32] */;
    [[8, 16, (1, 1), (1, 1), (0, 0), (1, 1), 1, False],[[48, 48]]],
    # vww %21 = nn.conv2d(%20, %param16_weight, strides=[2, 2], padding=[1, 1, 1, 1], groups=16, channels=16, kernel_size=[3, 3]) /* ty=Tensor[(1, 16, 24, 24), float32] */;
    [[16, 16, (3, 3), (2, 2), (1, 1), (1, 1), 16, False],[[48, 48]]],

    # vww %28 = nn.conv2d(%27, %param21_weight, padding=[0, 0, 0, 0], channels=32, kernel_size=[1, 1]) /* ty=Tensor[(1, 32, 24, 24), float32] */;
    [[16, 32, (1, 1), (1, 1), (0, 0), (1, 1), 1, False],[[24, 24]]],
    # vww %35 = nn.conv2d(%34, %param26_weight, padding=[1, 1, 1, 1], groups=32, channels=32, kernel_size=[3, 3]) /* ty=Tensor[(1, 32, 24, 24), float32] */;
    [[32, 32, (3, 3), (1, 1), (1, 1), (1, 1), 32, False],[[24, 24]]],
    # vww %42 = nn.conv2d(%41, %param31_weight, padding=[0, 0, 0, 0], channels=32, kernel_size=[1, 1]) /* ty=Tensor[(1, 32, 24, 24), float32] */;
    [[32, 32, (1, 1), (1, 1), (0, 0), (1, 1), 1, False],[[24, 24]]],
    # vww %49 = nn.conv2d(%48, %param36_weight, strides=[2, 2], padding=[1, 1, 1, 1], groups=32, channels=32, kernel_size=[3, 3]) /* ty=Tensor[(1, 32, 12, 12), float32] */;
    [[32, 32, (3, 3), (2, 2), (1, 1), (1, 1), 32, False],[[24, 24]]],
    
    # vww %56 = nn.conv2d(%55, %param41_weight, padding=[0, 0, 0, 0], channels=64, kernel_size=[1, 1]) /* ty=Tensor[(1, 64, 12, 12), float32] */;
    [[32, 64, (1, 1), (1, 1), (0, 0), (1, 1), 1, False],[[12, 12]]],
    # vww %63 = nn.conv2d(%62, %param46_weight, padding=[1, 1, 1, 1], groups=64, channels=64, kernel_size=[3, 3]) /* ty=Tensor[(1, 64, 12, 12), float32] */;
    [[64, 64, (3, 3), (1, 1), (1, 1), (1, 1), 64, False],[[12, 12]]],
    # vww %70 = nn.conv2d(%69, %param51_weight, padding=[0, 0, 0, 0], channels=64, kernel_size=[1, 1]) /* ty=Tensor[(1, 64, 12, 12), float32] */;
    [[64, 64, (1, 1), (1, 1), (0, 0), (1, 1), 1, False],[[12, 12]]],
    # vww %77 = nn.conv2d(%76, %param56_weight, strides=[2, 2], padding=[1, 1, 1, 1], groups=64, channels=64, kernel_size=[3, 3]) /* ty=Tensor[(1, 64, 6, 6), float32] */;
    [[64, 64, (3, 3), (2, 2), (1, 1), (1, 1), 64, False],[[12, 12]]],

    # vww %84 = nn.conv2d(%83, %param61_weight, padding=[0, 0, 0, 0], channels=128, kernel_size=[1, 1]) /* ty=Tensor[(1, 128, 6, 6), float32] */;
    # vww %91 = nn.conv2d(%90, %param66_weight, padding=[1, 1, 1, 1], groups=128, channels=128, kernel_size=[3, 3]) /* ty=Tensor[(1, 128, 6, 6), float32] */;
    # vww %105 = nn.conv2d(%104, %param76_weight, padding=[1, 1, 1, 1], groups=128, channels=128, kernel_size=[3, 3]) /* ty=Tensor[(1, 128, 6, 6), float32] */;
    # vww %119 = nn.conv2d(%118, %param86_weight, padding=[1, 1, 1, 1], groups=128, channels=128, kernel_size=[3, 3]) /* ty=Tensor[(1, 128, 6, 6), float32] */;
    # vww %133 = nn.conv2d(%132, %param96_weight, padding=[1, 1, 1, 1], groups=128, channels=128, kernel_size=[3, 3]) /* ty=Tensor[(1, 128, 6, 6), float32] */;
    # vww %147 = nn.conv2d(%146, %param106_weight, padding=[1, 1, 1, 1], groups=128, channels=128, kernel_size=[3, 3]) /* ty=Tensor[(1, 128, 6, 6), float32] */;
    # vww %161 = nn.conv2d(%160, %param116_weight, strides=[2, 2], padding=[1, 1, 1, 1], groups=128, channels=128, kernel_size=[3, 3]) /* ty=Tensor[(1, 128, 3, 3), float32] */;
    [[128, 128, (3, 3), (2, 2), (1, 1), (1, 1), 128, False],[[6, 6]]],

    # vww %98 = nn.conv2d(%97, %param71_weight, padding=[0, 0, 0, 0], channels=128, kernel_size=[1, 1]) /* ty=Tensor[(1, 128, 6, 6), float32] */;
    # vww %112 = nn.conv2d(%111, %param81_weight, padding=[0, 0, 0, 0], channels=128, kernel_size=[1, 1]) /* ty=Tensor[(1, 128, 6, 6), float32] */;
    # vww %126 = nn.conv2d(%125, %param91_weight, padding=[0, 0, 0, 0], channels=128, kernel_size=[1, 1]) /* ty=Tensor[(1, 128, 6, 6), float32] */;
    # vww %140 = nn.conv2d(%139, %param101_weight, padding=[0, 0, 0, 0], channels=128, kernel_size=[1, 1]) /* ty=Tensor[(1, 128, 6, 6), float32] */;
    # vww %154 = nn.conv2d(%153, %param111_weight, padding=[0, 0, 0, 0], channels=128, kernel_size=[1, 1]) /* ty=Tensor[(1, 128, 6, 6), float32] */;
    [[128, 128, (1, 1), (1, 1), (0, 0), (1, 1), 1, False],[[6, 6]]],


    # vww %168 = nn.conv2d(%167, %param121_weight, padding=[0, 0, 0, 0], channels=256, kernel_size=[1, 1]) /* ty=Tensor[(1, 256, 3, 3), float32] */;
    [[128, 256, (1, 1), (1, 1), (0, 0), (1, 1), 1, False],[[3, 3]]],
    # vww %175 = nn.conv2d(%174, %param126_weight, padding=[1, 1, 1, 1], groups=256, channels=256, kernel_size=[3, 3]) /* ty=Tensor[(1, 256, 3, 3), float32] */;
    [[256, 256, (3, 3), (1, 1), (1, 1), (1, 1), 256, False],[[3, 3]]],
    # vww %182 = nn.conv2d(%181, %param131_weight, padding=[0, 0, 0, 0], channels=256, kernel_size=[1, 1]) /* ty=Tensor[(1, 256, 3, 3), float32] */;
    [[256, 256, (1, 1), (1, 1), (0, 0), (1, 1), 1, False],[[3, 3]]],

    # kws  %0 = nn.conv2d(%data_0, %param1_weight, strides=[2, 2], padding=[5, 1, 5, 1], channels=64, kernel_size=[10, 4]) /* ty=Tensor[(1, 64, 25, 5), float32] */;
    [[1, 64, (10, 4), (2, 2), (5, 1), (1, 1), 1, False],[[49, 10]]],
    
    # kws  %18 = nn.conv2d(%17, %param13_weight, padding=[0, 0, 0, 0], channels=64, kernel_size=[1, 1]) /* ty=Tensor[(1, 64, 25, 5), float32] */;
    # kws  %34 = nn.conv2d(%33, %param25_weight, padding=[0, 0, 0, 0], channels=64, kernel_size=[1, 1]) /* ty=Tensor[(1, 64, 25, 5), float32] */;
    # kws  %50 = nn.conv2d(%49, %param37_weight, padding=[0, 0, 0, 0], channels=64, kernel_size=[1, 1]) /* ty=Tensor[(1, 64, 25, 5), float32] */;
    # kws  %66 = nn.conv2d(%65, %param49_weight, padding=[0, 0, 0, 0], channels=64, kernel_size=[1, 1]) /* ty=Tensor[(1, 64, 25, 5), float32] */;
    [[64, 64, (1, 1), (1, 1), (0, 0), (1, 1), 1, False],[[25, 5]]],

    # kws  %10 = nn.conv2d(%9, %param7_weight, padding=[1, 1, 1, 1], groups=64, channels=64, kernel_size=[3, 3]) /* ty=Tensor[(1, 64, 25, 5), float32] */;
    # kws  %26 = nn.conv2d(%25, %param19_weight, padding=[1, 1, 1, 1], groups=64, channels=64, kernel_size=[3, 3]) /* ty=Tensor[(1, 64, 25, 5), float32] */;
    # kws  %42 = nn.conv2d(%41, %param31_weight, padding=[1, 1, 1, 1], groups=64, channels=64, kernel_size=[3, 3]) /* ty=Tensor[(1, 64, 25, 5), float32] */;
    # kws  %58 = nn.conv2d(%57, %param43_weight, padding=[1, 1, 1, 1], groups=64, channels=64, kernel_size=[3, 3]) /* ty=Tensor[(1, 64, 25, 5), float32] */;
    [[64, 64, (3, 3), (1, 1), (1, 1), (1, 1), 64, False],[[25, 5]]],



    # imgcl  %0 = nn.conv2d(%data_0, %param1_weight, padding=[1, 1, 1, 1], channels=16, kernel_size=[3, 3]) /* ty=Tensor[(1, 16, 32, 32), float32] */;
    [[3, 16, (3, 3), (1, 1), (1, 1), (1, 1), 1, False],[[32, 32]]],
    # imgcl  %7 = nn.conv2d(%6, %param6_weight, padding=[1, 1, 1, 1], channels=16, kernel_size=[3, 3]) /* ty=Tensor[(1, 16, 32, 32), float32] */;
    # imgcl  %14 = nn.conv2d(%13, %param11_weight, padding=[1, 1, 1, 1], channels=16, kernel_size=[3, 3]) /* ty=Tensor[(1, 16, 32, 32), float32] */;
    [[16, 16, (3, 3), (1, 1), (1, 1), (1, 1), 1, False],[[32, 32]]],
    # imgcl  %23 = nn.conv2d(%22, %param17_weight, strides=[2, 2], padding=[0, 0, 0, 0], channels=32, kernel_size=[1, 1]) /* ty=Tensor[(1, 32, 16, 16), float32] */;
    [[16, 32, (1, 1), (2, 2), (0, 0), (1, 1), 1, False],[[32, 32]]],
    # imgcl  %24 = nn.conv2d(%22, %param19_weight, strides=[2, 2], padding=[1, 1, 1, 1], channels=32, kernel_size=[3, 3]) /* ty=Tensor[(1, 32, 16, 16), float32] */;
    [[16, 32, (3, 3), (2, 2), (1, 1), (1, 1), 1, False],[[32, 32]]],
    # imgcl  %31 = nn.conv2d(%30, %param24_weight, padding=[1, 1, 1, 1], channels=32, kernel_size=[3, 3]) /* ty=Tensor[(1, 32, 16, 16), float32] */;
    [[32, 32, (3, 3), (1, 1), (1, 1), (1, 1), 1, False],[[16, 16]]],
    # imgcl  %41 = nn.conv2d(%40, %param30_weight, strides=[2, 2], padding=[0, 0, 0, 0], channels=64, kernel_size=[1, 1]) /* ty=Tensor[(1, 64, 8, 8), float32] */;
    [[32, 64, (1, 1), (2, 2), (0, 0), (1, 1), 1, False],[[16, 16]]],
    # imgcl  %42 = nn.conv2d(%40, %param32_weight, strides=[2, 2], padding=[1, 1, 1, 1], channels=64, kernel_size=[3, 3]) /* ty=Tensor[(1, 64, 8, 8), float32] */;
    [[32, 64, (3, 3), (2, 2), (1, 1), (1, 1), 1, False],[[16, 16]]],
    # imgcl  %49 = nn.conv2d(%48, %param37_weight, padding=[1, 1, 1, 1], channels=64, kernel_size=[3, 3]) /* ty=Tensor[(1, 64, 8, 8), float32] */;
    [[64, 64, (3, 3), (1, 1), (1, 1), (1, 1), 1, False],[[8, 8]]],

    
    ]

# test configs
ITER_NUM = 3
atol = 1e-4

IMPL_VERSION = 1

# conv2d function definition
class Conv2dFunction(Function):

    @staticmethod
    def forward(ctx, input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, v=True):
        output = F.conv2d(input, weight,  bias, stride, padding, dilation, groups)

        ctx.save_for_backward(input, weight, bias)
        ctx.stride = stride
        ctx.padding = padding 
        ctx.dilation = dilation
        ctx.groups = groups
        ctx.v = v

        return output

    @staticmethod
    def backward(ctx, grad_output):

        input, weight, bias = ctx.saved_tensors
        stride = ctx.stride
        padding = ctx.padding 
        dilation = ctx.dilation
        groups = ctx.groups
        grad_input = grad_weight = grad_bias = None

        #print(grad_output.sum(), input.sum(), weight.sum(), bias.sum() if bias is not None else "No bias")
        if ctx.needs_input_grad[0]:
            if ctx.v == 0 or ctx.v == 1 or ctx.v == 2:
                # pytorch reference model
                grad_input = torch.nn.grad.conv2d_input(input.shape, weight, grad_output, stride, padding, dilation, groups)
            #elif ctx.v == 1:
            #    # reference function
            #    pass
            elif ctx.v == 2:
                # tvm version
                pass                


        if ctx.needs_input_grad[1]:
            if ctx.v == 0:
                # pytorch reference model
                grad_weight = torch.nn.grad.conv2d_weight(input, weight.shape, grad_output, stride, padding, dilation, groups) 

            elif ctx.v == 1:

                if groups == 1: #normal conv

                    # tvm version
                    in_channels = input.shape[1]
                    out_channels = grad_output.shape[1]
                    min_batch = input.shape[0]
                    kernel_size = weight.shape[2:]

                    # Transpose input to (C_in, N, H, W)
                    input_t = input.permute(1, 0, 2, 3)
                    # Reshape to (C_in * N, 1, H, W)
                    input_t = input_t.reshape(in_channels * min_batch, 1, input.shape[2], input.shape[3])
                    #print('input_t shape:', input_t.shape)

                    # Transpose grad_output to (C_out, N, H_out, W_out)
                    grad_output_t = grad_output.permute(1, 0, 2, 3)
                    # Reshape to (C_out * N, 1, H_out, W_out)
                    grad_output_t = grad_output_t.reshape(out_channels * min_batch, 1, grad_output.shape[2], grad_output.shape[3])
                    #print('grad_output_t shape:', grad_output_t.shape)

                    #print('Operand shapes: ', input_t.shape, grad_output_t.shape)

                    # Perform convolution
                    grad_weight = F.conv2d(
                        input=input_t,
                        weight=grad_output_t,
                        bias=None,
                        stride=dilation,
                        padding=padding, # padding ,
                        dilation=stride,
                        groups=1  
                    )
                    #print('grad_weight shape after conv2d:', grad_weight.shape)



                    # Reshape to (C_out, C_in, K_h, K_w)
                    # this code should be simplified and unified in the sub cases!
                    if stride[0] == 1 and stride[1] == 1:
                        # Reshape and sum over batch
                        grad_weight = grad_weight.view(in_channels, min_batch, out_channels, kernel_size[0], kernel_size[1])
                        #print('grad_weight shape before permute:', grad_weight.shape)
                        grad_weight = grad_weight.permute(2, 1, 0, 3, 4)  # (C_out, C_in, K_h, K_w)
                        #print('grad_weight shape after permute:', grad_weight.shape)
                        grad_weight = grad_weight.sum(dim=1)  # Sum over N (accumulate)
                        #print('grad_weight shape after sum:', grad_weight.shape)
                    else:
                        print(padding)
                        in_h, in_w = input.shape[2], input.shape[3]
                        grad_h, grad_w = grad_output.shape[2], grad_output.shape[3]
                        # infer shape of grad_weight
                        padded_weight_grad_h = (
                            in_h - (grad_h - 1) * stride[0] - 1 + padding[0] + padding[0]
                        ) // dilation[0] + 1
                        padded_weight_grad_w = (
                            in_w - (grad_w - 1) * stride[1] - 1 + padding[1] + padding[1]
                        ) // dilation[1] + 1
                        grad_weight = grad_weight.view( 
                            min_batch, in_channels, out_channels, padded_weight_grad_h, padded_weight_grad_w,
                        )
                        grad_weight = grad_weight.sum(dim=0)
                        grad_weight = grad_weight.permute(1, 0, 2, 3)

                        assert padded_weight_grad_h >= kernel_size[0]
                        assert padded_weight_grad_w >= kernel_size[1]
                        if padded_weight_grad_h > kernel_size[0] or padded_weight_grad_w > kernel_size[1]:
                            grad_weight = grad_weight.narrow(2, 0, kernel_size[0]).narrow(3, 0, kernel_size[1])   

                else:
                    # reference function taken from tiny-training
                    #only used for depthwise convolution

                    in_channels = input.shape[1]
                    out_channels = grad_output.shape[1]
                    min_batch = input.shape[0]

                    grad_output = grad_output.contiguous().repeat(1, in_channels // groups, 1, 1)
                    grad_output = grad_output.contiguous().view(
                        grad_output.shape[0] * grad_output.shape[1], 1, grad_output.shape[2],
                        grad_output.shape[3])

                    input = input.contiguous().view(1, input.shape[0] * input.shape[1],
                                                    input.shape[2], input.shape[3])

                    grad_weight = torch.conv2d(input, grad_output, None, dilation, padding,
                                            stride, in_channels * min_batch)

                    grad_weight = grad_weight.contiguous().view(
                        min_batch, grad_weight.shape[1] // min_batch, grad_weight.shape[2],
                        grad_weight.shape[3])

                    grad_weight = grad_weight.sum(dim=0).view(
                        in_channels // groups, out_channels,
                        grad_weight.shape[2], grad_weight.shape[3]).transpose(0, 1).narrow(
                            2, 0, weight.shape[2]).narrow(3, 0, weight.shape[3])

            else :
                raise NotImplementedError("Version is 0, 1, 2")

        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = grad_output.sum((0,2,3)).squeeze(0)

        return grad_input, grad_weight, grad_bias, None, None, None, None, None
    

# generate test list from configs
test_list = []
for config in configs:
    if len(config[1]) == 0:
        continue
    for input_shape in config[1]:
        test_list.append({
            'config': config[0], 
            'input_shape': input_shape,
            'testBatch': False,
            'testGM': False,
            'testTVM': False,
            })


def compute_loss(tensor, with_linear=True, n_out_class = 2):
    if not with_linear:
        return tensor.sum()
    
    tensor = tensor.flatten(1)
    num_channels = tensor.size(-1)
    classifier = nn.Linear(num_channels, n_out_class)
    return classifier(tensor).sum()
    


# iterate over the test list
for t_idx in range(len(test_list)):
    test_item = test_list[t_idx]
    in_ch, out_ch, kernel_size, stride, padding, dilation, groups, use_biases = test_item['config']
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size, kernel_size)
    if isinstance(stride, int):
        stride = (stride, stride)
    if isinstance(padding, int):
        padding = (padding, padding)
    if isinstance(dilation, int):
        dilation = (dilation, dilation)
    
    print('--'*30)
    print(f"Test with conv params =[{test_item['config']}] and tensor shape {test_item['input_shape']}")
    print('--'*30)


    ####################################################
    # test su mini batch data 
    # obj: verify that sample-by-sample works as mini-batch backpropagation
    ####################################################
    print('\n\%%%% test on mini batch data %%%%\n')
    testPassed = True
    for i_iter in range(ITER_NUM):
        # initialize pythorch model
        conv_GM = nn.Conv2d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
            bias=use_biases,
            groups=groups,
            )
        weight = conv_GM.weight

        # initialize handwritten conv2d function
        conv_manual = Conv2dFunction()

        # initialize input
        mini_batch = 128
        mb_data = torch.randn(mini_batch, in_ch, *test_item['input_shape'], requires_grad=True)

        # Compute gradients on nn.conv2d as the golden model
        mb_data.grad = None
        weight.grad = None
        output = conv_GM(mb_data)
        output.retain_grad()
        loss = compute_loss(output)
        loss.backward()

        #store dummy_input.grad and weight.grad
        input_grad_GM = mb_data.grad.clone()
        weight_grad_GM = weight.grad.clone()
        output_data_GM = output.data.clone()


        # Compute gradients on conv_manual
        mb_data.grad = None
        weight.grad = None
        outputs_manual = []
        #print(weight.size())
        for i in range(mini_batch):
            # apply conv_manual to each mini batch
            y = conv_manual.apply(mb_data[i:i+1], weight, None, stride, padding, dilation, groups, 0)            
            outputs_manual.append(y.clone())
            y.backward(output.grad[i:i+1])

        #concat outputs_manual
        outputs_manual = torch.cat(outputs_manual, dim=0)

        #print(mb_data.grad.size())
        # Check if gradients match
        check_weight_grad = torch.allclose(weight_grad_GM, weight.grad, atol=atol)
        check_input_grad = torch.allclose(input_grad_GM, mb_data.grad, atol=atol)
        check_output_data = torch.allclose(output_data_GM, outputs_manual, atol=atol)

        # update testPassed
        print(f"Iteration: {i_iter} | [Checks] Weight Grad: {check_weight_grad}, Input Grad: {check_input_grad}, Output Data: {check_output_data}")
        testPassed = testPassed and check_weight_grad and check_input_grad and check_output_data

    print( "Test passed:", testPassed)
    test_item['testBatch'] = testPassed

    ####################################################
    # test su single data point
    # obj: verify that the handwritten conv2d function works on a single data point
    ####################################################
    print('\n\%%%% test on single data point: custom implem vs. GM %%%%\n')
    testPassed = True
    for i_iter in range(ITER_NUM):

        # initialize pythorch model
        conv_GM = nn.Conv2d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
            bias=use_biases,
            groups=groups,
            )
        weight = conv_GM.weight

        # initialize handwritten conv2d function
        conv_manual = Conv2dFunction()

        # initialize input (single data point )
        dummy_input = torch.randn(1, in_ch, *test_item['input_shape'], requires_grad=True)

        # Compute gradients on nn.conv2d
        dummy_input.grad = None
        weight.grad = None
        output = conv_GM(dummy_input)
        output.retain_grad()
        loss = compute_loss(output)
        loss.backward()

        #store dummy_input.grad and weight.grad
        input_grad_GM = dummy_input.grad.clone()
        weight_grad_GM = weight.grad.clone()
        output_data_GM = output.data.clone()

        # Compute gradients on conv_manual
        dummy_input.grad = None
        weight.grad = None
        y = conv_manual.apply(dummy_input, weight, None, stride, padding, dilation, groups, IMPL_VERSION)
        outputs_manual = y.clone()
        y.backward(output.grad)
        #print("Manual Input grad:", dummy_input.grad.sum(), weight.grad.sum())

        # Check if gradients match
        check_weight_grad = torch.allclose(weight_grad_GM, weight.grad, atol=atol)
        check_input_grad = torch.allclose(input_grad_GM, dummy_input.grad, atol=atol)
        check_output_data = torch.allclose(output_data_GM, outputs_manual, atol=atol)

        # update testPassed
        print(f"Iteration: {i_iter} | [Checks] Weight Grad: {check_weight_grad}, Input Grad: {check_input_grad}, Output Data: {check_output_data}")
        testPassed = testPassed and check_weight_grad and check_input_grad and check_output_data

    print( "Test passed:", testPassed)
    test_item['testGM'] = testPassed

    ####################################################
    # test su single data point
    # obj: verify that the handwritten conv2d function works on a single data point
    ####################################################
    print('\n\%%%% test on single data point: custom implem vs. GM %%%%\n')
    testPassed = True
    for i_iter in range(ITER_NUM):
        # initialize pythorch model
        conv_GM = nn.Conv2d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
            bias=use_biases,
            groups=groups,
            )
        weight = conv_GM.weight

        # initialize input (single data point )
        dummy_input = torch.randn(1, in_ch, *test_item['input_shape'], requires_grad=True)

        # Compute gradients on nn.conv2d
        dummy_input.grad = None
        weight.grad = None
        output = conv_GM(dummy_input)
        output.retain_grad()
        loss = compute_loss(output)
        loss.backward()

        #store dummy_input.grad and weight.grad
        input_grad_GM = dummy_input.grad.clone()
        weight_grad_GM = weight.grad.clone()
        output_data_GM = output.data.clone()




        # check conv2d vs. handwritten conv2d
        onnx_path = os.path.join(os.path.dirname(__file__), "test.onnx")
        torch.onnx.export(conv_GM, dummy_input, onnx_path, opset_version=10,
                    export_params=True, do_constant_folding=False, training=torch.onnx.TrainingMode.TRAINING)
        conv_GM_onnx = onnx.load(onnx_path)
        # Check that the IR is well formed
        onnx.checker.check_model(conv_GM_onnx)
        
        mod, params = relay.frontend.from_onnx(conv_GM_onnx)
        # method = {full_bp, last_only, bias_only}

    
        #print('going to convert')
        mod = relay.transform.InferType()(mod)
        #print('converted')

        call = mod['main'].body 
        assert isinstance(call, relay.expr.Call), "Expected a Call node"
        call_op = str(call.op)
        print(
            f"[AutoDiff][{call.op}] #num of args:",
            len(call.args),
            [type(_) for _ in call.args],
        )
        from compilation.autodiff.training_graph import TRAINING_LAYER_MAP

        if call_op not in TRAINING_LAYER_MAP:
            raise NotImplementedError(
                f"[AutoDiff] |{call.op}| not registered in TRAINING_LAYER_MAP"
            )
        
        wrapper_grad_fn = TRAINING_LAYER_MAP[call_op]
        # transform output.grad to grad_output
        grad_output = relay.expr.var("grad_output", relay.ty.TensorType(call.checked_type.shape, call.checked_type.dtype))
        #print('grad_output: ', grad_output)
        gs_fw, grad_fn, vars_o, vars_o_names = wrapper_grad_fn(call, grad_output, call_op, call_op)
        #print('\n\ngrad:\n', grad_fn)
        expr = relay.Function([grad_output]+vars_o, relay.Tuple(grad_fn))

        mod = tvm.IRModule.from_expr(expr)
        #print('\n\nmod:\n', mod)
        mod = relay.transform.InferType()(mod)


        # TVM setup
        grad_out_np = output.grad.detach().numpy().astype("float32")
        conv2d_x_np = dummy_input.detach().numpy().astype("float32")
        #print('grad_out_np:\n', grad_out_np)
        node_activations = [ grad_out_np, conv2d_x_np ]
        # Build & Run
        target = "llvm"
        with tvm.transform.PassContext(opt_level=1):
            lib = relay.build(mod, target=target)
        dev = tvm.cpu()
        module = tvm.contrib.graph_executor.GraphModule(lib["default"](dev))
        for tens_inp, param in zip(node_activations, lib.ir_mod["main"].params):
            module.set_input(param.name_hint, tens_inp)
        # run
        module.run()

        # get output
        grad_inp_np = module.get_output(0).numpy()
        grad_weight_np = module.get_output(1).numpy()
        #print('grad_inp_np:', grad_inp_np.shape)
        #print('grad_weight_np:', grad_weight_np.shape)

        #print(weight_grad_GM.size())

        # Check if gradients match with the golden model
        check_weight_grad = np.allclose(weight_grad_GM.numpy(), grad_weight_np, atol=atol)
        check_input_grad = np.allclose(input_grad_GM.numpy(), grad_inp_np, atol=atol)

        # update testPassed
        print(f"Iteration: {i_iter} | [Checks] Weight Grad: {check_weight_grad}, Input Grad: {check_input_grad}")
        testPassed = testPassed and check_weight_grad and check_input_grad

        #print the weight tensors but remove the single dimensions
        #print('GM:\n',weight_grad_GM.numpy().flatten().reshape(64,64))
        #print('TVM:\n',grad_weight_np.flatten().reshape(64,64))
        #print('GM:\n',weight_grad_GM.numpy().flatten().reshape(16,8))
        #print('TVM:\n',grad_weight_np.flatten().reshape(16,8))
        #exit()

    print( "Test passed:", testPassed)
    test_item['testTVM'] = testPassed



# print stats
print('\n\n'+ '***'*10)
print('Final Test Results')
print('***'*10)
# generate test list from configs
for i,test_item in enumerate(test_list):
    print(f"Test {i}: {test_item['testBatch']} {test_item['testGM']} {test_item['testTVM']}")










