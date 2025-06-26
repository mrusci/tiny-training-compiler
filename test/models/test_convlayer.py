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
from compilation.convert_onnx_relay_train import  convert_onnx_to_relay_training_graph



import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
import onnx
import numpy as np


# test configs
ITER_NUM = 5
atol = 1e-2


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

def read_conv_params(config):
    in_ch, out_ch, kernel_size, stride, padding, dilation, groups, use_biases = config
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size, kernel_size)
    if isinstance(stride, int):
        stride = (stride, stride)
    if isinstance(padding, int):
        padding = (padding, padding)
    if isinstance(dilation, int):
        dilation = (dilation, dilation)
    return in_ch, out_ch, kernel_size, stride, padding, dilation, groups, use_biases

def conv_layer_1(config):
    in_ch, out_ch, kernel_size, stride, padding, dilation, groups, use_biases = read_conv_params(config)

    model = nn.Sequential(
        nn.Conv2d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
            bias=use_biases,
            groups=groups,
            ),
        nn.GroupNorm(num_groups=out_ch//8, num_channels=out_ch, eps=1e-05, affine=True),
        nn.ReLU(),
        nn.Flatten() #always add Flatten
    )
    
    # params list must be ordered like the TVM output fucntion
    if use_biases == True:
        params = [model[1].bias, model[1].weight, None, None, model[0].bias, model[0].weight]
    else:
        params = [model[1].bias, model[1].weight, None, None, model[0].weight]
    return model, params

def conv_layer_2(config):
    in_ch, out_ch, kernel_size, stride, padding, dilation, groups, use_biases = read_conv_params(config)

    model = nn.Sequential(
        nn.Conv2d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
            bias=use_biases,
            groups=groups,
            ),
        nn.GroupNorm(num_groups=out_ch//8, num_channels=out_ch, eps=1e-05, affine=True),
        nn.ReLU(),
        nn.Conv2d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
            bias=use_biases,
            groups=groups,
            ),
        nn.GroupNorm(num_groups=out_ch//8, num_channels=out_ch, eps=1e-05, affine=True),
        nn.ReLU(),
        nn.Flatten() #always add Flatten
    )
    
    # params list must be ordered like the TVM output fucntion
    if use_biases == True:
        params = [model[4].bias, model[4].weight, None, None, model[0].bias, model[3].weight, 
                model[1].bias, model[1].weight, None, None, model[0].bias, model[0].weight]
    else:
        params = [model[4].bias, model[4].weight, None, None, model[3].weight, 
                model[1].bias, model[1].weight, None, None, model[0].weight]
    return model, params

def conv_layer_3(config):
    in_ch_0, out_ch_0, kernel_size_0, stride_0, padding_0, dilation_0, groups_0, use_biases_0 = read_conv_params(config[0])
    in_ch_1, out_ch_1, kernel_size_1, stride_1, padding_1, dilation_1, groups_1, use_biases_1 = read_conv_params(config[1])
    kernel_size_pad, stride_pad = config[2]
    model = nn.Sequential(
        nn.Conv2d(
            in_channels=in_ch_0,
            out_channels=out_ch_0,
            kernel_size=kernel_size_0,
            padding=padding_0,
            stride=stride_0,
            bias=use_biases_0,
            groups=groups_0,
            ),
        nn.GroupNorm(num_groups=out_ch_0//8, num_channels=out_ch_0, eps=1e-05, affine=True),
        nn.ReLU(),
        nn.Conv2d(
            in_channels=in_ch_1,
            out_channels=out_ch_1,
            kernel_size=kernel_size_1,
            padding=padding_1,
            stride=stride_1,
            bias=use_biases_1,
            groups=groups_1,
            ),
        nn.GroupNorm(num_groups=out_ch_1//8, num_channels=out_ch_1, eps=1e-05, affine=True),
        nn.ReLU(),
        nn.AvgPool2d(kernel_size_pad, stride_pad ),
        nn.Flatten() #always add Flatten
    )
    
    # params list must be ordered like the TVM output fucntion
    if use_biases_1 == True:
        params = [ model[4].bias, model[4].weight, None, None, model[3].bias, model[3].weight ]
    else:
        params = [ model[4].bias, model[4].weight, None, None, model[3].weight ]
    if use_biases_0 == True:
        params += [ model[1].bias, model[1].weight, None, None, model[0].bias, model[0].weight]
    else:
        params += [ model[1].bias, model[1].weight, None, None, model[0].weight]

    return model, params

def lin_layer_1(config):
    out_features, in_features, use_biases = config

    model = nn.Sequential(
        nn.Linear(
            in_features =in_features,
            out_features =out_features,
            bias=use_biases,
            ),
        nn.ReLU(),
        nn.Flatten() #always add Flatten
    )
    
    # params list must be ordered like the TVM output fucntion
    if use_biases == True:
        params = [model[0].bias, model[0].weight]
    else:
        params = [ model[0].weight ]
    return model, params

# config vector [[in_ch, out_ch, kernel_size, stride, padding, dilation, groups, use_biases],[[in_h1, in_w1], [in_h2, in_w2], ...]]
configs = [
    [conv_layer_3, 
     [ [64, 64, (3, 3), (1, 1), (1, 1), (1, 1), 64, True],
       [64, 64, (1, 1), (1, 1), (0, 0), (1, 1), 1, False],
       [2,2] ] ,[[64, 32, 32]]],
    [conv_layer_1, [64, 64, (1, 1), (1, 1), (0, 0), (1, 1), 1, False],[[64, 25, 5]]],
    [conv_layer_1, [64, 64, (3, 3), (1, 1), (1, 1), (1, 1), 1, False],[[64, 32, 32]]],
    [conv_layer_2, [64, 64, (3, 3), (1, 1), (1, 1), (1, 1), 1, False],[[64, 32, 32]]],
    [lin_layer_1, [64, 64, True],[[64]]],
    [lin_layer_1, [64, 31, True],[[31]]],
    [lin_layer_1, [65, 64, True],[[64]]],
    ]




# generate test list from configs
test_list = []
for config in configs:
    if len(config[1]) == 0:
        continue
    for input_shape in config[2]:
        test_list.append({
            'func_name': config[0], 
            'config': config[1], 
            'input_shape': input_shape,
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
    model_func = test_item['func_name']
    model_GM, params_GM = model_func(test_item['config'])

    print('--'*30)
    print(f"Test with params =[{test_item['config']}] and tensor shape {test_item['input_shape']}")
    print('--'*30)

    ####################################################
    # test su single data point
    # obj: verify that the handwritten conv2d function works on a single data point
    ####################################################
    print('\n\%%%% test on a mini batch point: TVM vs. GM %%%%\n')
    testPassed = True
    mini_batch = 4
    # build TVM model
    dummy_input = torch.randn(1, *test_item['input_shape'], requires_grad=True)
    onnx_path = os.path.join(os.path.dirname(__file__), "test.onnx")
    torch.onnx.export(model_GM, dummy_input, onnx_path, opset_version=10,
                export_params=True, do_constant_folding=False, training=torch.onnx.TrainingMode.TRAINING)
    
    
    fwd_mod, bwd_mod, params = convert_onnx_to_relay_training_graph(onnx_path, append_loss=False)

    print(params.keys())
    print(bwd_mod)

    ###########
    # build and run FW firts
    ###########
    # TVM setup

    # Build FW and BW modules
    with tvm.transform.PassContext(opt_level=1):
        lib_fw = relay.build(fwd_mod, target="llvm")
        lib_bw = relay.build(bwd_mod, target="llvm")
    dev = tvm.cpu()
    module_fw = tvm.contrib.graph_executor.GraphModule(lib_fw["default"](dev))
    module_bw = tvm.contrib.graph_executor.GraphModule(lib_bw["default"](dev))


    for i_iter in range(ITER_NUM):

        # initialize input (single data point )
        dummy_input = torch.randn(mini_batch, *test_item['input_shape'], requires_grad=True)

        # Compute gradients on nn.conv2d
        dummy_input.grad = None
        for weight in params_GM:
            if weight is not None:
                weight.grad = None
        output = model_GM(dummy_input)
        output.retain_grad()
        loss = compute_loss(output)
        loss.backward()

        #store dummy_input.grad and weight.grad
        input_grad_GM = dummy_input.grad.clone()
        weight_grad_GM = []
        for weight in params_GM:
            if weight is not None:
                weight_grad_GM.append(weight.grad.clone() )
            else:
                weight_grad_GM.append(None)
        output_data_GM = output.data.clone()
        output_grad_GM = output.grad.clone()


        # Run FW over the minibatch on TVM
        outputs = []
        for m in range(mini_batch):
            data_input = dummy_input[m:m+1].detach().numpy().astype("float32")
            #print(data_input.shape)
            for p in  lib_fw.ir_mod["main"].params:
                if 'data' in p.name_hint:
                    module_fw.set_input(p.name_hint, data_input)
                elif p.name_hint in params.keys():
                    #print(p.name_hint)
                    module_fw.set_input(p.name_hint, params[p.name_hint].astype("float32"))
                else:
                    #print('missing output')
                    exit(1)
            
            # run
            module_fw.run()

            num_outputs = module_fw.get_num_outputs()
            #print("Number of outputs:", num_outputs)

            for i_out in range(num_outputs):
                output = module_fw.get_output(i_out).numpy()
                #print(f"Output {i_out}:", output.shape)
                if m == 0:
                    outputs.append([output])
                else:
                    outputs[i_out].append(output)

        #print('output data size is: ', output_data_GM.size())
        result_fw = np.concatenate(outputs[0], axis=0)
        #print(result_fw.shape)
        #verigy the last output
        check_output = np.allclose(output_data_GM.numpy(), result_fw, atol=atol)
        print(f"Iteration: {i_iter} | [Checks] FW Output: {check_output}")
        testPassed = testPassed and check_output

        #print(len(lib_bw.ir_mod["main"].params))
        # Run BW over the minibatch on TVM
        grad_weights = []
        for m in range(mini_batch):
            data_input = dummy_input[m:m+1].detach().numpy().astype("float32")
            cnt = 0
            for p in  lib_bw.ir_mod["main"].params:
                if 'data' in p.name_hint:
                    module_bw.set_input(p.name_hint, data_input)
                elif p.name_hint in params.keys():
                    #print(p.name_hint)
                    module_bw.set_input(p.name_hint, params[p.name_hint].astype("float32"))
                elif 'grad_output' in p.name_hint:
                    #print('grad_output')
                    #grad_output = result_fw[m:m+1]
                    grad_output = output_grad_GM[m:m+1].detach().numpy().astype("float32")
                    #print(grad_output.shape)
                    module_bw.set_input(p.name_hint, grad_output)
                else:
                    # other outputs
                    grad_output = outputs[1+cnt][m]
                    cnt += 1
                    #print(grad_output.shape)
                    module_bw.set_input(p.name_hint, grad_output)
                    #print('missing output: ', p.name_hint)
            
            # run
            module_bw.run()

            num_outputs = module_bw.get_num_outputs()
            #print("Number of outputs:", num_outputs)


            for i_out in range(num_outputs):
                output = module_bw.get_output(i_out).numpy()
                #print(f"Output {i_out}:", output.shape)
                if m == 0:
                    grad_weights.append([output])
                else:
                    grad_weights[i_out] += output

        for tt in range(len(grad_weights)):
            #print(grad_weights[tt].shape)
            pass

        #print(grad_weights[0].flatten())
        #print(weight_grad_GM[0])
        for i_w, weight_grad in enumerate(weight_grad_GM):
            if weight_grad is not None:
                #print(weight_grad.numpy().shape, grad_weights[i_w].shape)
                check_weight_grad = np.allclose(weight_grad.numpy().flatten(), grad_weights[i_w].flatten(), atol=atol)
                #print(check_weight_grad)
                print(f"Iteration: {i_iter} | [Checks] BW grad with shape {grad_weights[i_w].shape}: {check_weight_grad}")
                if not check_weight_grad:
                    print('Checksums:', np.sum(weight_grad.numpy()) , np.sum(grad_weights[i_w]) )
                    print(weight_grad.numpy().flatten())
                    print(grad_weights[i_w].flatten() )
                testPassed = testPassed and check_weight_grad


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
    print(f"Test {i}: {test_item['testTVM']}")










