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





# config vector [[n_channels, num_groups, affine],[[in_h1, in_w1], [in_h2, in_w2], ...]]
configs = [
    [[4, False],[[9]]],
    [[23, False],[[4]]],
    [[66, False],[[9]]],
    [[90, False],[[4]]],
    [[3, False],[[2]]],
    [[1, False],[[90]]],
    ]

# test configs
ITER_NUM = 3
atol = 1e-4
INSTANCENORM_EPS=1e-5 

IMPL_VERSION = 0

# instancenorm function definition
class InstanceNormFunction(Function):
    @staticmethod
    def forward(ctx, input, gamma, beta, eps=1e-5):
        N, C, HW = input.shape
        eps= torch.Tensor([eps])
        # Reshape to (N * C, H * W)
        x = input.view(N * C, -1)
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)


        # Normalize
        xmu = (x - mean) 
        std_inv = 1 / torch.sqrt(var + eps) 
        x_hat = xmu * std_inv
        x_hat = x_hat.view(N, C, HW)

        # Save for backward
        ctx.save_for_backward(xmu, x_hat, gamma, var, eps)
        if gamma == None:
            return x_hat
        else:
            # Scale and shift
            return gamma.view(1, C, 1, 1) * x_hat + beta.view(1, C, 1, 1)

    @staticmethod
    def backward(ctx, grad_output):
        xmu, x_hat, gamma, var, eps = ctx.saved_tensors
        N, C, HW = grad_output.shape

        if gamma is None:
            grad_gamma = None
            grad_beta = None
            dx_hat = grad_output
        else:
            # Grad w.r.t. gamma and beta
            grad_gamma = (grad_output * x_hat).sum(dim=(0, 2))
            grad_beta = grad_output.sum(dim=(0, 2))
            dx_hat = grad_output * gamma.view(1, C, 1)


        # from: https://kratzert.github.io/2016/02/12/understanding-the-gradient-flow-through-the-batch-normalization-layer.html
        dx_hat = dx_hat.view(N * C, -1)
        x_hat_flat = x_hat.view(N * C, -1)
        std_inv = 1 / torch.sqrt(var + eps) 

        # Grad w.r.t. input
        m = HW
        sqrtvar = torch.sqrt(var + eps)
        ivar = 1 / sqrtvar
        #print(dx_hat.size(), ivar.size())

        # step 7
        dxmu1 = dx_hat * ivar
        #print('dxmu1:', dxmu1.size())

        #print(xmu.size(), dx_hat.size())
        divar = (xmu * dx_hat).sum(dim=1, keepdim=True)
        #print('divar:', divar.size())
        
        # step 6
        #dsqrtvar = divar * (-1. / sqrtvar**2)
        # step 5
        #dvar = 0.5 * ( 1 / sqrtvar) * dsqrtvar

        # step 6 and 5
        dvar = -0.5 *  divar * (1. / sqrtvar**3)
        #print('dvar:', dvar.size())

        # step 4
        dsq = 1/m * torch.ones_like(dx_hat) * dvar
        #print('dsq:', dsq.size())

        # step 3
        dxmu2 = 2 * xmu * dsq
        #print('dxmu2:', dxmu2.size())

        #step 2
        dx1 = dxmu1 + dxmu2
        #print('dx1:', dx1.size())

        du = -1 * (dxmu1+ dxmu2).sum(dim=1, keepdim = True)
        #print('du:', du.size())

        # step 1
        dx2 = 1/m * torch.ones_like(dx_hat) * du
        #print('dx2:', dx2.size())

        #step 0 
        dx = dx1 + dx2
        #print('dx:', dx.size())

        
        dx = dx.view(N, C, HW)

        return dx, grad_gamma, grad_beta, None
    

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
    n_channels, affine = test_item['config']
    in_ch = out_ch = n_channels
    print('--'*30)
    print(f"Test with tensors of {n_channels} n_channels and size {test_item['input_shape']}")
    print('--'*30)


    ####################################################
    # test su mini batch data and sigle data point
    # obj: verify that sample-by-sample works as mini-batch backpropagation
    ####################################################
    
    for test_name, mini_batch in {'testGM': 1, 'testBatch': 128}.items():
        if mini_batch == 1:
            print('\n%%%% test on single data point: custom implem vs. GM %%%%\n')
        else:
            print('\n\%%%% test on mini batch data %%%%\n')

        testPassed = True
        for i_iter in range(ITER_NUM):
            # initialize pythorch model
            instancenorm_GM = nn.InstanceNorm1d(
                out_ch,
                eps=INSTANCENORM_EPS, 
                affine=affine
            )

            # initialize handwritten instancenorm function
            instancenorm_manual = InstanceNormFunction()

            # initialize input
            mb_data = torch.randn(mini_batch, in_ch, *test_item['input_shape'], requires_grad=True)

            # Compute gradients on nn.conv2d as the golden model
            mb_data.grad = None
            output = instancenorm_GM(mb_data)
            output.retain_grad()
            loss = compute_loss(output)
            loss.backward()

            #store dummy_input.grad and weight.grad
            input_grad_GM = mb_data.grad.clone()
            output_data_GM = output.data.clone()


            # Compute gradients on instancenorm_manual
            mb_data.grad = None
            outputs_manual = []
            for i in range(mini_batch):
                # apply conv_manual to each mini batch
                y = instancenorm_manual.apply(
                    mb_data[i:i+1], None, None, INSTANCENORM_EPS)            
                outputs_manual.append(y.clone())
                y.backward(output.grad[i:i+1])

            #concat outputs_manual
            outputs_manual = torch.cat(outputs_manual, dim=0)

            # Check if gradients match
            check_input_grad = torch.allclose(input_grad_GM, mb_data.grad, atol=atol)
            check_output_data = torch.allclose(output_data_GM, outputs_manual, atol=atol)

            #print('\n\npytorch:\n', input_grad_GM)
            #print('\n\nmanual:\n', mb_data.grad)

            # update testPassed
            print(f"Iteration: {i_iter} | [Checks]  Input Grad: {check_input_grad}, Output Data: {check_output_data}")
            testPassed = testPassed and check_input_grad and check_output_data
            
        
        print( "Test passed:", testPassed)
        test_item[test_name] = testPassed


    ####################################################
    # test su single data point on TVM
    # obj: verify that the handwritten conv2d function works on a single data point
    ####################################################
    print('\n\%%%% test on single data point: TVM vs. GM %%%%\n')
    testPassed = True
    for i_iter in range(ITER_NUM):
        # initialize pythorch model
        instancenorm_GM = nn.InstanceNorm1d(
            out_ch,
            eps=INSTANCENORM_EPS, 
            affine=affine
        )

        # initialize input (single data point )
        dummy_input = torch.randn(1, in_ch, *test_item['input_shape'], requires_grad=True)

        # Compute gradients on nn.conv2d
        dummy_input.grad = None
        output = instancenorm_GM(dummy_input)
        output.retain_grad()
        loss = compute_loss(output)
        loss.backward()

        #store dummy_input.grad and weight.grad
        input_grad_GM = dummy_input.grad.clone()
        output_data_GM = output.data.clone()

        # check conv2d vs. handwritten conv2d
        onnx_path = os.path.join(os.path.dirname(__file__), "test.onnx")
        torch.onnx.export(instancenorm_GM, dummy_input, onnx_path, opset_version=10,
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
        
        #print('test vector shape:', module.get_output(2).shape)
        #print('test vector:\n', module.get_output(2).numpy())

        # Check if gradients match with the golden model
        check_input_grad = np.allclose(input_grad_GM.numpy(), grad_inp_np, atol=atol)

        # update testPassed
        print(f"Iteration: {i_iter} | [Checks] Input Grad: {check_input_grad}")
        testPassed = testPassed and check_input_grad

    print( "Test passed:", testPassed)
    test_item['testTVM'] = testPassed



# print stats
print('\n\n'+ '***'*10)
print('Final Test Results')
print('***'*10)
# generate test list from configs
for i,test_item in enumerate(test_list):
    print(f"Test {i}: {test_item['testBatch']} {test_item['testGM']} {test_item['testTVM']}")










