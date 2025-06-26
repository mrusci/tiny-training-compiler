TVM_HOME='/home/manuele/Work/tools/tiny-training/third_party/tvm-hack'
PYT_BENCH='/home/manuele/Work/tools/pytorch-benchmarks'
# this generally done with the export
# export PYTHONPATH=$TVM_HOME/python:$PYTHONPATH

import sys
sys.path.insert(0,TVM_HOME+'/python')
sys.path.insert(0,PYT_BENCH)

import torch
from compilation.convert_onnx_relay_train import convert_onnx_to_relay_training_graph, mod_save
### configs ######
# config paths
path_main = '/home/manuele/Work/tools/tiny-training/'
path_model_export = path_main + "ir_zoos/cnn"

model_name = 'icl' ##options = [ 'kws','vww','icl']
onnx_path = "/home/manuele/Work/tools/tiny-training/train_models/test/" + "test.onnx"  # temporary filename for the onnx
models_path = path_main + '/test_backpro/'

##################

if __name__ == '__main__':
    # define mode and a dummy pytorch input
    if model_name == 'kws':     #kws model
        model_path = '/home/manuele/Work/tools/pytorch-benchmarks/examples/builds/kws_gn8_b100/model_0.pth'
        dummy_input = torch.randn(1, 1, 49, 10)
    elif model_name == 'vww':      # vww model
        model_path = '/home/manuele/Work/tools/pytorch-benchmarks/examples/builds/vww_gn8_b100/model_0.pth'
        dummy_input = torch.randn(1, 3, 96, 96)
    elif model_name == 'icl':    # icl model
        model_path = '/home/manuele/Work/tools/pytorch-benchmarks/examples/builds/imgcls_gn8_b100/model_0.pth'
        dummy_input = torch.randn(1, 3, 32, 32)
    else:
        print('model_name NOT recognized')
        exit(1)

    # load the model
    network = torch.load(model_path, map_location=torch.device('cpu'))
    print(network)

    # export model to 
    torch.onnx.export(network, dummy_input, onnx_path, opset_version = 10,
                    export_params = True, do_constant_folding = False, training = torch.onnx.TrainingMode.TRAINING)
    
    # convert the function
    fwd_mod, bwd_mod, params = convert_onnx_to_relay_training_graph(onnx_path)

    
    # save models
    print('Model saved to : ', models_path)
    mod_save(bwd_mod, params, models_path, mode='bw')
    mod_save(fwd_mod, params, models_path, mode='fw')

