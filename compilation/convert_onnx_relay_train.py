import tvm
from tvm import relay
from pathlib import Path

# import compiler function
from compilation.autodiff.auto_diff import appending_loss, bias_only, compute_autodiff
from compilation.ir_utils import ChangeName

import onnx




def mod_save(
    mod,
    params=None,
    path="",
    mode="",
):

    if not Path(path).is_dir():
        print('path do not exist')
        return 0
        Path(path).mkdir()

    with open(Path(path + f"/model_graph_{mode}.relay"),"w") as mod_file:
        #mod_file.write(relay.astext(mod))
        mod_file.write(str(mod))

    if params is not None:
        with open(Path(path + f"/model_params_{mode}.txt"),"wb") as par_file:
            par_file.write(relay.save_param_dict(params=params))
    
    return 1



def onnx_to_relay(onnx_filename, print_model = True):
    onnx_model = onnx.load(onnx_filename)
    # read the size of theoutput node
    # we assume a single output node == number of classes 
    print(onnx_model.graph.output[0].type.tensor_type.shape)
    num_classes = onnx_model.graph.output[0].type.tensor_type.shape.dim[-1].dim_value
    print("[ONNX FRONTEND] The model has output size:", num_classes)

    try:
        onnx.checker.check_model(onnx_model)
    except Exception as e:
        print("[ONNX FRONTEND] The model is not correct")
        raise e
    if print_model:
        # Print a human readable representation of the graph
        print(onnx.helper.printable_graph(onnx_model.graph))
    mod, params = relay.frontend.from_onnx(onnx_model)
    return mod, params, num_classes




# fucntion to extract constants
# from: 
#  
from tvm.relay.expr_functor import ExprMutator, ExprFunctor
from tvm.relay.expr import Call, Let, Var, GlobalVar

class ExtractMetaConstants(ExprMutator):
    def __init__(self):
        super().__init__()
        self.constants = []
        self.cnt_params = 0
        self.cnt_inp = 0

    def visit_call(self, call):
        print('------- call --------')
        print('call.op:', call.op)
        print('call.op:', call.op.name)

        print('len call.args:', len(call.args))
        print('call.attrs:', call.attrs)  
        print('call.type_args:', call.type_args)  

        new_fn = self.visit(call.op)

        # args should be filtered based on the name. to understand!
        new_args = []
        for arg in call.args:
            if isinstance(arg, relay.expr.Constant):
                const_data = arg.data.numpy()
                print('const_data.dtype:', const_data.dtype, const_data.shape)
                # this must be fixed
                if len(const_data.shape) == 1:
                    new_arg = relay.var("param"+str(self.cnt_params)+"_bias", shape=const_data.shape, dtype=str(const_data.dtype))
                    self.cnt_params += 1
                    
                elif len(const_data.shape) > 1:
                    new_arg = relay.var("param"+str(self.cnt_params)+"_weight", shape=const_data.shape, dtype=str(const_data.dtype))
                    self.cnt_params += 1
                else:
                    print ('WARNING: constant with no shape, not supported', call.op)
                    new_arg = self.visit(arg)

            else:
                new_arg = self.visit(arg)
            new_args.append(new_arg)
        return Call(new_fn, new_args, call.attrs, call.type_args, call.span)

    def visit_var(self, var):
        print('------- var --------')
        print('var.name_hint:', var.name_hint)
        var_shape = var.checked_type.shape
        var_dtype = var.checked_type.dtype
        #x.type_annotation.dtype/shape
        new_var = relay.var("data_"+str(self.cnt_inp), shape=var_shape, dtype=var_dtype)
        self.cnt_params += 1

        return  new_var

    def visit_constant(self, const: relay.expr.Constant):
        new_const = relay.const(const.data.numpy())
        np_data = const.data.numpy()
        print("--" * 40)
        print(const)
        #print(const, type(const), const.data, np_data, np_data.shape, np_data.size)
        if np_data.size == 1:
            value = np_data.item()
            #TODO: inherit value dtype
            new_const = relay.const(value, dtype=str(np_data.dtype))
        #print(new_const)
        # input()
        if "meta" in str(const):
            self.constants.append(np_data)
        return const

    def extract_constants(self, func):
        expr = self.visit(func)
        args = relay.analysis.free_vars(expr)
        print(args)
        x = relay.Function(args, expr)

        # create an IR module from the relay expression
        mod = tvm.ir.IRModule()
        mod = mod.from_expr(x)

        print(self.constants)
        exit()

    
        return mod, None, expr, args

def extract_const_from_mod(mod):
    print(mod)
    func = mod['main'].body
    print(type(func))
    return ExtractMetaConstants().extract_constants(func)



# fucntion to extract constants
# from: 
#  
from tvm.relay.expr_functor import ExprMutator, ExprFunctor
from tvm.relay.expr import Call, Let, Var, GlobalVar

class ConstToVarRewriter(ExprMutator):
    def __init__(self):
        super().__init__()
        self.const_vars = {} 
        self.cnt_params = 0
        self.input_vars = []
        self.cnt_inp = 0

    def visit_call(self, call):
        print('------- call --------')
        print('call.op:', call.op)
        print('call.op:', call.op.name)
        new_fn = self.visit(call.op)
        new_args = []
        for arg in call.args:
            if isinstance(arg, relay.expr.Constant):
                const_data = arg.data.numpy()
                #print('const_data.dtype:', const_data.dtype, const_data.shape)
                # this must be fixed
                if len(const_data.shape) > 0:
                    name = f"param_{self.cnt_params}_train"
                    new_arg = relay.var(name, shape=const_data.shape, dtype=str(const_data.dtype))
                    self.cnt_params += 1
                    self.const_vars[new_arg] = const_data  # Store original value
                else:
                    print ('WARNING: constant with no shape, not supported', call.op)
                    new_arg = self.visit(arg)
            else:
                new_arg = self.visit(arg)
            new_args.append(new_arg)
        return Call(new_fn, new_args, call.attrs, call.type_args, call.span)

    def visit_var(self, var):
        var_shape = var.checked_type.shape
        var_dtype = var.checked_type.dtype
        name = "data_"+str(self.cnt_inp)
        new_var = relay.var(name, shape=var_shape, dtype=var_dtype)
        self.cnt_params += 1
        self.input_vars.append(new_var)
        return  new_var




def replace_consts_with_vars(mod):
    """Transforms all constants in a Relay Function to input variables."""
    rewriter = ConstToVarRewriter()
    func = mod['main']
    new_body = rewriter.visit(func.body)
    
     # Original parameters + new ones for constants
    all_params = rewriter.input_vars + list(rewriter.const_vars.keys())
     # Return new function and dictionary of original constant values
    new_func = relay.Function(all_params, new_body)

    # create an IR module from the relay expression
    mod = tvm.ir.IRModule()
    mod = mod.from_expr(new_func)

    return mod, rewriter.const_vars, new_body, all_params

def convert_onnx_to_relay_training_graph(onnx_file_name, append_loss=True):

    mod, params, num_classes = onnx_to_relay(onnx_file_name)
    #mod, _, out, tot_args = extract_const_from_mod(mod)
    mod, params_value, out, tot_args = replace_consts_with_vars(mod)

    #append loss
    out = relay.reshape(out, newshape=[0, 0])
    out = relay.cast(out, dtype="float32")
    expr = relay.Function(tot_args, out)
    new_expr = ChangeName().visit(expr)
    mod = tvm.IRModule.from_expr(new_expr)
    print(num_classes)
    if append_loss:
        mod, params_value, _ = appending_loss(
            mod, params_value, "label", label_shape=[1, num_classes]
        )

    fwd_mod = relay.transform.InferType()(mod)
    print(fwd_mod)

    # convert params into dict
    params = {}
    for k,v in params_value.items():
        params[k.name_hint] = v


    def bp(v, g):
        vname = v.name_hint
        if "train" in vname:
            return True
        return False


    # compute autodiff
    bwd_mod, bwd_names, fwd_mod, fwd_names = compute_autodiff(mod, filter_fn=bp, int8_bp=False)

    return fwd_mod, bwd_mod, params