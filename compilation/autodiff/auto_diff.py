import enum
import time
from pprint import pprint
from dask import visualize

import numpy as np

import json

import torch
import torch.nn as nn
import torch.nn.functional as F

# from graph_tools.visualize_call import visualize_call

import tvm
from tvm import relay
from tvm.relay import ExprFunctor, ExprMutator, ExprVisitor, Call

from .training_graph import TRAINING_LAYER_MAP


def bias_only(v):
    if "_bias" in v.name_hint:
        return True
    return False


def full_bp(v):
    return True


def dummy_print(*args, **kwargs):
    return


def real_print(*args, **kwargs):
    return print(*args, **kwargs)


def appending_loss(mod, params, name="label", label_shape=[1, 10]):
    data_inputs = []
    func_args = []
    for v in relay.analysis.all_vars(mod["main"]):
        if v.name_hint in params:
            func_args.append(v)
        else:
            data_inputs.append(v)

    ret = mod["main"].body
    # add label and loss to the DAG
    label = relay.var(name, shape=label_shape)
    zz = relay.nn.log_softmax(ret)
    loss = relay.nn.cross_entropy_with_logits(zz, label)

    new_args = (
        data_inputs
        + [
            label,
        ]
        + func_args
    )
    func = tvm.relay.Function(new_args, loss)
    mod = tvm.IRModule.from_expr(func)

    names = [_.name_hint for _ in new_args]
    return mod, params, names


from tvm.relay.expr import Tuple, TupleGetItem


class AutoDiff(ExprVisitor):
    def __init__(
        self,
        debug=True,
        sparse_op_idx={},
    ):
        super().__init__()
        self.names = set()
        self.grads = dict()
        self.forward = dict()
        self.input_vars = dict()
        self.var_grads = dict()
        self.last_call = None
        self.debug = debug
        # TODO: this is a dirty fix
        self.op_idx = 1
        self.sparse_op_idx = sparse_op_idx
        self.sparse_update_meta_info = []
        self.int8_grad = False

    def compute_grad(self, expr):
        self.vars = relay.analysis.all_vars(expr)
        self.names = []
        self.grads = dict()
        self.var_grads = dict()
        self.last_call = None
        # new vars
        self.forward = []
        self.forward_names = []
        self.input_vars = []
        self.call_idx = -1
        self.visit(expr)

    def visit_tuple(self, tup):
        print("[Tuple]", tup)
        raise NotImplementedError("Tuple is not supported yet")

    def visit_tuple_getitem(self, op):
        """
        input: op.tuple_value
        args: op.index
        output: op
        """
        item_gradients = self.grads[hex(op.handle.value)][0]
        arg = op.tuple_value
        addr = hex(arg.handle.value)
        if addr not in self.grads:
            #self.grads[addr] = ({op.index: item_gradients}, "TupleGetItem")
            self.grads[addr] = (item_gradients, "TupleGetItem")
        else:
            self.grads[addr][0][op.index] = item_gradients
        if isinstance(arg, relay.expr.Var):
            self.var_grads[arg.name_hint] = (item_gradients, "PlaceHolder")

        # recursively parse the AST
        tuple_value = self.visit(op.tuple_value)
        if not tuple_value.same_as(op.tuple_value):
            return TupleGetItem(tuple_value, op.index)
        return op

    def visit_call(self, call: relay.expr.Call):
        self.call_idx += 1
        if self.debug:
            dprint = real_print
        else:
            dprint = dummy_print
        call_op = str(call.op)
        assert (
            call_op != "nn.batch_norm"
        ), "batch norm is not supported yet, please fuse the BN"
        dprint("==" * 40)
        addr = hex(call.handle.value)

        # dprint("OP:", call.op, call.args[0].checked_type.shape, "=>", call.checked_type.shape)
        dprint(
            f"[AutoDiff][{call.op}] #num of args:",
            len(call.args),
            [type(_) for _ in call.args],
        )
        if addr not in self.grads:
            #redefine new vars for the backward graph
            grad_output = relay.var('grad_output', shape=call.checked_type.shape, dtype=call.checked_type.dtype)
            self.input_vars += [grad_output]

            self.forward.append(call)
            self.forward_names.append('fw_out')
        else:
            grad_output, name_hint = self.grads[addr]
        if call_op not in TRAINING_LAYER_MAP:
            raise NotImplementedError(
                f"[AutoDiff] |{call.op}| not registered in TRAINING_LAYER_MAP"
            )
        else:
            grad_fn = GRAD_OP_MAP[call_op]
            is_sparse = False
            wrapper_grad_fn = TRAINING_LAYER_MAP[call_op]
            call_name = call_op + '_' + str(self.call_idx)
            gs_fw, gs, vars_o, vars_o_names = wrapper_grad_fn(call, grad_output, call_op, call_name.replace('.', '_'))
            self.input_vars += vars_o   # this is additional input vars for the backward graph

            # check if the returned graph is an input variable; if yes add a copy operation
            for i in range(len(gs_fw)):
                if isinstance(gs_fw[i], relay.expr.Var):
                    # add a copy operation
                    gs_fw[i] = relay.op.copy(gs_fw[i])

            # store the forward graph 
            self.forward += gs_fw   # forward graph 
            self.forward_names += vars_o_names # forward variable names

            # assign gradients to each input args
            assert len(call.args) == len(
                gs
            ), f"    {call.op} | args: {len(call.args)}, gradients: {len(gs)}"
            for arg, grad in zip(call.args, gs):
                # type / shape checking
                # mod = tvm.IRModule.from_expr(grad)
                # mod = relay.transform.InferType()(mod)
                # print(mod['main'].body.checked_type.shape)
                self.grads[hex(arg.handle.value)] = (grad, str(call_op))
                if isinstance(arg, relay.expr.Var):
                    # dprint(arg.name_hint)
                    self.var_grads[arg.name_hint] = (grad, is_sparse)

        # recursively parse the AST
        new_fn = self.visit(call.op)
        for a in list(call.args)[::-1]:
            self.visit(a)
        return call

        new_fn = self.visit(call.op)
        new_args = [self.visit(arg) for arg in call.args[::-1]]
        return new_fn

    def obtain_grads(
        self,
        filter_fn=lambda x: True,
        reverse=True,
    ):
        names = []
        needed_gradients = []
        print("Obtaining gradients")
        # time.sleep(2)
        for v in self.vars:
            if v.name_hint in self.var_grads and filter_fn(
                v, self.var_grads[v.name_hint]
            ):
                names.append(v.name_hint)
                needed_gradients.append(self.var_grads[v.name_hint][0])
        return names[::-1], needed_gradients[::-1]


def compute_autodiff(
    mod,
    keep_prediction=True,
    filter_fn=lambda x, g: True,
    sparse_op_idx={},
    return_sparse_meta_info=False,
    return_gradient_tensors=False,
    int8_bp=False,
):
    if isinstance(mod, relay.Function):
        mod = tvm.IRModule.from_expr(mod)
    assert isinstance(mod, tvm.IRModule)
    mod = relay.transform.InferType()(mod)
    pred = mod["main"].body
    ############################
    # Audo diff
    ############################

    ad = AutoDiff(debug=True, sparse_op_idx=sparse_op_idx)
    ad.int8_grad = int8_bp
    ad.compute_grad(mod["main"].body)

    bw_names, gradients = ad.obtain_grads(filter_fn=filter_fn)

    ############################
    # make forward graph
    ############################
    expr = relay.Function(ad.vars, relay.Tuple(ad.forward))
    fw_mod = tvm.IRModule.from_expr(expr)

    fw_names = ad.forward_names

    # post processing
    fw_mod = relay.transform.InferType()(fw_mod)
    fw_mod = tvm.transform.Sequential(
        [
            relay.transform.DeadCodeElimination(),
            relay.transform.ToGraphNormalForm(),
            relay.transform.FoldConstant(),
            relay.transform.SimplifyExpr(),
        ]
    )(fw_mod)
    ############################
    # make backward graph
    ############################
    print(ad.input_vars+list(ad.vars))

    tot_input = ad.input_vars + list(ad.vars)
    expr = relay.Function(tot_input, relay.Tuple(gradients))
    bwd_mod = tvm.IRModule.from_expr(expr)

    # post processing
    bwd_mod = relay.transform.InferType()(bwd_mod)

    bwd_mod = tvm.transform.Sequential(
        [
            relay.transform.DeadCodeElimination(),
            relay.transform.ToGraphNormalForm(),
            relay.transform.FoldConstant(),
            relay.transform.SimplifyExpr(),
        ]
    )(bwd_mod)

    return bwd_mod, bw_names, fw_mod, fw_names


def torchscript_to_ir(scripted_model, shape_list):
    from compilation.utils import from_pytorch

    mod, params = from_pytorch(
        scripted_model,
        shape_list,
        use_parser_friendly_name=True,
    )
    names = [_.name_hint for _ in relay.analysis.all_vars(mod["main"].body)]
    return mod, params, names


if __name__ == "__main__":
    # ad = AutoDiff()
    # ad.compute_grad(mod['main'].body)
    pass
