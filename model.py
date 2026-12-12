"""
Build Your Own teenygrad: A Tiny Tensor Autograd Engine

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - prod
def prod(shape):
    product = 1
    for i in range(0, len(shape)):
        product *= shape[i]
    return product

# Step 2 - argsort
def argsort(values):
    return sorted(range(len(values)), key = values.__getitem__)

# Step 3 - make_op_enums
import enum
def make_op_enums():
    UnaryOps = enum.Enum('UnaryOps', ['NEG', 'RELU', 'LOG', 'EXP', 'SQRT', 'SIGMOID'])
    BinaryOps = enum.Enum('BinaryOps', ['ADD', 'SUB', 'MUL', 'DIV', 'CMPLT', 'MAX'])
    ReduceOps = enum.Enum('ReduceOps', ['SUM', 'MAX'])
    MovementOps = enum.Enum('MovementOps', ['RESHAPE', 'EXPAND', 'PERMUTE'])
    return UnaryOps, BinaryOps, ReduceOps, MovementOps

UnaryOps, BinaryOps, ReduceOps, MovementOps = make_op_enums()

# Step 4 - LazyBuffer
import numpy as np
class LazyBuffer:
    def __init__(self, np_array):
        self._np = np.asarray(np_array)
        self.shape = tuple(int(dim) for dim in self._np.shape)
        self.dtype = self._np.dtype

    def __array__(self, dtype=None, copy=None):
        if copy:
            return np.array(self._np, dtype=dtype, copy=True)
        return np.asarray(self._np, dtype=dtype)
    
    def __float__(self):
        if self._np.ndim != 0:
            raise TypeError("only 0-d buffers can be converted to float")
        return float(self._np)
    
    def __repr__(self):
        return repr(self._np)
    
    def __str__(self):
        return str(self._np)

# Step 5 - lazybuffer_const
def const(value, shape):
    return LazyBuffer(np.full(shape = shape, fill_value = value, dtype = np.float32))
LazyBuffer.const = staticmethod(const)

# Step 6 - rand
def rand(shape, seed=None):
    rng = np.random.default_rng(seed = seed)
    return LazyBuffer(rng.random(size = shape, dtype = np.float32))

# Step 7 - lazybuffer_unary_e
def e(self, op):
    name = op.name
    if name == 'NEG' : return LazyBuffer(-self._np)
    elif name == 'RELU' : return LazyBuffer(np.maximum(self._np, 0))
    elif name == 'LOG' : return LazyBuffer(np.log(self._np)) 
    elif name == 'EXP' : return LazyBuffer(np.exp(self._np))
    elif name == 'SQRT' : return LazyBuffer(np.sqrt(self._np))
    elif name == 'SIGMOID' : return LazyBuffer(1 / (1 + np.exp(-self._np)))
    else : raise ValueError(f"Unknown unary operation: {name}")
LazyBuffer.e = e

# Step 8 - lazybuffer_binary_e
def lazybuffer_binary_e(self, op, other):
    name = op.name
    if name == 'ADD' : return LazyBuffer(self._np + other._np)
    elif name == 'SUB' : return LazyBuffer(self._np - other._np)
    elif name == 'MUL' : return LazyBuffer(self._np * other._np)
    elif name == 'DIV' : return LazyBuffer(self._np / other._np)
    elif name == 'CMPLT' : return LazyBuffer((self._np < other._np).astype(self.dtype))
    elif name == 'MAX' : return LazyBuffer(np.maximum(self._np, other._np))
    else : raise ValueError(f"Unknown binary operation: {name}")

# Step 9 - lazybuffer_r
def r(self, op, axis):
    name = op.name
    if name == 'SUM' : return LazyBuffer(self._np.sum(axis = axis, keepdims = True))
    elif name == 'MAX' : return LazyBuffer(self._np.max(axis = axis, keepdims = True))
    else : raise ValueError(f'Unknown reduction operation: {name}')
LazyBuffer.r = r

# Step 10 - lazybuffer_reshape
def reshape(self, new_shape):
    return LazyBuffer(self._np.reshape(new_shape))
LazyBuffer.reshape = reshape

# Step 11 - lazybuffer_expand
def expand(self, new_shape):
    new_shape = tuple(int(dim) for dim in new_shape)
    return LazyBuffer(np.array(np.broadcast_to(self._np, new_shape)))
LazyBuffer.expand = expand

# Step 12 - lazybuffer_permute
def permute(self, order):
    return LazyBuffer(self._np.transpose(order))
LazyBuffer.permute = permute

# Step 13 - Function
class Function:
    def __init__(self, *tensors):
        self.needs_input_grad = [t.requires_grad for t in tensors]
        if any(self.needs_input_grad) == True : self.requires_grad, self.parents = True, tensors
        elif None in self.needs_input_grad : self.requires_grad = None
        else : self.requires_grad = False

# Step 14 - function_forward_backward_stubs
def function_forward_backward_stubs():
    def forward(self, *args, **kwargs):
        raise NotImplementedError(f"forward not implemented for {type(self).__name__}")
    def backward(self, *args, **kwargs):
        raise NotImplementedError(f"backward not implemented for {type(self).__name__}")
    Function.forward = forward; Function.backward = backward
    return Function

# Step 15 - apply
@classmethod
def apply(cls, *tensors, **kwargs):
    ctx, buffers = cls(*tensors), [t.lazydata for t in tensors]
    out_buf = ctx.forward(*buffers, **kwargs)
    result = Tensor(out_buf, requires_grad = ctx.requires_grad)
    if ctx.requires_grad == True: result._ctx = ctx
    return result
    
# Provided: attaches apply onto the Function base class. Leave this as-is.
for _obj in list(globals().values()):
    if isinstance(_obj, type):
        for _k in _obj.__mro__:
            if _k.__name__ == 'Function':
                _k.apply = apply

# Step 16 - Neg
class Neg(Function):
    def forward(self, x):
        return LazyBuffer(-x._np)
    def backward(self, grad_output):
        return LazyBuffer(-grad_output._np)

# Step 17 - Relu
class Relu(Function):
    def forward(self, x):
        self.ret = x.e(UnaryOps.RELU)
        return self.ret
    def backward(self, grad_output):
        zero = LazyBuffer.const(0, self.ret.shape)
        mask = lazybuffer_binary_e(zero, BinaryOps.CMPLT, self.ret)
        return lazybuffer_binary_e(mask, BinaryOps.MUL, grad_output)

# Step 18 - Log
class Log(Function):
    def forward(self, x):
        self.x = x
        return x.e(UnaryOps.LOG)
    def backward(self, grad_output):
        return lazybuffer_binary_e(grad_output, BinaryOps.DIV, self.x)

# Step 19 - Exp
class Exp(Function):
    def forward(self, x):
        self.ret = x.e(UnaryOps.EXP)
        return self.ret
    def backward(self, grad_output):
        return lazybuffer_binary_e(self.ret, BinaryOps.MUL, grad_output)

# Step 20 - Sqrt
class Sqrt(Function):
    def forward(self, x):
        self.ret = x.e(UnaryOps.SQRT)
        return self.ret
    def backward(self, grad_output):
        return LazyBuffer(grad_output._np / (2 * self.ret._np))

# Step 21 - Sigmoid
class Sigmoid(Function):
    def forward(self, x):
        self.ret = x.e(UnaryOps.SIGMOID)
        return self.ret
    def backward(self, grad_output):
        ones_arr = LazyBuffer.const(1, self.ret._np.shape)
        ret_complement = lazybuffer_binary_e(ones_arr, BinaryOps.SUB, self.ret)
        product = lazybuffer_binary_e(self.ret, BinaryOps.MUL, ret_complement)
        return lazybuffer_binary_e(grad_output, BinaryOps.MUL, product)

# Step 22 - Add
class Add(Function):
    def forward(self, x, y):
        self.ret = lazybuffer_binary_e(x, BinaryOps.ADD, y)
        return self.ret        
    def backward(self, grad_output):
        grad_x = grad_output if self.needs_input_grad[0] else None
        grad_y = grad_output if self.needs_input_grad[1] else None
        return (grad_x, grad_y)

# Step 23 - Sub
class Sub(Function):
    def forward(self, x, y):
        self.ret = lazybuffer_binary_e(x, BinaryOps.SUB, y)
        return self.ret        
    def backward(self, grad_output):
        grad_x = grad_output if self.needs_input_grad[0] else None
        grad_y = grad_output.e(UnaryOps.NEG) if self.needs_input_grad[1] else None
        return (grad_x, grad_y)

# Step 24 - Mul
class Mul(Function):
    def forward(self, x, y):
        self.x, self.y = x, y
        return  lazybuffer_binary_e(self.x, BinaryOps.MUL, self.y)
    def backward(self, grad_output):
        grad_x = lazybuffer_binary_e(grad_output, BinaryOps.MUL, self.y) if self.needs_input_grad[0] else None
        grad_y = lazybuffer_binary_e(grad_output, BinaryOps.MUL, self.x) if self.needs_input_grad[1] else None
        return (grad_x, grad_y)

# Step 25 - Div
class Div(Function):
    def forward(self, x, y):
        self.x, self.y = x, y
        return lazybuffer_binary_e(self.x, BinaryOps.DIV, self.y)
    def backward(self, grad_output):
        grad_x = lazybuffer_binary_e(grad_output, BinaryOps.DIV, self.y) if self.needs_input_grad[0] else None
        grad_y = LazyBuffer(- grad_output._np * self.x._np / self.y._np ** 2) if self.needs_input_grad[1] else None
        return (grad_x, grad_y)

# Step 26 - sum_function_forward
class Sum(Function):
    def forward(self, x, axis):
        self.input_shape, self.axis = x._np.shape, axis
        return LazyBuffer(x._np.sum(axis = self.axis, keepdims = True))

# Step 27 - sum_function_backward
def backward(self, grad_output):
    grad = grad_output._np
    grad = np.broadcast_to(grad, self.input_shape)
    return LazyBuffer(np.ascontiguousarray(grad))
Sum.backward = backward

# Step 28 - max_function_forward
class Max(Function):
    def forward(self, x, axis):
         self.x, self.axis = x, axis
         self.ret = LazyBuffer(x._np.max(axis = self.axis, keepdims = True))
         return self.ret

# Step 29 - max_function_backward
def backward(self, grad_output):
    shape = self.x._np.shape
    ret_expanded = self.ret.expand(shape)
    mask = lazybuffer_binary_e(self.x, BinaryOps.CMPLT, ret_expanded)
    max_is_1s = lazybuffer_binary_e(LazyBuffer.const(1, shape), BinaryOps.SUB, mask)
    divisor = r(max_is_1s, ReduceOps.SUM, axis = self.axis).expand(shape)
    shared_grad = lazybuffer_binary_e(max_is_1s, BinaryOps.DIV, divisor)
    grad_output = grad_output.expand(shape)
    return lazybuffer_binary_e(shared_grad, BinaryOps.MUL, grad_output)
Max.backward = backward

# Step 30 - Reshape
class Reshape(Function):
    def forward(self, x, shape):
        self.input_shape = x.shape
        return x.reshape(shape)
    def backward(self, grad_output):
        return grad_output.reshape(self.input_shape)

# Step 31 - expand_function_forward
def expand_function_forward(ctx, x, shape):
    ctx.input_shape = x.shape
    new_shape = tuple(int(d) for d in shape)
    out = np.broadcast_to(x._np, new_shape)
    return LazyBuffer(np.ascontiguousarray(out))

# Step 32 - expand_function_backward
def expand_function_backward(ctx, grad_output):
    axes = tuple(i for i in range(len(ctx.input_shape))
    if ctx.input_shape[i] == 1 and grad_output.shape[i] != 1)
    return grad_output.r(op = ReduceOps.SUM, axis = axes)

# Step 33 - permute_function_forward_backward
def permute_function_forward_backward():
    def forward(ctx, x, order):
        ctx.order = order
        return x.permute(ctx.order)
    def backward(ctx, grad_output):
        inv = argsort(ctx.order)
        return grad_output.permute(inv)
    return forward, backward

# Step 34 - Tensor
class Tensor:
    def __init__(self, data, requires_grad = False, _ctx = None):
        self.lazydata = data if isinstance(data, LazyBuffer) else LazyBuffer(np.asarray(data, dtype = np.float32))
        self.requires_grad, self.grad, self._ctx = requires_grad, None, _ctx

    @property
    def data(self):
        return self.lazydata

    @data.setter
    def data(self, value):
        if isinstance(value, LazyBuffer):
            self.lazydata = value
        else:
            raise ValueError("'value' must be a LazyBuffer")

    @property
    def shape(self):
        return self.lazydata.shape

    @property
    def dtype(self):
        return self.lazydata.dtype

    def numpy(self):
        return self.lazydata._np

# Step 35 - tensor_from_data
def tensor_from_data(data, requires_grad=False):
    if isinstance(data, LazyBuffer): return Tensor(data, requires_grad = requires_grad)
    else: return Tensor(LazyBuffer(np.asarray(data, dtype = np.float32)) , requires_grad = requires_grad)

# Step 36 - tensor_creation_helpers
def tensor_creation_helpers():
    def full_fn(shape, value):
        return Tensor(LazyBuffer(np.full(shape, value, dtype = np.float32)))
    def zeros_fn(shape):
        return full_fn(shape, 0.0)
    def ones_fn(shape):
        return full_fn(shape, 1.0)
    return (zeros_fn, ones_fn, full_fn)

# Step 37 - tensor_randn
def tensor_randn(shape, seed=None, requires_grad=False):
    rng = np.random.default_rng(seed = seed)
    shape = tuple(shape) if shape else (1,)
    u = rng.random(size = (2, *shape)); u1, u2 = u[0], u[1]
    z = np.sqrt(-2 * np.log(np.clip(u1, 1e-12, 1.0))) * np.cos(2 * np.pi * u2)
    return Tensor(LazyBuffer(z.astype(np.float32)), requires_grad = requires_grad)

# Step 38 - build_topological_order
def build_topological_order(tensor):
    order, visited = [], set()
    def dfs(node):
        visited.add(id(node))
        if node._ctx is not None:
            for parent in node._ctx.parents:
                if id(parent) not in visited:
                    dfs(parent)
        order.append(node)
        return order
    return dfs(tensor)

# Step 39 - tensor_backward
def tensor_backward(tensor):
    tensor.grad = Tensor(LazyBuffer(np.ones(tensor.shape, dtype = np.float32)))
    order = build_topological_order(tensor)
    for node in reversed(order):
        if node._ctx is None or node.grad is None:
            continue
        grads = node._ctx.backward(node.grad.data)
        grads = grads if isinstance(grads, (tuple, list)) else (grads,)
        for parent, g in zip(node._ctx.parents, grads):
            if g is None or not parent.requires_grad:
                continue
            if parent.grad is None:
                parent.grad = Tensor(g)
            else:
                parent.grad = Tensor(LazyBuffer(parent.grad.data._np + g._np))
    return None

# Step 40 - bind_unary_tensor_methods
def bind_unary_tensor_methods():
    def _make(F):
        def method(t):
            return F.apply(t)
        return method 
    methods = {'neg' : _make(Neg),
    'relu' : _make(Relu), 
    'log' : _make(Log),
    'exp' : _make(Exp),
    'sqrt' : _make(Sqrt),
    'sigmoid' : _make(Sigmoid)}
    return methods

# Step 41 - broadcasted
def broadcasted(x, y):
    ax, ay = x.data._np, y.data._np
    broadcast = np.broadcast_arrays(ax, ay)
    arrx, arry = np.ascontiguousarray(broadcast[0], dtype = np.float32), np.ascontiguousarray(broadcast[1], dtype = np.float32)
    return tensor_from_data(arrx), tensor_from_data(arry)

# Step 42 - bind_binary_tensor_methods
def bind_binary_tensor_methods():
    def add(self, other):
        x, y = broadcasted(self, other)
        return Add.apply(x, y)
    def sub(self, other):
        x, y = broadcasted(self, other)
        return Sub.apply(x, y)
    def mul(self, other):
        x, y = broadcasted(self, other)
        return Mul.apply(x, y)
    def div(self, other):
        x, y = broadcasted(self, other)
        return Div.apply(x, y)
    Tensor.add, Tensor.__add__ = add, add
    Tensor.sub, Tensor.__sub__ = sub, sub
    Tensor.mul, Tensor.__mul__ = mul, mul
    Tensor.div, Tensor.__truediv__ = div, div

# Step 43 - bind_movement_tensor_methods
def bind_movement_tensor_methods():
    Expand = type("Expand", (Function,), {"forward": expand_function_forward, "backward": expand_function_backward})
    perm_fwd, perm_bwd = permute_function_forward_backward()
    Permute = type("Permute", (Function,), {"forward": perm_fwd, "backward": perm_bwd})
    def reshape(self, shape):
        return Reshape.apply(self, shape = tuple(shape))
    def expand(self, shape):
        return Expand.apply(self, shape = tuple(shape))
    def permute(self, order):
        return Permute.apply(self, order = tuple(order))
    Tensor.expand = expand
    Tensor.reshape = reshape
    Tensor.permute = permute
    return {'expand' : expand, 'reshape' : reshape, 'permute' : permute}

# Step 44 - bind_reduce_tensor_methods
def bind_reduce_tensor_methods():
    def _axes(ndim, axis):
        if axis is None:
            return tuple(range(ndim))
        if isinstance(axis, int):
            axis = (axis,)
        return tuple(a % ndim for a in axis)
    def _reduce(F, t, axis, keepdim):
        axes = _axes(len(t.shape), axis)
        out = F.apply(t, axis=axes)
        if keepdim:
            return out
        new_shape = tuple(s for i, s in enumerate(t.shape) if i not in axes)
        return Reshape.apply(out, shape=new_shape)
    def sum(self, axis = None, keepdim = False):
        return _reduce(Sum, self, axis, keepdim)
    def max(self, axis = None, keepdim = False):
        return _reduce(Max, self, axis, keepdim)
    Tensor.sum = sum
    Tensor.max = max

# Step 45 - tensor_mean
def tensor_mean(x, axis=None, keepdim=False):
    def _to_np(x):
        return x.data._np
    arr = _to_np(x)
    out = arr.mean(axis = axis, keepdims = keepdim)
    return tensor_from_data(out)

# Step 46 - tensor_transpose
def tensor_transpose(x, ax1=-2, ax2=-1):
    shape = x.shape
    n = len(x.shape); order = list(range(n))
    a1, a2 = ax1 % n, ax2 % n
    order[a1], order[a2] = order[a2], order[a1]
    return x.permute(order)

# Step 47 - tensor_matmul_2d
def tensor_matmul_2d(a, b):
    m, ka = a.shape; kb, n = b.shape
    if ka != kb:
        raise ValueError(f"shape mismatch: {a.shape} @ {b.shape}")
    a_reshaped, b_reshaped = a.numpy().reshape((m, ka, 1)), b.numpy().reshape((1, kb, n))
    result = (a_reshaped * b_reshaped).sum(axis = 1)
    return type(a)(LazyBuffer(result.astype(np.float32)))

# Step 48 - tensor_softmax
def tensor_softmax(x, axis=-1):
    x_np = x.numpy()
    x_max = x_np.max(axis = axis, keepdims = True)
    exps= np.exp(x_np - x_max)
    out = exps / exps.sum(axis = axis, keepdims = True)
    return tensor_from_data(out)

# Step 49 - tensor_log_softmax
def tensor_log_softmax(x, axis=-1):
    x_np = x.numpy().astype(np.float64)
    normed = x_np - x_np.max(axis=axis, keepdims=True)
    lse = normed - np.log(np.exp(normed).sum(axis=axis, keepdims=True))
    return Tensor(LazyBuffer(lse))

# Step 50 - sparse_categorical_cross_entropy
def sparse_categorical_cross_entropy(logits, labels):
    t = logits if isinstance(logits, Tensor) else tensor_from_data(logits)
    log_probs = tensor_log_softmax(t, axis=-1).numpy()
    labels_flat = np.asarray(labels).astype(int).reshape(-1)
    picked = log_probs[np.arange(len(labels_flat)), labels_flat]
    return Tensor(LazyBuffer(np.asarray(-picked.mean(), dtype=np.float64)))

# Step 51 - Linear
class Linear:
    def __init__(self, in_features, out_features, seed=None):
        self.weight = tensor_randn(shape = (in_features, out_features), seed = seed, requires_grad = True)
        self.bias = tensor_randn(shape = (out_features,), seed = None if seed is None else seed + 1, requires_grad = True)
    def __call__(self, x):
        y = tensor_matmul_2d(x, self.weight).numpy() + self.bias.numpy()
        return Tensor(LazyBuffer(y.astype(np.float32)))
    def parameters(self):
        return self.weight, self.bias

# Step 52 - MLP
class MLP:
    """Two-layer MLP: Linear -> relu -> Linear."""
    def __init__(self, in_features, hidden, out_features, seed=None):
        self.l1 = Linear(in_features = in_features, out_features = hidden, seed = seed)
        self.l2 = Linear(in_features = hidden, out_features = out_features, seed = seed + 1)
    def __call__(self, x):
        return self.l2(Relu.apply(self.l1(x)))
    def parameters(self):
        return self.l1.parameters() + self.l2.parameters()

# Step 53 - sgd_step
def sgd_step(parameters, learning_rate):
    def _to_np(x):
        return x._np if isinstance(x, LazyBuffer) else np.array(x, dtype = np.float32)
    for p in parameters:
        if p.grad is None: continue
        p.data = LazyBuffer(_to_np(p.data) - learning_rate * _to_np(p.grad.data))

# Step 54 - zero_grad
def zero_grad(parameters):
    for p in parameters:
        p.grad = None

# Step 55 - make_toy_digit_dataset (not yet solved)
# TODO: implement

# Step 56 - accuracy (not yet solved)
# TODO: implement

# Step 57 - train_mlp (not yet solved)
# TODO: implement

# Step 58 - evaluate_mlp (not yet solved)
# TODO: implement

