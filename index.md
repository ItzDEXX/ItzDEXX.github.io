---
layout: default
title: ItzDEXX — ML Engineering Notes
---

# ItzDEXX — ML Engineering Notes

Building toward a complete ML engineer, one video at a time.

---

## Micrograd from Scratch | Karpathy Zero to Hero - Video 1

**Date:** June 2026

I'm working through Karpathy's Neural Networks: Zero to Hero series, building everything from scratch and documenting what I learn. This is video 1 — micrograd — where we build an autograd engine and a small neural network from the ground up.

### What we're building and why

We start with the absolute basics. What is a derivative? It tells you the slope of a function — how the output changes as you nudge the input. Positive slope means the output goes up when the input goes up. Negative slope means it goes down. This sounds trivial but it's the entire foundation — the gradient tells you which direction to push.

The goal of the video is to build an autograd engine from scratch. In PyTorch, you have `torch.Tensor` which stores arrays of numbers and can automatically compute gradients. We're building `Value` — a tiny version that stores just one number, but tracks every operation performed on it so we can compute gradients automatically.

### The Value class — the engine

The core insight that took me a while to really get: **the forward pass builds the computation graph, and the backward pass walks it in reverse.** Every time you do `a + b` or `a * b`, it creates a new Value, records which Values created it (the children), and attaches a `_backward` function that knows how to compute the gradient for that specific operation. The forward pass isn't just computing an answer — it's building the machine that will later compute all the gradients.

Here's the full Value class I built:

```python
class Value:
  def __init__(self, data, _children=(), _op='', label=''):
    self.data = data
    self._backward = lambda: None
    self.grad = 0.0
    self._prev = set(_children)
    self._op = _op
    self.label = label

  def backward(self):
    topo = []
    visited = set()
    def build_topo(v):
      if v not in visited:
        visited.add(v)
        for child in v._prev:
          build_topo(child)
        topo.append(v)
    build_topo(self)
    self.grad = 1.0
    for node in reversed(topo):
      node._backward()

  def __repr__(self):
    return f"Value(data={self.data})"

  def __add__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data + other.data, (self, other), '+')
    def _backward():
      self.grad += 1.0 * out.grad
      other.grad += 1.0 * out.grad
    out._backward = _backward
    return out

  def __mul__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data * other.data, (self, other), '*')
    def _backward():
      self.grad += other.data * out.grad
      other.grad += self.data * out.grad
    out._backward = _backward
    return out

  def __pow__(self, other):
    assert isinstance(other, (int, float))
    out = Value(self.data ** other, (self,), f'**{other}')
    def _backward():
      self.grad += (other * (self.data ** (other - 1))) * out.grad
    out._backward = _backward
    return out

  def exp(self):
    out = Value(math.exp(self.data), (self,), 'exp')
    def _backward():
      self.grad += out.data * out.grad
    out._backward = _backward
    return out

  def tanh(self):
    x = self.data
    t = (math.exp(2*x) - 1) / (math.exp(2*x) + 1)
    def _backward():
      self.grad += (1 - t**2) * out.grad
    out = Value(t, (self,), 'tanh')
    out._backward = _backward
    return out

  def relu(self):
    out = Value(max(0, self.data), (self,), 'ReLU')
    def _backward():
      self.grad += (1.0 if out.data > 0 else 0.0) * out.grad
    out._backward = _backward
    return out

  def __neg__(self):
    return self * -1

  def __sub__(self, other):
    return self + (-other)

  def __truediv__(self, other):
    return self * other**-1

  def __rmul__(self, other):
    return self * other

  def __radd__(self, other):
    return self + other
```

Each operation follows the same pattern: create the output Value, define a `_backward` function that pushes gradients to the parents, attach it, return. The `_backward = lambda: None` default exists because leaf nodes (raw inputs) have no parents to push gradients to — calling backward on them should do nothing.

One thing that confused me for a while: `out._backward = _backward` is **assigning the function**, not calling it. No parentheses. It's like handing someone an instruction card — "hold this, you'll need it later." The actual calling happens during the backward pass with `node._backward()` (with parentheses).

### The neural network — Neuron, Layer, MLP

With the engine in place, we build the actual network on top of it:

```python
class Neuron:
  def __init__(self, nin, nonlin=True):
    self.w = [Value(random.uniform(-1,1)) for _ in range(nin)]
    self.b = Value(random.uniform(-1,1))
    self.nonlin = nonlin

  def __call__(self, x):
    act = sum(wi*xi for wi, xi in zip(self.w, x)) + self.b
    return act.relu() if self.nonlin else act

  def parameters(self):
    return self.w + [self.b]

class Layer:
  def __init__(self, nin, nout, nonlin=True):
    self.neurons = [Neuron(nin, nonlin) for _ in range(nout)]

  def __call__(self, x):
    outs = [n(x) for n in self.neurons]
    return outs[0] if len(outs) == 1 else outs

  def parameters(self):
    params = []
    for neuron in self.neurons:
      ps = neuron.parameters()
      params.extend(ps)
    return params

class MLP:
  def __init__(self, nin, nouts):
    sz = [nin] + nouts
    self.layers = [Layer(sz[i], sz[i+1], nonlin=(i != len(nouts)-1)) for i in range(len(nouts))]

  def __call__(self, x):
    for layer in self.layers:
      x = layer(x)
    return x

  def zero_grad(self):
    for p in self.parameters():
      p.grad = 0.0

  def parameters(self):
    params = []
    for layer in self.layers:
      ps = layer.parameters()
      params.extend(ps)
    return params
```

A Neuron takes multiple inputs, multiplies each by a weight, sums them, adds bias, and passes through an activation function (ReLU for hidden layers). A Layer is a collection of neurons all receiving the same inputs. An MLP stacks layers so each layer's output feeds the next.

`parameters()` collects every weight and bias into one flat list — that's what "337 parameters" means. When people say "GPT-2 has 124 million parameters," they mean this same concept, just at a much bigger scale.

### The training loop

The whole thing comes down to this loop:

1. **Forward pass** — feed inputs through the network, get predictions
2. **Loss** — measure how wrong the predictions are (one number)
3. **Backward** — compute gradients for every parameter
4. **Update** — nudge every weight: `weight -= learning_rate * gradient`
5. Repeat

The minus sign in the update is the entire trick. The gradient tells you which direction increases the loss. You go the opposite direction. That's gradient descent.

### The demo — binary classification on moons

After the video, I ran through Karpathy's micrograd demo which uses a more complex setup: 100 data points in two crescent (moon) shapes generated by `sklearn.make_moons`, a bigger MLP `(2, [16, 16, 1])` with 337 parameters, and a few new concepts.

**Hinge loss (SVM max-margin loss)** instead of the mean squared error from the video. The idea: `loss = max(0, 1 - label * score)`. If the model is confident and correct (label and score have the same sign and the score is large), loss is 0. If the model is wrong or not confident enough, there's a penalty. The model needs to be correct by a margin of at least 1.

**L2 regularization** — adds the sum of all squared weights to the loss: `reg_loss = alpha * sum(p*p for p in parameters)`. This penalizes large weights, keeping the model simpler and preventing overfitting (memorizing the training data instead of learning the pattern).

**Learning rate decay** — `learning_rate = 1.0 - 0.9*k/100` starts with big steps (1.0) and gradually shrinks to small steps (0.1). Big steps early to move fast, small steps later to avoid overshooting.

**Cross-entropy loss** is another standard loss for binary classification: `loss = -(y * log(p) + (1-y) * log(1-p))`. I'll implement this in makemore.

### Bugs I hit and what they taught me

**The `__radd__` multiply bug.** I accidentally wrote `return self * other` instead of `return self + other` in `__radd__`. This made `sum()` (which internally does `0 + first_value`) use multiplication instead of addition. The entire loss computation was silently wrong. Gradients were nonsensical, loss was stuck. This one taught me that silent math bugs are the worst kind — the code runs fine, the numbers just mean nothing.

**`=` vs `+=` in the update.** I wrote `p.data = -0.05 * p.grad` instead of `p.data += -0.05 * p.grad`. One character difference. Instead of nudging the weights, I was overwriting them with the gradient value. Loss was stuck because every step reset the weights to the same garbage. Lesson: always double check the update line.

**Zero grad matters.** The `_backward` functions use `+=` to accumulate gradients (necessary when a value is used in multiple places). But if you don't zero the gradients before each backward pass, new gradients pile on top of old ones. After 10 iterations the gradients are 10x too big and the whole thing becomes unstable.

**The Jupyter stale object gotcha.** This one hit me repeatedly. If you change a class definition and re-run that cell, objects created from the old class don't magically update. `n = MLP(...)` created with the old class still uses the old methods. The fix: restart the kernel and run all cells top to bottom whenever you change a class. Annoying but necessary.

**ReLU on the output layer.** In the demo, I used ReLU on every neuron including the output. ReLU clips negative values to 0, so the model could never predict the negative class — accuracy was stuck at 50%. The fix: `nonlin=False` on the last layer so the output can be any number, positive or negative. This is why `nonlin` needs to flow from MLP to Layer to Neuron, and the last layer turns it off.

### The connection to real ML

Karpathy showed that PyTorch's tanh implementation lives in a C++ file called `BinaryOpsKernel.cpp`. The math we implemented by hand (forward: compute tanh, backward: multiply by `1 - t**2`) is the same math in that kernel — just compiled and optimized for hardware. This is the bridge between understanding ML and optimizing it. Understanding what the kernel computes is one thing. Making it run fast on a GPU is another. I'm working on the second part at Sarvam.

micrograd's Value class is roughly equivalent to PyTorch's autograd — same concept of building a computation graph on the forward pass and walking it backward. The difference is that PyTorch operates on tensors (arrays) instead of scalars, uses compiled C++/CUDA instead of Python, and batches operations for GPU parallelism. That's why PyTorch is orders of magnitude faster — but the underlying engine is the same one we just built.

### What's next

makemore — building actual language models using the same engine, starting with bigram models and moving to MLPs. The foundation is in place. Time to build on it.
