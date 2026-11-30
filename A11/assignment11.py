import copy
import glob
import os
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
 
DATA = "tiny-imagenet-200/train"
MODELS = {"VGG16": "vgg16-7.onnx", "MobileNet": "mobilenetv2-7.onnx", "ResNet": "resnet50-v1-7.onnx"}
rng = np.random.default_rng(42)
 
def convolve(x, w, p):
    x = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    windows = sliding_window_view(x, w.shape[2:], axis=(2, 3))
    return np.tensordot(windows, w, ([1, 4, 5], [1, 2, 3])).transpose(0, 3, 1, 2)
 
class Layer:
    params, grads = [], []
 
class Conv(Layer):
    def __init__(self, cin, cout, k=3, p=1):
        self.p = p
        self.params = [rng.normal(0, np.sqrt(2 / (cin * k * k)), (cout, cin, k, k)).astype(np.float32),
                       np.zeros(cout, np.float32)]
    def forward(self, x, train=False):
        self.x = x
        return convolve(x, self.params[0], self.p) + self.params[1][None, :, None, None]
    def backward(self, g):
        w = self.params[0]
        windows = sliding_window_view(np.pad(self.x, ((0, 0), (0, 0)) + ((self.p, self.p),) * 2),
                                      w.shape[2:], axis=(2, 3))
        self.grads = [np.tensordot(g, windows, ([0, 2, 3], [0, 2, 3])), g.sum((0, 2, 3))]
        return convolve(g, w[:, :, ::-1, ::-1].transpose(1, 0, 2, 3), w.shape[2] - 1 - self.p)
 
class ReLU(Layer):
    def forward(self, x, train=False):
        self.mask = x > 0
        return x * self.mask
    def backward(self, g):
        return g * self.mask
 
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
 
def pool(x, op, s=2):
    n, c, h, w = x.shape
    return op(x[:, :, :h // s * s, :w // s * s].reshape(n, c, h // s, s, w // s, s), axis=(3, 5))
 
class MaxPool(Layer):
    def forward(self, x, train=False):
        out = pool(x, np.max)
        self.mask = x == out.repeat(2, 2).repeat(2, 3)
        return out
    def backward(self, g):
        return g.repeat(2, 2).repeat(2, 3) * self.mask
 
class Flatten(Layer):
    def forward(self, x, train=False):
        self.shape = x.shape
        return x.reshape(len(x), -1)
    def backward(self, g):
        return g.reshape(self.shape)
 
class Dense(Layer):
    def __init__(self, nin, nout):
        self.params = [rng.normal(0, np.sqrt(2 / nin), (nin, nout)).astype(np.float32),
                       np.zeros(nout, np.float32)]
    def forward(self, x, train=False):
        self.x = x
        return x @ self.params[0] + self.params[1]
    def backward(self, g):
        self.grads = [self.x.T @ g, g.sum(0)]
        return g @ self.params[0].T
 
class BatchNorm(Layer):
    def __init__(self, n):
        self.params = [np.ones(n, np.float32), np.zeros(n, np.float32)]
        self.mean, self.var = np.zeros(n, np.float32), np.ones(n, np.float32)
    def forward(self, x, train=False):
        self.axes = (0, 2, 3) if x.ndim == 4 else (0,)
        self.shape = (1, -1, 1, 1) if x.ndim == 4 else (1, -1)
        if train:
            mean, var = x.mean(self.axes), x.var(self.axes)
            self.mean = 0.9 * self.mean + 0.1 * mean
            self.var = 0.9 * self.var + 0.1 * var
        else:
            mean, var = self.mean, self.var
        self.std = np.sqrt(var + 1e-5).reshape(self.shape)
        self.xn = (x - mean.reshape(self.shape)) / self.std
        gamma, beta = (p.reshape(self.shape) for p in self.params)
        return gamma * self.xn + beta
    def backward(self, g):
        self.grads = [(g * self.xn).sum(self.axes), g.sum(self.axes)]
        g = g * self.params[0].reshape(self.shape)
        return (g - g.mean(self.axes, keepdims=True)
                - self.xn * (g * self.xn).mean(self.axes, keepdims=True)) / self.std
 
class Dropout(Layer):
    def __init__(self, rate):
        self.rate = rate
    def forward(self, x, train=False):
        self.mask = (rng.random(x.shape) >= self.rate) / (1 - self.rate) if train else 1
        return (x * self.mask).astype(np.float32)
    def backward(self, g):
        return (g * self.mask).astype(np.float32)
 
class EarlyStopping:
    def __init__(self, patience):
        self.patience, self.best, self.wait = patience, np.inf, 0
    def __call__(self, loss):
        self.wait = 0 if loss < self.best else self.wait + 1
        self.best = min(self.best, loss)
        return self.wait >= self.patience
 
def forward(net, x, train=False):
    for layer in net:
        x = layer.forward(x, train)
    return x
 
def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)
 
def predict(net, x):
    return np.concatenate([softmax(forward(net, x[i:i + 32])) for i in range(0, len(x), 32)])
 
def cross_entropy(p, y):
    return -np.log(p[np.arange(len(y)), y] + 1e-9).mean()
 
def train(net, xtr, ytr, xva, yva, epochs, lr, patience=5, batch=32):
    params = [p for layer in net for p in layer.params]
    m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    stop, history, best, step = EarlyStopping(patience), [], None, 0
    for epoch in range(epochs):
        order = rng.permutation(len(xtr))
        for i in range(0, len(xtr), batch):
            idx = order[i:i + batch]
            g = softmax(forward(net, xtr[idx], True))
            g[np.arange(len(idx)), ytr[idx]] -= 1
            g /= len(idx)
            for layer in reversed(net):
                g = layer.backward(g)
            step += 1
            for j, (p, d) in enumerate(zip(params, (d for layer in net for d in layer.grads))):
                m[j] = 0.9 * m[j] + 0.1 * d
                v[j] = 0.999 * v[j] + 0.001 * d * d
                p -= lr * (m[j] / (1 - 0.9**step)) / (np.sqrt(v[j] / (1 - 0.999**step)) + 1e-8)
        history.append([cross_entropy(predict(net, x), y) for x, y in ((xtr, ytr), (xva, yva))])
        print(f"  epoch {epoch + 1}: train={history[-1][0]:.4f} val={history[-1][1]:.4f}")
        done = stop(history[-1][1])
        if stop.wait == 0:
            best = copy.deepcopy(net)
        if done:
            print("  early stopping")
            break
    for layer, state in zip(net, best):
        vars(layer).update(vars(state))
    return np.array(history)
 
def plot_losses(history, path="loss_curves.png"):
    img = np.full((500, 700, 3), 255, np.uint8)
    top = history.max()
    cv2.rectangle(img, (60, 40), (660, 440), (0, 0, 0), 1)
    for col, (name, color) in enumerate((("train", (255, 0, 0)), ("validation", (0, 0, 255)))):
        pts = np.array([(60 + 600 * i / max(len(history) - 1, 1), 440 - 400 * v / top)
                        for i, v in enumerate(history[:, col])], np.int32)
        cv2.polylines(img, [pts], False, color, 2)
        cv2.putText(img, name, (520, 70 + 25 * col), 0, 0.6, color, 2)
    for text, pos in ((f"{top:.2f}", (5, 45)), ("0", (40, 445)), ("1", (60, 465)),
                      (str(len(history)), (645, 465)), ("epoch", (330, 485)), ("loss", (5, 240))):
        cv2.putText(img, text, pos, 0, 0.5, (0, 0, 0), 1)
    cv2.imwrite(path, img)
 
def evaluate(pred, y):
    cm = np.zeros((3, 3))
    np.add.at(cm, (y, pred), 1)
    precision = np.diag(cm) / np.maximum(cm.sum(0), 1)
    recall = np.diag(cm) / np.maximum(cm.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return np.trace(cm) / cm.sum(), precision.mean(), recall.mean(), f1.mean()
 
# Task 1: CNN basics on a 3x3 matrix
x = rng.standard_normal((1, 1, 3, 3)).astype(np.float32)
conv = Conv(1, 1)
feature = conv.forward(x)
activated = ReLU().forward(feature)
flat = Flatten().forward(activated)
stopper = EarlyStopping(2)
for name, value in {
    "Input": x, "Padded (P=1)": np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1))),
    "Convolution": feature, "ReLU": activated, "Sigmoid": sigmoid(feature),
    "Max Pooling": pool(activated, np.max), "Min Pooling": pool(activated, np.min),
    "Global Average Pooling": activated.mean((2, 3)), "Flatten": flat,
    "Dense": Dense(9, 3).forward(flat),
    "Batch Normalization": BatchNorm(1).forward(feature, True),
    "Dropout": Dropout(0.5).forward(feature, True),
    "Early Stopping": [(loss, stopper(loss)) for loss in (0.9, 0.7, 0.8, 0.75)],
}.items():
    print(f"{name}:\n{np.squeeze(value) if name != 'Early Stopping' else value}")
 
classes = sorted(glob.glob(os.path.join(DATA, "*")))
classes = [classes[i] for i in rng.choice(len(classes), 3, replace=False)]
print("Classes:", [os.path.basename(c) for c in classes])
images = np.array([cv2.imread(f) for c in classes
                   for f in sorted(glob.glob(os.path.join(c, "images", "*")))[:200]])
labels = np.repeat(np.arange(3), 200)
splits = [np.concatenate(s) for s in zip(*(np.split(rng.permutation(200) + 200 * c, [140, 170])
                                           for c in range(3)))]
ytr, yva, yte = (labels[s] for s in splits)
 
# Task 2: Custom CNN and overfitting analysis
data = images.transpose(0, 3, 1, 2).astype(np.float32) / 255
mean, std = data[splits[0]].mean((0, 2, 3), keepdims=True), data[splits[0]].std((0, 2, 3), keepdims=True)
data = (data - mean) / std
xtr, xva, xte = (data[s] for s in splits)
 
net = [Conv(3, 8), BatchNorm(8), ReLU(), MaxPool(),
       Conv(8, 16), BatchNorm(16), ReLU(), MaxPool(),
       Conv(16, 32), BatchNorm(32), ReLU(), MaxPool(),
       Flatten(), Dense(32 * 8 * 8, 64), ReLU(), Dropout(0.5), Dense(64, 3)]
print("Training Custom CNN")
plot_losses(train(net, xtr, ytr, xva, yva, epochs=30, lr=0.001))
results = {"Custom CNN": evaluate(predict(net, xte).argmax(1), yte)}
 
# Task 3: Transfer learning with VGG16, MobileNet, ResNet
def extract(path):
    model = cv2.dnn.readNetFromONNX(path)
    features = []
    for img in images:
        rgb = cv2.cvtColor(cv2.resize(img, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        rgb = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        model.setInput(rgb.transpose(2, 0, 1)[None].astype(np.float32))
        features.append(model.forward().ravel())
    return np.array(features)
 
for name, path in MODELS.items():
    if not os.path.exists(path):
        print(f"Skipping {name}: {path} not found")
        continue
    print("Training", name)
    f = extract(path)
    f = ((f - f[splits[0]].mean(0)) / (f[splits[0]].std(0) + 1e-8)).astype(np.float32)
    head = [Dropout(0.5), Dense(f.shape[1], 3)]
    train(head, f[splits[0]], ytr, f[splits[1]], yva, epochs=100, lr=0.001, patience=10)
    results[name] = evaluate(predict(head, f[splits[2]]).argmax(1), yte)
 
print(f"\n{'Model':<12}{'Accuracy':>10}{'Precision':>11}{'Recall':>8}{'F1':>8}")
for name, (a, p, r, f1) in results.items():
    print(f"{name:<12}{a:>10.4f}{p:>11.4f}{r:>8.4f}{f1:>8.4f}")
 