# import numpy as np

# text = """roses are red
# violets are blue
# sugar is sweet
# and so are you
# """

# # Letters <-> numbers
# chars = sorted(set(text))
# V = len(chars)
# stoi = {c: i for i, c in enumerate(chars)}
# itos = {i: c for c, i in stoi.items()}

# # Questions and answers: each letter -> the next letter
# xs = np.array([stoi[c] for c in text[:-1]])
# ys = np.array([stoi[c] for c in text[1:]])
# N = len(xs)

# # Dials: V x V table, row = current letter, columns = scores for each next letter
# rng = np.random.default_rng(1)
# W = rng.normal(size=(V, V)) * 0.1

# def softmax(z):
#     z = z - z.max(axis=1, keepdims=True)
#     e = np.exp(z)
#     return e / e.sum(axis=1, keepdims=True)

# lr = 1.0
# for step in range(1, 501):
#     # Guess
#     p = softmax(W[xs])                       # probability of every next letter

#     # Check
#     loss = -np.mean(np.log(p[np.arange(N), ys]))

#     # Blame: same "guess - answer" as before
#     d = p.copy()
#     d[np.arange(N), ys] -= 1
#     d /= N

#     # Turn the dials
#     dW = np.zeros_like(W)
#     np.add.at(dW, xs, d)
#     W -= lr * dW

#     if step % 100 == 0:
#         print(step, round(loss, 3))

# # Write!
# c = stoi['r']
# out = 'r'
# for _ in range(100):
#     p = softmax(W[[c]])[0]
#     c = rng.choice(V, p=p)                   # pick a letter by probability
#     out += itos[c]
# print(out)



import numpy as np

text = """roses are red
violets are blue
sugar is sweet
and so are you
"""

# Letters <-> numbers
chars = sorted(set(text))
V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}

# Questions and answers: last 3 letters -> next letter
C = 3
idx = [stoi[c] for c in text]
ctx = np.array([idx[i:i+C] for i in range(len(idx) - C)])   # shape (N, 3)
y = np.array([idx[i+C] for i in range(len(idx) - C)])       # shape (N,)
N = len(y)

def onehot(ctx):
    # each letter becomes V numbers (a 1 in its position), 3 letters side by side
    out = np.zeros((len(ctx), C * V))
    for j in range(C):
        out[np.arange(len(ctx)), j * V + ctx[:, j]] = 1
    return out

X = onehot(ctx)                                              # shape (N, 3*V)

# Dials
H = 64
rng = np.random.default_rng(1)
W1 = rng.normal(size=(C * V, H)) * 0.1
b1 = np.zeros(H)
W2 = rng.normal(size=(H, V)) * 0.1
b2 = np.zeros(V)

def relu(z):
    return np.maximum(0, z)

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

lr = 0.5
for step in range(1, 1001):
    # Guess
    h = relu(X @ W1 + b1)
    p = softmax(h @ W2 + b2)

    # Check
    loss = -np.mean(np.log(p[np.arange(N), y]))

    # Blame (same as your XOR code, with softmax's "guess - answer")
    d2 = p.copy()
    d2[np.arange(N), y] -= 1
    d2 /= N
    d1 = (d2 @ W2.T) * (h > 0)

    # Turn the dials
    W2 -= lr * h.T @ d2
    b2 -= lr * d2.sum(axis=0)
    W1 -= lr * X.T @ d1
    b1 -= lr * d1.sum(axis=0)

    if step % 100 == 0:
        print(step, round(loss, 3))

# Write!
context = [stoi[c] for c in "ros"]
out = "ros"
for _ in range(150):
    h = relu(onehot(np.array([context])) @ W1 + b1)
    p = softmax(h @ W2 + b2)[0]
    nxt = rng.choice(V, p=p)
    out += itos[nxt]
    context = context[1:] + [nxt]     # slide the window: drop oldest, add newest
print(out)