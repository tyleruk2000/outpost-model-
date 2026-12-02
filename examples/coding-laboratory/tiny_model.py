"""Train a one-head character language model for one update on CPU."""
import math
import torch
from torch.nn import functional as F

torch.set_num_threads(1)
torch.manual_seed(7)
alphabet = "act "
text = "a cat "
ids = torch.tensor([alphabet.index(character) for character in text])
inputs = ids[:-1]
targets = ids[1:]

# Each row is a learned vector for one character.
width = 4
embedding = torch.nn.Parameter(torch.randn(len(alphabet), width) * 0.1)
query_weight = torch.nn.Parameter(torch.randn(width, width) * 0.1)
key_weight = torch.nn.Parameter(torch.randn(width, width) * 0.1)
value_weight = torch.nn.Parameter(torch.randn(width, width) * 0.1)
parameters = [embedding, query_weight, key_weight, value_weight]


def predict(tokens):
    """Use earlier characters to score the next one at each position."""
    vectors = embedding[tokens]
    queries = vectors @ query_weight
    keys = vectors @ key_weight
    values = vectors @ value_weight
    scores = queries @ keys.T / math.sqrt(width)
    future = torch.ones_like(scores, dtype=torch.bool).triu(1)
    attention = torch.softmax(scores.masked_fill(future, -torch.inf), dim=-1)
    mixed = vectors + attention @ values
    return mixed @ embedding.T


rate = 0.2
before = embedding.detach().clone()
logits = predict(inputs)
loss = F.cross_entropy(logits, targets)
loss.backward()
gradient = embedding.grad.clone()
with torch.no_grad():
    for parameter in parameters:
        parameter.add_(parameter.grad, alpha=-rate)
after = embedding.detach().clone()
change = after - before
with torch.no_grad():
    chances = predict(ids)[-1].softmax(dim=-1)
    choice = alphabet[chances.argmax().item()]
print("Loss before the update:", loss.item())
print("Largest embedding change:", change.abs().max().item())
print("Most likely next character:", repr(choice), "chances:", chances.tolist())
