# Step 1: build every example of (a + b) mod p
import random

p = 97
data = []
for a in range(p):
    for b in range(p):
        data.append((a, b, (a + b) % p))

# Step 2: shuffle, then hide 70% of examples for testing
random.seed(0)
random.shuffle(data)

n_train = int(0.3 * len(data))
train = data[:n_train]
test = data[n_train:]

# Checks: only run when this file is run directly
if __name__ == "__main__":
    print("total examples:", len(data))
    print("train:", len(train), " test:", len(test))
    print("first 5 training examples:", train[:5])
    seen_a = {a for a, b, c in train}
    print("different 'a' values in train:", len(seen_a), "of", p)
