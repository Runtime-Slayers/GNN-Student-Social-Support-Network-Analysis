"""
Graph Neural Networks for Student Social Support Network Analysis
Predicting Wellbeing Risk from Peer Interaction Structure
"""
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def relu(x):
    return np.maximum(0, x)

def generate_student_network(n_students=100, seed=42):
    np.random.seed(seed)
    adj = np.zeros((n_students, n_students))
    for i in range(n_students):
        n_friends = np.random.poisson(4)
        friends = np.random.choice([j for j in range(n_students) if j != i],
                                   min(n_friends, n_students - 1), replace=False)
        for f in friends:
            adj[i, f] = adj[f, i] = 1
    features = np.random.randn(n_students, 8)  # GPA, attendance, messages, etc.
    labels = (features[:, 0] < -0.5).astype(int)  # at-risk flag
    return adj, features, labels

def normalize_adjacency(adj):
    deg = adj.sum(axis=1)
    d_inv_sqrt = np.where(deg > 0, 1 / np.sqrt(deg), 0)
    D = np.diag(d_inv_sqrt)
    A_hat = np.eye(len(adj)) + adj
    return D @ A_hat @ D

def gcn_layer(A_norm, H, W):
    return relu(A_norm @ H @ W)

def train_gcn(adj, features, labels, hidden=16, epochs=100, lr=0.01, seed=0):
    np.random.seed(seed)
    n, f_in = features.shape
    A_norm = normalize_adjacency(adj)
    W1 = np.random.randn(f_in, hidden) * 0.1
    W2 = np.random.randn(hidden, 1) * 0.1

    for epoch in range(epochs):
        H1 = gcn_layer(A_norm, features, W1)
        out = sigmoid(A_norm @ H1 @ W2).flatten()
        loss = -np.mean(labels * np.log(out + 1e-9) + (1 - labels) * np.log(1 - out + 1e-9))
        dout = out - labels
        dW2 = (A_norm @ H1).T @ dout[:, None] / n
        dH1 = (A_norm @ dout[:, None]) @ W2.T * (H1 > 0)
        dW1 = (A_norm @ features).T @ dH1 / n
        W2 -= lr * dW2
        W1 -= lr * dW1
        if (epoch + 1) % 20 == 0:
            pred = (out > 0.5).astype(int)
            acc = (pred == labels).mean()
            print(f"  Epoch {epoch+1:3d}  loss={loss:.4f}  acc={acc:.3f}")
    return W1, W2

if __name__ == "__main__":
    print("Generating student social network (100 students)...")
    adj, features, labels = generate_student_network(100)
    print(f"  At-risk students: {labels.sum()}/{len(labels)}")
    print("Training GCN model...")
    W1, W2 = train_gcn(adj, features, labels)
    print("GNN training complete.")
