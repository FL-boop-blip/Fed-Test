# 3. GRAPH-BASED METHODOLOGY

## 3.1 Preliminary: FL as Graph Signal Processing

We model the Federated Learning system as a **Dynamic Undirected Weighted Graph**, denoted as $\mathcal{G}^t = (\mathcal{V}, \mathcal{E}^t, \mathbf{W}^t)$.

- **Nodes ($\mathcal{V}$):** The set of $N$ clients, $\mathcal{V} = \{1, \dots, N\}$.
- **Edges ($\mathcal{E}^t$):** An edge $(i, j)$ exists if clients $i$ and $j$ exhibit statistical similarity in their data distributions.
- **Weights ($\mathbf{W}^t$):** A weighted adjacency matrix where $W_{i,j}^t \in [0, 1]$ quantifies the correlation strength between client $i$ and $j$.

We treat the local dual variables $\{\lambda_k\}_{k=1}^N$ as a **Graph Signal** defined on the nodes of $\mathcal{G}^t$. Under the assumption of Non-IID data, the graph topology encodes the underlying data manifold. Our objective is to exploit this topology to recover missing signals and correct global aggregation bias.



## 3.2 Dynamic Graph Topology Learning

Since the underlying data distribution is unknown and privacy constraints prevent data sharing, we learn the graph topology $\mathcal{G}^t$ online based on uploaded gradient updates.

Edge Weight Estimation:

In round $t$, for any pair of active clients $i, j \in \mathcal{S}_t$ (where $\mathcal{S}_t \subset \mathcal{V}$ is the active set), we compute the instantaneous similarity via cosine similarity of their model updates:

$$s_{i,j}^t = \frac{1}{2} \left( \frac{\langle \Delta_i^t, \Delta_j^t \rangle}{\|\Delta_i^t\| \|\Delta_j^t\|} + 1 \right)$$

To construct a robust adjacency matrix $\mathbf{W}^t$ and mitigate stochastic noise from mini-batch sampling, we employ an Exponential Moving Average (EMA) update strategy:

$$W_{i,j}^t = (1 - \gamma) W_{i,j}^{t-1} + \gamma \cdot s_{i,j}^t$$

where $\gamma$ is the momentum factor.



## 3.3 Module 1: Dual Signal Reconstruction via Graph Smoothness

Client dropout results in **missing values** in the dual graph signal. We address this as a **Graph Signal Reconstruction** problem. We leverage the **smoothness assumption**: clients connected by high-weight edges (similar data) should possess similar dual drifts.

Server-Maintained Virtual State:

The server maintains a complete state vector of reference dual variables $\hat{\boldsymbol{\Lambda}}^t = \{\hat{\lambda}_1^t, \dots, \hat{\lambda}_N^t\}$.

1. **Observation Update:** For active nodes $i \in \mathcal{S}_t$, the state is updated by the observed ground truth: $\hat{\lambda}_i^t = \lambda_i^t$.

2. **Signal Reconstruction (Virtual Update):** For inactive nodes $k \notin \mathcal{S}_t$, we reconstruct their signal by aggregating information from their active neighbors $\mathcal{N}_k^t = \{j \in \mathcal{S}_t \mid W_{k,j}^t > 0\}$. The update rule is formulated as a Laplacian-based smoothing operation:

   $$\hat{\lambda}_k^t = \hat{\lambda}_k^{t-1} + \beta \sum_{j \in \mathcal{N}_k^t} \frac{W_{k,j}^t}{\sum_{m \in \mathcal{N}_k^t} W_{k,m}^t} (\lambda_j^t - \hat{\lambda}_j^{t-1})$$

   Here, the term in the summation represents the estimated drift projected from the active neighborhood.

Hot-Start Deployment:

When a straggler node $i$ becomes active in round $t+1$, it downloads the reconstructed signal $\hat{\lambda}_i^t$ to initialize its local dual variable, effectively bypassing the staleness gap.

## 3.4 Module 2: Topology-Aware Dual Amplification

Standard aggregation fails because the sum is taken over a partial set $\mathcal{S}_t$. We propose a **Topology-Aware Amplification** strategy that partitions the graph based on the current active nodes.

Voronoi Partitioning on Graph:

We treat the active nodes $\mathcal{S}_t$ as "centers" and partition the entire graph $\mathcal{V}$ into Voronoi regions. Each inactive node $k \notin \mathcal{S}_t$ is assigned to the region of its topologically closest active node $i^*$:

$$i^* = \arg\max_{j \in \mathcal{S}_t} W_{k,j}^t$$

Let $\mathcal{V}_i^t$ denote the set of nodes (including itself) assigned to active node $i$. The **Topological Importance Weight** $D_i^t$ is defined as the cardinality of its Voronoi region:

$$D_i^t = |\mathcal{V}_i^t| = 1 + \sum_{k \notin \mathcal{S}_t} \mathbb{I}(i = \arg\max_{j \in \mathcal{S}_t} W_{k,j}^t)$$

Global Dual Correction:

The global dual update is then computed as a weighted sum, where each active node represents the collective contribution of its topological neighborhood:

$$\lambda_0^{t+1} = \lambda_0^t + \frac{\rho}{N} \sum_{i \in \mathcal{S}_t} D_i^t (w_0^t - w_i^{t+1})$$

This ensures that the magnitude of the global dual update approximates the full-participation scenario, restoring the effectiveness of the ADMM constraint.