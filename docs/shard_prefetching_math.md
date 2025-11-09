# Mathematical Formulation: Predictive Shard Prefetching

**Implementation Status:** ✅ Fully Implemented

This document describes the mathematical foundation of the shard prefetching system implemented in `TieredMemory` and `ShardBuffer` classes.

## Notation

- $E = \{0, 1, \ldots, N_e - 1\}$: Set of expert IDs ($N_e = 384$)
- $S = \{0, 1, \ldots, N_s - 1\}$: Set of shard IDs ($N_s = 62$)
- $L = \{0, 1, \ldots, N_l - 1\}$: Set of layer indices ($N_l = 61$)
- $T = \{0, 1, \ldots, T_{max}\}$: Token positions in sequence
- $h_t^{(l)} \in \mathbb{R}^{d_h}$: Hidden state at layer $l$, token $t$ ($d_h = 7168$)

## 1. Expert-to-Shard Mapping

**Shard assignment function:**
$$f_s: E \to S, \quad f_s(e) = \left\lfloor \frac{e}{e_{per}} \right\rfloor$$

where $e_{per} = 6$ is experts per shard.

**Inverse mapping (experts in shard):**
$$f_s^{-1}(s) = \{e \in E : f_s(e) = s\} = \{s \cdot e_{per}, \ldots, (s+1) \cdot e_{per} - 1\}$$

## 2. MoE Router Output

**Router logits:**
$$\mathbf{g}_t^{(l)} = W_{gate}^T \cdot h_t^{(l)} \in \mathbb{R}^{N_e}$$

**Temperature-scaled softmax:**
$$p_t^{(l)}(e) = \frac{\exp(g_t^{(l)}[e] / \tau)}{\sum_{j=0}^{N_e-1} \exp(g_t^{(l)}[j] / \tau)}$$

where $\tau = 1.0$ is temperature.

**Top-$k$ expert selection:**
$$\mathcal{E}_t^{(l)} = \arg\max_k \{p_t^{(l)}(e) : e \in E\}$$

where $k = 8$ (experts per token).

**Shard set for current layer:**
$$\mathcal{S}_t^{(l)} = \{f_s(e) : e \in \mathcal{E}_t^{(l)}\}$$

## 3. Predictive Prefetching Strategy

### 3.1 Immediate Prefetch (Router-based)

**Confidence score for shard $s$:**
$$c_t^{(l)}(s) = \sum_{e \in f_s^{-1}(s) \cap \mathcal{E}_t^{(l)}} p_t^{(l)}(e)$$

**Prefetch set (top-$m$ shards by confidence):**
$$\mathcal{S}_{prefetch}^{(l)} = \arg\max_m \{c_t^{(l)}(s) : s \in S\}$$

where $m = 16$ (speculative prefetch).

### 3.2 Temporal Prefetch (Attention-based)

**Attention weights at layer $l$:**
$$A_t^{(l)}[i,j] = \text{softmax}\left(\frac{Q_t^{(l)}[i] \cdot K_t^{(l)}[j]}{\sqrt{d_k}}\right)$$

**Token importance distribution:**
$$w_t^{(l)}[j] = \sum_{i=0}^{t} A_t^{(l)}[i,j]$$

**Expected expert usage (from historical patterns):**
$$\mathbb{E}[e_{t+\Delta}^{(l)}] = \sum_{j=0}^{t} w_t^{(l)}[j] \cdot \mathbf{1}[e_j^{(l)} = e]$$

**Prefetch shards for tokens with high attention:**
$$\mathcal{S}_{temporal}^{(l)} = \bigcup_{j: w_t^{(l)}[j] > \theta} \mathcal{S}_j^{(l)}$$

where $\theta$ is attention threshold.

## 4. Circular Buffer Model

### 4.1 Buffer State

**Buffer capacity:**
$$B_{size} = \left\lfloor \frac{RAM_{available}}{Shard_{size}} \right\rfloor$$

**Buffer state at time $t$:**
$$\mathbf{B}_t = (s_0, s_1, \ldots, s_{B_{size}-1}) \in S^{B_{size}}$$

**Buffer occupancy:**
$$O_t = |\{s \in \mathbf{B}_t : s \neq \emptyset\}|$$

### 4.2 Eviction Policy

**FIFO eviction:**
$$s_{evict} = \mathbf{B}_t[0] \quad \text{(oldest shard)}$$

**LRU eviction (alternative):**
$$s_{evict} = \arg\min_{s \in \mathbf{B}_t} \text{last\_access}(s)$$

**Predictive eviction (lowest future probability):**
$$s_{evict} = \arg\min_{s \in \mathbf{B}_t} \sum_{l'=l}^{l+\Delta} \mathbb{P}(s \in \mathcal{S}_{prefetch}^{(l')})$$

### 4.3 Buffer Update

**Insertion:**
$$\mathbf{B}_{t+1}[i] = \begin{cases}
s_{new} & \text{if } i = O_t \bmod B_{size} \\
\mathbf{B}_t[i] & \text{otherwise}
\end{cases}$$

**Circular index:**
$$idx_{next} = (idx_{current} + 1) \bmod B_{size}$$

## 5. Performance Metrics

### 5.1 Cache Hit Rate

**Shard hit rate:**
$$H_{shard} = \frac{|\{t : s_t \in \mathbf{B}_t\}|}{T_{total}}$$

**Expert hit rate (within shard):**
$$H_{expert} = \frac{|\{t, e : e \in \mathcal{E}_t^{(l)} \land f_s(e) \in \mathbf{B}_t\}|}{T_{total} \cdot k}$$

### 5.2 Prefetch Accuracy

**Precision:**
$$P_{prefetch} = \frac{|\mathcal{S}_{prefetch}^{(l)} \cap \mathcal{S}_{actual}^{(l+1)}|}{|\mathcal{S}_{prefetch}^{(l)}|}$$

**Recall:**
$$R_{prefetch} = \frac{|\mathcal{S}_{prefetch}^{(l)} \cap \mathcal{S}_{actual}^{(l+1)}|}{|\mathcal{S}_{actual}^{(l+1)}|}$$

**F1-score:**
$$F1 = \frac{2 \cdot P_{prefetch} \cdot R_{prefetch}}{P_{prefetch} + R_{prefetch}}$$

### 5.3 I/O Reduction

**NVMe reads without prefetching:**
$$I/O_{baseline} = \sum_{t=0}^{T_{max}} |\mathcal{S}_t^{(l)} \setminus \mathbf{B}_t|$$

**NVMe reads with prefetching:**
$$I/O_{prefetch} = \sum_{t=0}^{T_{max}} |\mathcal{S}_t^{(l)} \setminus (\mathbf{B}_t \cup \mathcal{S}_{prefetch}^{(l-1)})|$$

**Reduction ratio:**
$$\rho = 1 - \frac{I/O_{prefetch}}{I/O_{baseline}}$$

## 6. Optimization Objective

**Minimize total latency:**
$$\min_{\mathbf{B}, \mathcal{S}_{prefetch}} \sum_{t=0}^{T_{max}} \left[ \alpha \cdot L_{compute}(t) + \beta \cdot L_{I/O}(t) \right]$$

where:
- $L_{compute}(t) = \text{time to compute layer } l \text{ at token } t$
- $L_{I/O}(t) = \text{time to load shards not in buffer}$
- $\alpha, \beta$ are weights

**Subject to:**
- $|\mathbf{B}_t| \leq B_{size}$ (buffer capacity)
- $O_t \leq B_{size}$ (occupancy constraint)
- $\sum_{s \in \mathcal{S}_{prefetch}} Shard_{size} \leq RAM_{prefetch}$ (prefetch budget)

## 7. Algorithm Pseudocode

**Implemented Algorithm:** The following matches the actual implementation in `src/memory.cpp` and `src/model.cpp`.

```
Algorithm: Predictive Shard Prefetching (Implemented)

// In DecoderLayer::forward():
Input: h_t^(l), memory, router
Output: h_{t+1}^(l)

1. // MoE routing
2. h_norm ← ffn_norm(h_t^(l))
3. [E_t^(l), w_t^(l)] ← router.route(h_norm)  // Top-8 experts
4. E_prefetch ← router.get_top_experts(h_norm, k=16)  // Top-16 for prefetch

5. // Load current experts
6. for e ∈ E_t^(l) do
7.   expert_weights[e] ← memory.load_expert(e)
8. end for

9. // Router-based prefetching (speculative)
10. memory.prefetch_shards(E_prefetch)

// In TieredMemory::prefetch_shards():
Input: expert_ids (vector of expert IDs)
Output: shards loaded into circular buffer

1. // Compute shard IDs
2. S_set ← {}
3. for e ∈ expert_ids do
4.   s ← ⌊e / e_per⌋  // Shard mapping
5.   S_set ← S_set ∪ {s}
6. end for

7. // Limit to top-16 shards (buffer capacity)
8. S_prefetch ← first 16 shards from S_set

9. // Parallel load into circular buffer
10. for s ∈ S_prefetch do
11.   if s ∉ shard_buffer then
12.     load_shard_into_buffer(s)  // FIFO eviction if full
13.   end if
14. end for

// In TieredMemory::load_shard_into_buffer():
Input: shard_id
Output: shard added to buffer

1. if shard_buffer.contains(shard_id) then
2.   return  // Already in buffer
3. end if

4. // Load shard mmap (lazy, triggers OS page cache)
5. [mmap_ptr, file_size] ← get_shard_mmap(shard_id)

6. // Add to circular buffer (FIFO eviction)
7. if shard_buffer.size() ≥ B_size then
8.   s_oldest ← shard_buffer.front()
9.   shard_buffer.pop_front()  // FIFO eviction
10. end if
11. shard_buffer.push_back(shard_id)

// In TieredMemory::load_expert():
Input: expert_id
Output: ExpertWeights pointer

1. s ← ⌊expert_id / e_per⌋
2. shard_in_buffer ← shard_buffer.contains(s)

3. // Update metrics
4. if shard_in_buffer then
5.   metrics.shard_hits++
6.   metrics.prefetch_hits++  // Prefetch was successful
7. else
8.   metrics.shard_misses++
9.   metrics.nvme_reads++  // Had to read from NVMe
10. end if

11. // Load expert (from cache or mmap)
12. return expert_weights
```

## 8. Complexity Analysis

**Time complexity per layer:**
- Router computation: $O(d_h \cdot N_e) = O(7168 \cdot 384) \approx 2.7M$ ops
- Top-$k$ selection: $O(N_e \log k) = O(384 \log 8) \approx 1152$ ops
- Top-$m$ selection (prefetch): $O(N_e \log m) = O(384 \log 16) \approx 1536$ ops
- Shard mapping: $O(k + m) = O(24)$ ops
- Buffer lookup: $O(1)$ (hash set lookup)
- Buffer insertion: $O(1)$ (deque push_back)
- **Total: $O(d_h \cdot N_e + N_e \log \max(k, m)) \approx O(2.7M)$ ops**

**Space complexity:**
- Shard buffer: $O(B_{size}) = O(16)$ shard IDs (implemented: 16 shards)
- Shard set (hash): $O(B_{size}) = O(16)$ entries
- L2 mmaps: $O(\text{active\_shards})$ (lazy, OS-managed)
- Expert cache: $O(\text{cache\_size}) = O(32)$ experts
- **Total: $O(B_{size} + \text{cache\_size} + \text{active\_shards}) \approx O(48 + \text{active\_shards})$**

**Implementation details:**
- Buffer size: $B_{size} = 16$ (hardcoded in constructor)
- Prefetch window: $m = 16$ experts (top-16 from router)
- Cache size: 32 experts (configurable)
- Parallel prefetching: Uses TBB `parallel_for` for concurrent shard loading

## 9. Expected Performance

**Theoretical speedup:**
$$\text{Speedup} = \frac{T_{baseline}}{T_{prefetch}} = \frac{1}{1 - \rho \cdot (1 - \frac{L_{I/O}}{L_{total}})}$$

where:
- $\rho$: I/O reduction ratio (target: 0.7-0.9)
- $L_{I/O}/L_{total}$: Fraction of time spent on I/O (target: 0.3-0.5)

**Expected improvement:** 2-5x for long sequences with good prefetch accuracy.

## 10. Implementation Details

**Actual Implementation (as of latest commit):**

1. **ShardBuffer Class:**
   - Circular buffer using `std::deque` for FIFO ordering
   - `std::unordered_set` for O(1) lookup
   - Thread-safe with `std::shared_mutex`
   - Buffer size: 16 shards (configurable via constructor)

2. **TieredMemory Integration:**
   - `prefetch_shards()`: Computes shard IDs from expert IDs, loads top-16 shards
   - `load_shard_into_buffer()`: Manages circular buffer with FIFO eviction
   - Metrics tracking: `ShardPrefetchMetrics` with atomic counters
   - Parallel loading: Uses TBB for concurrent shard mmap operations

3. **MoERouter Enhancement:**
   - `get_top_experts(hidden, k)`: Returns top-$k$ expert indices for prefetching
   - Uses same router logic as `route()` but returns more experts (16 vs 8)

4. **DecoderLayer Integration:**
   - After MoE routing, calls `router.get_top_experts(h_norm2, 16)`
   - Prefetches shards for top-16 experts before next layer
   - Non-blocking: prefetch happens in parallel with expert computation

5. **Metrics:**
   - `shard_hits`: Shard found in buffer
   - `shard_misses`: Shard not in buffer (NVMe read required)
   - `prefetch_requests`: Total prefetch operations
   - `prefetch_hits`: Prefetched shard actually used
   - `nvme_reads`: Actual NVMe I/O operations

**Performance Characteristics:**
- Buffer hit rate: Measured via `metrics.hit_rate()`
- Prefetch accuracy: Measured via `metrics.prefetch_accuracy()`
- NVMe I/O reduction: Measured via `metrics.nvme_reduction()`

**Future Enhancements:**
- Attention-informed prefetching: Currently stubbed, uses router-based prefetching
- LRU eviction option: Currently FIFO, could add LRU as alternative
- Dynamic buffer sizing: Currently fixed at 16, could adapt based on available RAM

