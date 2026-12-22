# Recommender Systems

## References

### Books

- AGGARWAL, Charu C. **Recommender systems: the textbook**. Springer, 2016.

- JANNACH, Dietmar et al. **Recommender systems: an introduction**. Cambridge University Press, 2010, Cambridge Books Online, 2011.

## Reading List

**Working Title**: Propagation of Interaction-Matrix Perturbations across Multiple Graph Representations in Recommender Systems: A Spectral Analysis of Recommendation Stability

### Tier 0: Fundamentals

AGGARWAL, Charu C. **Recommender systems**. Springer, 2016.

- ✅ Chapter 1: An Introduction to Recommender Systems
- ✅ Chapter 2: Neighborhood-Based Collaborative Filtering
- ⌛ Chapter 3: Model-Based Collaborative Filtering (Section 3.6 Latent Factor Models)
- ✅ Chapter 7: Evaluating Recommender Systems

### Week 1: Graph-based recommendation

**Goal**: Understand user-item bipartite graphs, adjacency matrices and graph propagation.

**Deliverable**: Notes explaining bipartite graphs and LightGCN propagation.

**Readings**:

- WANG, Xiang et al. Neural Graph Collaborative Filtering. In: Paris, France: Association for Computing Machinery, 2019. DOI: https://doi.org/10.1145/3331184.3331267. Disponível em: https://doi.org/10.1145/3331184.3331267.

- HE, Xiangnan et al. LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. In: Virtual Event, China: Association for Computing Machinery, 2020. DOI: https://doi.org/10.1145/3397271.3401063. Disponível em: https://doi.org/10.1145/3397271.3401063.

### Week 2: Multi-graph recommendation

**Goal**: Understand user-user, item-item and user-item graph representation.

**Deliverable**: Diagram and mathematical description of the three graph representations.

**Readings**:

- SUN, Jianing et al. Multi-graph Convolution Collaborative Filtering. In: 2019. DOI: https://doi.org/10.1109/ICDM.2019.00165.

### Week 3: Graph projections and co-occurrence

**Goal**: Understand $RR^T$, $R^TR$, and graph construction from shared interactions.

**Deliverable**: Python implementation of $RR^T$ and $R^TR$.

**Readings**:

- ZHOU, Tao et al. Bipartite network projection and personal recommendation. Phys. Rev. E, [s. l.], v. 76, n. 4, p. 46115, out. 2007. DOI: https://doi.org/10.1103/PhysRevE.76.046115. Disponível em: https://link.aps.org/doi/10.1103/PhysRevE.76.046115.

- (OPTIONAL) AHMED, Nesreen; DUFFIELD, Nick; XIA, Liangzhen. Sampling for Approximate Bipartite Network Projection. In: LANG, Jérôme (org.). International Joint Conferences on Artificial Intelligence Organization, jul. 2018. DOI: https://doi.org/10.24963/ijcai.2018/456. Disponível em: https://doi.org/10.24963/ijcai.2018/456.

- (OPTIONAL) LIANG, Dawen et al. Factorization Meets the Item Embedding: Regularizing Matrix Factorization with Item Co-occurrence. In: Boston, Massachusetts, USA: Association for Computing Machinery, 2016. DOI: https://doi.org/10.1145/2959100.2959182. Disponível em: https://doi.org/10.1145/2959100.2959182.

### Week 4: Matrix perturbation theory

**Goal**: Study matrix norms, perturbation magnitude, low-rank perturbations and matrix multiplication.

**Deliverable**: Notes on matrix norms and perturbation equations. 

**Readings**:

- STEWART, G. W.; SUN, J. Matrix Perturbation Theory. [S. l.]: Elsevier Science, 1990. Disponível em: https://books.google.com.br/books?id=bIYEogEACAAJ.

### Week 5: Graph theory and structure 

**Goal**: Understand adjacency matrices, degree distributions, graph density and Laplacians.

**Deliverable**: Summary of relevant graph structural properties.

**Readings**:

- MERRIS, Russell. Laplacian matrices of graphs: a survey. Linear Algebra and its Applications, [s. l.], v. 197-198, p. 143-176, 1994. DOI: https://doi.org/https://doi.org/10.1016/0024-3795(94)90486-3. Disponível em: https://www.sciencedirect.com/science/article/pii/0024379594904863.

### Week 6: Graph perturbation and stability

**Goal**: Understand how graph modifications affect graph operators and GNN stability.

**Deliverable**: Notes connecting graph perturbations to stability. 

**Readings**:

- GAMA, Fernando; RIBEIRO, Alejandro; BRUNA, Joan. Stability of graph neural networks to relative perturbations. In: ICASSP 2020-2020 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP). IEEE, 2020. p. 9070-9074. Disponível em: https://arxiv.org/pdf/1910.09655.

### Week 7: Mathematical formulation

**Goal**: Formalize how $\Delta R$ propagates into the three adjacency matrices.

**Deliverable**: Preliminary mathematical formulation of paper 1.

**Task**: Review the previous readings and derive the perturbation equations.

### Week 8: Experimental preparation

**Goal**: Build the initial experimental framework for paper 1.

**Deliverable**: Initial experimental results using MovieLens.

**Task**: Review [MovieLens documentation](https://grouplens.org/datasets/movielens/100k/) and implement graph construction and perturbation experiments.