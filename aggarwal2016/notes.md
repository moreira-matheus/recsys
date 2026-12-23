# Recommender Systems: The Textbook

**TABLE OF CONTENTS**:

1. [An Introduction to Recommender Systems](#chapter-1-an-introduction-to-recommender-systems)
    - 1.1 [Introduction](#11-introduction)
    - 1.2 [Goals of Recommender Systems](#12-goals-of-recommender-systems)
    - 1.3 [Basic Models of Recommender Systems](#13-basic-models-of-recommender-systems)
    - 1.4 [Domain-specific Challenges in Recommender Systems](#14-domain-specific-challenges-in-recommender-systems)
    - 1.5 [Advanced Topics and Applications](#15-advanced-topics-and-applications)
2. [Neighborhood-Based Collaborative Filtering](#chapter-2-neighborhood-based-collaborative-filtering)
    - 2.1 [Introduction](#21-introduction)
    - 2.2 [Key Propoerties of Ratings Matrices](#22-key-properties-of-ratings-matrices)
    - 2.3 [Predicting Ratings with Neighborhood-Based Methods](#23-predicting-ratings-with-neighborhood-based-methods)
    - 2.4 [Clustering and Neighborhood-Based Methods](#24-clustering-and-neighborhood-based-methods)
    - 2.5 [Dimensionality Reduction and Neighborhood Methods](#25-dimensionality-reduction-and-neighborhood-methods)
    - 2.6 [A Regression Modeling View of Neighborhood Methods](#26-a-regression-modeling-view-of-neighborhood-methods)
    - 2.7 [Graph Models for Neighborhood-Based Methods](#27-graph-models-for-neighborhood-based-methods)
3. [Model-Based Collaborative Filtering](#chapter-3-model-based-collaborative-filtering)
    - 3.6 [Latent Factor Models](#36-latent-factor-models)
4. Content-Based Recommender Systems
5. Knowledge-Based Recommmender Systems
6. Ensemble-Based and Hybrid Recommender Systems
7. [Evaluating Recommender Systems](#chapter-7-evaluating-recommender-systems)
    - 7.1 [Introduction](#71-introduction)
    - 7.2 [Evaluation Paradigm](#72-evaluation-paradigms)
    - 7.3 [General Goals of Evaluation Design](#73-general-goals-of-evaluation-design)
    - 7.4 [Design Issues in Offline Recommnder Evaluation](#74-design-issues-in-offline-recommender-evaluation)
    - 7.5 [Accuracy Metrics in Offline Evaluation](#75-accuracy-metrics-in-offline-evaluation)
    - 7.6 [Limitations of Evaluation Measures](#76-limitations-of-evaluation-measures) 

---

## Chapter 1: An Introduction to Recommender Systems

### 1.1 Introduction

**User**: entity to which the recommendation is provided.

**Item**: product being recommended.

**Knowledge-based recommender systems**: recommendations are based on *user*-specified requirements rather than history.

**Collaborative filtering**: using ratings from multiple users in a *collaborative* way to predict missing ratings.

**Content-based recommender systems**: users' ratings and attribute descriptions are leveraged to make predictions.

### 1.2 Goals of Recommender Systems

**Recommendation problem**:
- Prediction version of problem:
    - Predicts rating for user-item combination. Assumes training data is available.
    - For $m$ users and $n$ items, corresponds to an incomplete $m \times n$ matrix.
    - Also referred to as *matrix completion problem*.
- Ranking version of problem:
    - Recommends the top-$k$ items for a particular user (or less commonly  the top-$k$ users to target with an item).
    - Also referred to as *top-$k$ recommendation problem*.

**Common operational and technical goals**:
1. <u>Relevance</u>: recommending items which are relevant to the users.
2. <u>Novelty</u>: recommending items the user has not seen in the past.
3. <u>Serendipity</u>: recommending items which are somewhat unexected, coming across as a "lucky discovery".
4. <u>Increasing recommendation diversity</u>: avoid recommending items which are too similar.

**Commercial recommender systems**:
- GroupLens Recommender System
- Amazon.com Recommender System
- Netflix Movie Recommender System
- Google News Personalization System
- Facebook Friend Recommendations

### 1.3 Basic Models of Recommender Systems

#### 1.3.1 Collaborative Filtering Models

Use ratings provided by multiple users to make recommendations.

The main challenge is that ratings matrices are *sparse*.
- Specified ratings are also known as *observed ratings*.

Most models use either inter-item correlation or inter-user correlation. Some use both.

**Types of models to impute missing values**:

1. <u>Memory-based methods</u>: also referred to as *neighborhood-based collaborative filtering algorithms*. AMong the earliest collaborative filtering algorithms. Ratings of user-item combinations are predicted based on their neighborhoods.
    - **Approaches**:
        - *User-based collaborative filtering*: determine users who are similar to a target user $A$; infer values for unobserved ratings of $A$ by computing weighted averages of the ratings of the similar users.
        - *Item-based collaborative filtering*: determine set of items $S$ which are most similar to target item $B$; the ratings of $S$ by user $A$ are used to predict whether $A$ will like item $B$.
    - **Pros**: Techniques are simple to implement, recommendations are easy to explain.
    - **Cons**: Do not work well with sparse matrices.
2. <u>Model-based methods</u>: machine learning and data mining models are used to make predictions; if models are parameterized, parameters are learned using optimization.
    - **Examples**: decision trees, rule-based models, Bayesian methods, [latent factor models](https://rafalab.dfci.harvard.edu/dsbook-part-2/highdim/latent-factor-models.html).

**Types of ratings**:

*Interval-based ratings*: a discrete set of ordered numbers is used to quantify like or dislike.

*Forced choice rating system*: system in which a neutral rating is missing.

*Ordinal ratings*: a discrete set of ordered categorical values to express like or dislike.

*Binary ratings*: users indicate only a like or dislike for the item.
- *Unary ratings*: special case, in which the user can specify a liking for an item but not a dislike; particularly common in [implicit feedback data sets](https://ieeexplore.ieee.org/document/4781121).

> NOTE: "Pre-substitution of missing ratings is not recommended in explicit ratings matrices. In explicit ratings matrices with both likes and dislikes, the substitution of missing entries with any value (such as a $0$ or the row/column/data mean) always leads to a significant amount of bias in the analysis." (p. 12)

**Collaborative filtering** can be seen as a special case of [missing value analysis](https://bookdown.org/drki_musa/dataanalysis/introduction-to-missing-data-analysis.html) in which the data matrix is very large and sparse.

**Collaborative filtering** can also be seen as a generalization of classification and regression modeling, in which any column is allowed to have missing values, instead of only the class (target) variable.

#### 1.3.2 Content-based Recommender Systems

Use descriptive attributes of items to make recommendations.

Ratings and the users' buying behavior are combined with content information avaiable on the items (e.g., for a movie, it could be its description).

Here, the descriptions of the items are labeled with ratings and used as training data to create a *user-specific* classification or regression model.

**Advantage**: making recommendations for new items, with insufficient ratings data.

**Disadvantages**:
- They might make obvious recommendations, avoiding items with a a set of keywords the user never consumed (which means the recommndations might lack diversity).
- They are not effective in providing recommendations for new *users*, since the training models require to leverage said user's past ratings.

#### 1.3.3 Knowledge-based Recommender Systems

Particularly useful when items are not consumed or purchased very often, thus sufficient ratings may not be available.

Ratings are not used for recommendations, but rather the similarity between customer requirements and item descriptions.

Facilitated by the use of *knowledge bases*, with data about rules and similarity functions to use during retrieval.

Provide user with more control over the recommendation process, due to the explicit specification of requirements (in contrast with collaborative filtering and content-based systems, which basically rely on the users' past actions).

**Types of interface (and corresponding knowledge)**:

1. <u>Constraint-based recommender systems</u>: user typically specify requirements or constraints (e.g., lower or upper limits) on items' attributes. Domain-specific rules are used to match the user requirements to item attributes. 
2. <u>Case-based recommender systems</u>: users specify targets or anchor points. Similarity metrics are defined on the item attributes to retrieve similar items to these cases.

**Methods of interactivity**:
1. <u>Conversational systems</u>: user preferences are determined iteratively, in a feedback loop.
2. <u>Search-based systems</u>: user preferences are defined by using a preset sequence of questions.
3. <u>Navigation-based systems</u>: the user specifies a number of change requests to the item being currently recommended, until they arrive at a desirable item.

**Utility-based Recommender Systems**:

A utility function is defined on the item features to compute the probability of a user liking it.
- Can be viewed as a special case of knowledge-based recommender systems, in which the values of the utility function are known *a priori*.

#### 1.3.4 Demographic Recommender Systems

Demographic information about the user is used to model ratings or buying propensities.

*Context-sensitive recommender systems*: demographic information is combined with additional context to guide recommendation.

Do not usually provide the best results in and of themselves, but can increase the power of other recommender systems as a part of hybrid or ensemble models.

#### 1.3.5 Hybrid and Ensemble-Based Recommender Systems

Particularly useful when there is a variety of inputs available.

Closely related to the field of [ensemble analysis](https://en.wikipedia.org/wiki/Ensemble_learning).

#### 1.3.6 Evaluation of Recommender Systems

Many of the models used for evaluation of classifiers can be used for evaluating recommender systems, but with some adjustments.

### 1.4 Domain-specific Challenges in Recommender Systems

#### 1.4.1 Context-based Recommender Systems

Take various types of contextual information into account when making recommendations, including time, location, and social data.

It has been generally observed that using such contextual information can improve the effectiveness of recommendation.

#### 1.4.2 Time-sensitive Recommender Systems

**Temporal aspects in recommender systems**:

1. The rating of an item might evolve over time, following users' interests, likes, dislikes, and fashions.
    - Can be done by incorporating an explicit temporal parameter in a collaborative filtering system.
2. The rating of an item might change according with the time of the day, day of the week, month, or season.
    - Can be viewed as a special case of context-based recommender systems.

Temporal recommender systems usually worsen the rating matrix's sparsity problem.
- It is important to have large data sets in these settings. 

#### 1.4.3 Location-based Recommender Systems

**Spatial locality common to recommender systems**:

1. User-specific locality (or *preference* locality): the user's geographical location influences their preferences.
    - Algorithms are similar to context-sensitive systems.
2. Item-specific locality (or *travel* locality): the item's geographical location influences its relevance to the user.
    - Algorithms usually designed as *ad hoc* heuristics.

#### 1.4.4 Social Recommender Systems

**Structural Recommendation of Nodes and Links**:

Problem of node recommendation is closely related to that of Web search:
- Both require ranking algorithms, which are also referred to as personalized [PageRank](https://en.wikipedia.org/wiki/PageRank) algorithms.
- *Collective classification*: when examples of nodes of interest are available and are used as training data to determine other possible nodes of interest.
- Link recommendation or link prediction problem is also closely related.

**Product or Content Recommendations with Social Influence**:

*Viral marketing*: recommendation of products and content based on network connections and other social cues.
- To achieve the goal it is important to identify influential entities in the network: *influence analysis*.

**Trustworthy Recommender Systems**:

There are websites that allow users to express their trust or distrust in one another.
- Research has shown that incorporating trust information leads to better recommendations.

**Leveraging Social Tagging Feedback for Recommendations**:

*Tags*: metadata users utilize to add short informative keywords to a content.
- Tags are useful content for recommendations.
- Context-sensitive recommendation can directly incorporate such feedback.

### 1.5 Advanced Topics and Applications

#### 1.5.1 The Cold-Start Problem in Recommender Systems

**Cold-start problem**: number of initially available ratings is small.
- It is difficult to apply collaborative filtering.
- Content-based and knowledge-based methods are more robust than collaborative filtering, but the information theyr require might not also be available.

#### 1.5.2 Attack-Resistant Recommender Systems

Sellers of products and services have significant economic incentives to manipulate the output of recommender systems (e.g., inflating ratings).
- We need methods to have robust recommendations in the presence of such attacks.

#### 1.5.3 Group Recommender Systems

*Group recommender systems*: tailored to make recommendations to a group of user, rather than a single one.
- Consensus has evolved such that taking interactions between users into account, in some settings, might yield better results than making individual recommendations.
- This happens because users might impact each others' tastes and preferences.

#### 1.5.4 Multi-Criteria Recommender Systems

In multi-criteria systems, the user might rate items on different dimensions.
- For instance, a movie can be rated based on the plot, music, special effects etc.
- Techniques involve modeling the user's utility for a certain item as a vector of ratings corresponding to the criteria.

#### 1.5.5 Active Learning in Recommender Systems

To overcome the sparsity of the ratings matrix, some systems have mechanisms to encourage users to provide ratings to populate the system.

#### 1.5.6 Privacy in Recommender Systems

Privacy concerns might impede the release of data that is necessary for advancing recommendation algorithms.

#### 1.5.7 Application Domains

Some domains in which recommender systems are applied require specialized methods.
- For instance, recommender systems assume the existence of a strong user-identification mechanism, which, say, in Web settings, might ont be available.

## Chapter 2: Neighborhood-Based Collaborative Filtering

### 2.1 Introduction

Neighborhood-based collaborative filtering is also known as memory-based algorithms.

**Types**:
- *User-based collaborative filtering*: ratings provided by similar users to a target user $A$ are used to make recommendations for $A$.
- *Item-based collaborative filtering*: the rating of a particular user $A$ for an item $B$ is computed from the weighted average rating of a set $S$ of items most similar to $B$.

Let the *user-item matrix* be an incomplete $m \times n$ matrix $R = [r_{uj}]$, containing $m$ users and $n$ items.

Neighborhood-based collaborative filtering (as all collaborative filtering algorithms) can be formulated in two ways:
1. *Predicting the rating value of a user-item combination*: i.e., predicting $r_{uj}$.
2. *Determining the top $k$ items or top $k$ users*: when it is more relevant to learn the most relevant items for an user, or the top $k$ users for which an particular item might be relevant.

### 2.2 Key Properties of Ratings Matrices

Ratings matrix: $m \times n$ matrix $R = [r_{uj}]$
- *Training data*: specified entries of matrix $R$;
- *Test data*: unspecified entries.

**Ratings definitions**:
1. *Continuos ratings*: specified on a continuous scale; the drawback is that the user has to think of a real value from an infinity of possibilities.
2. *Interval-based ratings*: drawn most commonly from a 5-point or 7-point scale; assumes numerical values explicitly define distances between ratings; ratings are usually equidistant.
3. *Ordinal ratings*: similar to interval-based ones, except that ordered *categorical* values are used; does not assume the differences between adjacent pairs of ratings are the same; generally, the number of positive and negative ratings is balanced, to avoid bias.
4. *Binary ratings*: only two options present, corresponding to positive and negative feedback; can be viewed as a special case of interval-based or ordered ratings.
5. *Unary ratings*: allow user to specify positive preference for items, without a mechanism for negative preference; more often derived from users' actions, such as clicking the "like" button or purchasing an item.
    - Derivation: implicit feedback, see also [Positive Unlabeled Learning](https://www.geeksforgeeks.org/machine-learning/why-positive-unlabeled-learning/).

**Long-tail property**:
- Only a small fraction of items are rated frequently (*popular* items); vast majority are rated rarely. Thus, underlying ratings follow a highly skewed distribution.
- Implications:
    1. Commonly, high-frequency items are competitive with little profit margin, while lower frequency ones are more profitable. In these cases, it is more advantageous to recommend lower frequency items.
    2. Due to the rarity of ratings for long tail items, it is more difficult to provide robust predictions for them. This might affect the recommendations' *diversity*.
    3. Frequently rated items are fewer in number. For algorithms such as neighborhood-based collaborative filtering, those few frequently-rated observations will be the basis for predictions, even though they might not be representative of the low-frequency items.

<p align="center">
<img src="./img/ratings-long-tail.png" width=500>
</p>

### 2.3 Predicting Ratings with Neighborhood-Based Methods

**Basic principles in neighborhood-based models**:
1. User-based models: similar users have similar ratings on the same item.
2. Item-based models: similar items are rated in a similar way by the same user.

#### 2.3.1 User-Based Neighborhood Models

To determine the neighborhood of target user $i$, we compute their similarity to all other users.

Let $R = [r_{uj}]$ be the $m \times n$ ratings matrix, with $m$ users and $n$ items. Let $I_u$ be the set of item indices for which user (row) $u$ specified ratings.
- Therefore, the set of items rated by both users $u$ and $v$ is given by $I_u \cap I_v$. These are the mutually observed ratings, used to compute the similarity between $u$ and $v$ $\text{Sim}(u,v)$. 

**Pearson correlation coefficient**: one measure that captures the similarity $\text{Sim}(u,v)$. (More at [Pearson Correlation Coefficient](https://en.wikipedia.org/wiki/Pearson_correlation_coefficient).)

First step: mean rating $\mu_{u}$ for each user $u$. 

$$
\mu_{u} = \displaystyle\frac{\sum_{k \in I_u} r_{uk}}{|I_u|} \quad \forall u \in \{1, ..., m\}
$$

Coefficient between rows (users) $u$ and $v$.

$$
\text{Sim}(u,v) = \text{Pearson}(u,v) = \displaystyle\frac
{\sum_{k \in I_u \cap I_v} (r_{uk} - \mu_{u})\cdot(r_{vk} - \mu_v)}
{\sqrt{\sum_{k \in I_u \cap I_v} (r_{uk} - \mu_u)^2} \cdot \sqrt{\sum_{k \in I_u \cap I_v} (r_{vk} - \mu_v)^2}}
$$

> "The Pearson coefficient is computed between the target user and all the other users. One way of defining the peer group of the target user would be to use the set of $k$ users with the highest Pearson coefficient with the target. However, since the number of observed ratings in the top $k$ peer group of a target user may vary significantly with the item at hand, the closest $k$ users are found for the target user separately for each predicted item, such that each of these k users have specified ratings for that item. The weighted average of these ratings can be returned as the predicted rating for that item. Here, each rating is weighted with the Pearson correlation coefficient of its owner to the target user." (p. 35)

Main problem with this approach: different rating scales.
- Raw ratings need to be mean-centered in a row-wise way before the neighborhood's weighted average is determined.
- The mean-centered rating $s_{uj}$ of a user $u$ for item $j$ is computed by subtracting the mean rating $\mu_{u}$ from the raw rating $r_{uj}$:

$$
s_{uj} = r_{uj} - \mu_{u}
$$

Raw rating prediction $\hat{r}_{uj}$ of target user $u$ for item $j$:

$$
\hat{r}_{uj} = \mu_u + \displaystyle\frac{\sum_{v \in P_u(j)} \text{Sim}(u,v) \cdot s_{vj}}{\sum_{v \in P_u(j)} |\text{Sim}(u,v)|} = \mu_u + \displaystyle\frac{\sum_{v \in P_u(j)} \text{Sim}(u,v) \cdot (r_{uj} - \mu_{u})}{\sum_{v \in P_u(j)} |\text{Sim}(u,v)|}
$$

where $P_u(j)$ is the set of $k$ closest users to target user $u$ who have specified ratings for item $j$.

**Similarity Function Variants**:

<u>Raw Cosine similarity</u> (normalized only by mutually specified items):

$$
\text{RawCosine}(u,v) = \displaystyle\frac{\sum_{k \in I_u \cap I_v} r_{uk} \cdot r_{vk}}{\sqrt{\sum_{k \in I_u \cap I_v} r_{uk}^2}\cdot \sqrt{\sum_{k \in I_u \cap I_v} r_{vk}^2}}
$$

<u>Raw Cosine similarity</u> (normalized by *all* specified items):

$$
\text{RawCosine}(u,v) = \displaystyle\frac{\sum_{k \in I_u \cap I_v} r_{uk} \cdot r_{vk}}{\sqrt{\sum_{k \in I_u} r_{uk}^2}\cdot \sqrt{\sum_{k \in I_v} r_{vk}^2}}
$$

> "In general, the Pearson correlation coefficient is preferable to the raw cosine because of the *bias adjustment* effect of mean-centering. The adjustment accounts for the fact that different users exhibit different levels of generosity in their global rating patterns." (p.37)

<u>Discounted Similarity</u>: if the number of common ratings $|I_u \cap I_v|$ is too small, we reduce the similarity function with a discount factor, so that we de-emphasize the importance of that user pair.

$$
\text{DiscountedSim}(u,v) = \text{Sim}(u,v) \cdot \displaystyle\frac{\min\{ |I_u \cap I_v|, \beta\}}{\beta}
$$

where $\beta$ is a threshold for the number of common ratings and $\displaystyle\frac{\min\{ |I_u \cap I_v|, \beta\}}{\beta} \in [0,1]$ is the discount factor.

**Variants of the Prediction Function**: instead of mean-centering the raw rating $r_{uj}$ to the centered $s_{uj}$, one might use the $Z$ score $z_{uj}$ dividing $s_{uj}$ by the standard deviation $\sigma_u$ of the observed ratings of user $u$.

$$
\sigma_u = \sqrt{\displaystyle\frac{\sum_{j \in I_u} (r_{uj} - \mu_u)^2}{|I_u| - 1}} \quad \forall u \in \{1, ..., m\}
$$

<u>Standardized rating</u>:

$$
z_{uj} = \displaystyle\frac{r_{uj} - \mu_u}{\sigma_u} = \displaystyle\frac{s_{uj}}{\sigma_u}
$$

<u>Predicted rating</u>:

$$
\hat{r}_{uj} = \mu_u + \sigma_u \displaystyle\frac{\sum_{v \in P_u(j)} \text{Sim}(u,v) \cdot z_{vj}}{\sum_{v \in P_u(j)} |\text{Sim}(u,v)|}
$$

where $P_u(j)$ is the set of top $k$ similar users ot user $u$ for which ratings for item $j$ have been observed.

> "Note that the weighted average needs to be *multiplied* with $\sigma_u$ in this case. In general, if a function $g(\cdot)$ is applied during ratings normalization, then its inverse needs to be applied during the final prediction process." (p. 38)

<u>Amplifying the similarity</u>:

$$
\text{Sim}(u,v) = \text{Pearson}(u,v)^\alpha
$$

Choosing $\alpha > 1$, we amplify the importance of the similarity.

**Impact of the Long Tail**:

<u>Inverse User Frequency</u>: analogous to the concept of [Inverse Document Frequency](https://en.wikipedia.org/wiki/Tf%E2%80%93idf) in Information Retrieval.

$$
w_j = \log \bigg(\displaystyle\frac{m}{m_j}\bigg) \quad \forall j \in {1, ...,m}
$$

where $m_j$ is the number of ratings for item $j$ and $m$ the total number of users.
Then, each item $j$ is weighted by $w_j$ during both the similarity computation and recommendation.

<u>Pearson coefficient</u>:

$$
\text{Pearson}(u,v) = \displaystyle\frac{\sum_{k \in I_u \cap I_v} w_k \cdot (r_{uk} - \mu_u) \cdot (r_{vk} - \mu_v)}{\sqrt{\sum_{k \in I_u \cap I_v} w_k \cdot (r_{uk} - \mu_u)^2} \cdot \sqrt{\sum_{k \in I_u \cap I_v} w_k \cdot (r_{uk} - \mu_u)^2}}
$$

#### 2.3.2 Item-Based Neighborhood Models

The idea is to use the user's own ratings for other items to predict the rating for an unspecified / target item.

Similarities need to be computed between items (or columns in the ratings matrix).
- Before computing the similarities between columns, each row is centered to a mean of zero.
- The average rating of each item in the matrix is subtracted from each rating, to have a mean-centered matrix.

<u>Adjusted cosine similarity</u>: it is adjusted because ratings are mean-centered before computation.

$$
\text{AdjustedCosine}(u,j) = \displaystyle\frac{\sum_{u \in U_i \cap U_j} s_{ui} \cdot s_{uj}}{\sqrt{\sum_{u \in U_i \cap U_j} s_{ui}^2} \cdot \sqrt{\sum_{u \in U_i \cap U_j} s_{uj}^2}}
$$

where $U_i$ is the set of indices of users who have specified ratings for item $i$ and $s_{uj}$ is the mean-centered ratings by user $u$ for item $j$.

*Problem*: determine the rating for an item $t$.
1. Determine the top $k$ most similar items to $t$: adjusted cosine similarity.
2. Let $Q_t (u)$ denote the top $k$ items most similar to $t$ for which user $u$ has specified a rating.
3. The *weighted* average of those raw ratings is the predicted value: the weight of item $j$ is equal to the similarity between item $j$ and target item $t$, i.e., $w_j = \text{AdjustedCosine}(j,t)$.

<u>Predicted rating of user $u$ for item $t$</u>:

$$
\hat{r}_{ut} = \displaystyle\frac{\sum_{j \in Q_t(u)} \text{AdjustedCosine}(j,t) \cdot r_{uj}}{\sum_{j \in Q_t(u)} |\text{AdjustedCosine}(j,t)|}
$$

#### 2.3.3 Efficient Implementation and Computational Complexity

Neighborhood-based methods are always split into an *offline* phase and an *online* phase.
- Offline phase: computing user-user and item-item similarities and peer groups (for users and items).
- Online phase: similarity values and peer groups are leveraged to make predictions.

Let $n^\prime \ll n$ be the maximum number of specified ratings by a user and $m^\prime \ll m$ the maximum number of specified ratings of an item.
- $n^\prime$ is maximum running time for computing similarity between users. $m^\prime$ is the mximum running time for computing similarity between items.
- For user-based models, determining the peer group of a user requires $\mathcal O(m \cdot n^\prime)$ time. Thus, offline running time to compute peer groups for all users is $\mathcal O(m^2 \cdot n^\prime)$.
- For item-based models, the corresponding offline running time is $\mathcal O(n^2 \cdot m^\prime)$.

The space requirements of user-based models is typically $\mathcal O (m^2)$ and for item-based models is $\mathcal O (n^2)$.
- Since often $ m > n $, user-based methods usually require more space than item-based ones.

Online computation of predicted ratings requires $\mathcal O (k)$ time for both methods, where $k$ is the size of the neighborhood used for computing.
- Computing predictions over all items to rank them for a target user requires $\mathcal O (k \cdot n)$ time for both methods.
- Computing predictions over all users to determine the top ones to be targeted for a specific item requires $\mathcal O (k \cdot m)$ for both methods. 

#### 2.3.4 Comparing User-Based and Item-Based Methods

Item-based methods usually provide more accurate recommendations than user-based ones, since a user's own ratings are being used to recommend another item.
- On the other hand, the relative accuracy also depends on the data set at hand.

Item-based methods are more robust to [shilling attacks](https://dl.acm.org/doi/10.1007/s10462-012-9364-9) than user-based ones.
- On the other hand, the differences that enable such relative robustness also lead to less diversity (and less serendipity) in the results of item-based models.

Item-based can offer clear explanation for recommendation, e.g., Netflix's "because you watched 'Secrets of the Wings'".
- Such explanations ca be obtained using the item neighborhood.
- User-based methods can provide a different, less clear type of explanation, such as a histogram with ratings by the user's neighborhood, but with limited information, due to privacy concerns.

Item-based methods are more stable in view of changes in the ratings.
- Since the number of users tend to be mich larger than that of items, two users might have a small number of mutually rated items, but two items are more likely to have a large number of users who rated both. That said, the addition of new ratings, in user-based models, can drastically change the similarity values.
- New users are more likely to be added and new items. Thus, the computation of item neighborhood can be done only occasionally.

#### 2.3.5 Strenghts and Weaknesses of Neighborhood-Based Methods

Neighborhood-based methods are simple, intuitive, interpretable and easy to implement and debug.

On the other hand, the offline phase can be impractical in large-scale settings and the methods have limited coverage due to sparsity.

#### 2.3.6 A Unified View of User-Based and Item-Based Methods

Is it possible to unify user-based and item-based methods, so that we can determine the most similar *entries*, rather than computing similarity between rows or columns, exclusively?
- Once rows have been mean-centered, the methods are almost identical.
- If rows are mean-centered, the Pearson correlation coefficient is identical to cosine coefficient.

**Unified way**: predict entry $r_{uj}$ in the ratings matrix $R$:
1. For a target entry $(u,j)$ determine the most similar rows/columns of the ratings matrix using cosine coefficient between rows/columns. For user-based methods rows are used, while for item-based methods, we use columns.
2. Predict the target entry $(u,j)$ using a weighted combination of the ratings in the most similar rows/columns determined in the previous step.

**Generalized way**: combining similarity between rows and between columns:
1. For a target entry $(u,j)$ determine the most similar *entries* of the ratings matrix using a combination function of the similarity between rows and columns. E.g., sum of cosine similarity between rows and columns.
2. Predict the target entry $(u,j)$ using a weighted combination of the ratings in the most similar *entries* determined in the first step (the weights are based on the similarities computed there).

### 2.4 Clustering and Neighborhood-Based Methods

With a very large number of users and items, neighborhood-based methods can quickly become very expensive computationally.
- E.g., for $m = 10^8$ users and $n^\prime = 100$ items, the running time for a user-based method is $\mathcal(m^2 \cdot n^\prime) = \mathcal(10^{18})$.

Main idea of clustering-based methods is to replace the offline nearest-neighbor computation phase with an offline clustering phase.
- Nearest-neighbor computation creates a large number of peer groups *centered at each possible target user*; clustering creates a smaller number of peer groups without necessarily being centered at a target.
- Clustering is much more efficient than the $\mathcal O (m^2 \cdot n^\prime)$ timefor all peer groups.
- The top $k$ closest peers are only computed inside the same cluster, what also improves performance.
- Clustering granularity regulates the trade-off between accuracy and efficiency: more fine-grained clusters are more efficient but less accurate.

Challenge: ratings matrices are incomplete, what requires adaptations on clustering methods.
- [$k$ means](https://en.wikipedia.org/wiki/K-means_clustering), for instance, can be easily adapted to incomplete data: use only the observed values to compute the means, distances are computed using only the subset of dimensions specified for both the data points and cluster representatives (then distances are divided by such number of dimensions).
- The approach would be similar for item-based methods, it would only be necessary to cluster columns rather than rows.

### 2.5 Dimensionality Reduction and Neighborhood Methods

**Latent Factor Models**: Dimensionality reduction can provide a dense lower-dimensional representation of sparse ratings matrices in terms of latent factors.

Ways in which latent factor models can be used in recommender systems:
1. Creating a reduced representation of data based on *either* row-wise or column-wise latent factors (i.e., compressing either the item or the user dimensionality). This alleviates the sparsity problem for neighborhood-based models.
2. Determining simultaneously the latent representations of both row and column space. (Not related to neighborhood-based methods.)

**Dimensionality reduction in user-based collaborative filtering**:
- Main idea: transform $m \times n$ ratings matrix $R$ into a lower-dimensional space using [Principal Component Analysis](https://en.wikipedia.org/wiki/Principal_component_analysis).
    - The resulting matrix $R^\prime$ is of size $m \times d$, with $d \ll n$.
    - Each sparse $n$ dimensional vector of ratings corresponding to a user is transformed into a reduced $d$ dimensional space.
    - <u>Each of the $d$ dimensions is fully specified</u>.
- Next, similarities are computed for each target user to each other user using the reduced representation.
    - These similarities are more robust due to the full specification.
    - The similarities are also more efficient due to thw lower dimensionality.
- The low-dimensional representation can be computed using [SVD](https://en.wikipedia.org/wiki/Singular_value_decomposition)-like or PCA-like methods.
- Firstly, we augment $R$, filling its missing entries.
    - We estimate the missing entry with the row mean (i.e., the mean rating by user) or column mean (mean rating by item). The resulting matrix is $R_f$.
    - Next, we compute the $n \times n$ similarity matrix between pairs of items, given by $S = R_f^{T} R_f$ (dot product), which is a [positive semi-definite matrix](https://en.wikipedia.org/wiki/Definite_matrix).
- To determine the dominant basis vectors for SVD, we diagonalize the similarity matrix: $S = P \Delta P^T$.
    - $P$ is a $n \times n$ matrix whose columns contain the [orthonormal](https://en.wikipedia.org/wiki/Orthonormality) [eigenvectors](https://en.wikipedia.org/wiki/Eigenvalues_and_eigenvectors) of $S$.
    - $\Delta$ is a diagonal matrix containing the non-negative eigenvalues of $S$.
- Let $P_d$ be the $n \times d$ matrix with only the columns of $P$ corresponding to the largest $d$ eigenvectors.
    - Then, the lower-dimensional representation of $R_f$ is given by the product $R_f P_d$.
    - The dimensions of the reduced representation are $m \times d$, since $R_f$ is of size $m \times n$ and $P_d$, $n \times d$.
    - Each user is then represented in a $d$ dimensional space.
- The reduced representation is used to determine the peer group of each user.
    - Next, the rating prediction is performed.
- The same approach can be used for item-based collaborative filtering by applying the dimensionality reduction to the transpose of $R_f$.

#### 2.5.1 Handling Problems with Bias

Filling the incomplete matrix $R$ with the average values along rows or columns to obtain $R_f$ might introduce [*bias*](https://en.wikipedia.org/wiki/Bias_(statistics)).
- The greater the proportion of unspecified entries, the greater the bias of the mean-filling technique.

This kind of bias can be significant in sparse matrices, in which many entries are unspecified.
- Possible solutions: <u>Maximum Likelihood Estimation</u> and <u>Direct Matrix Factorization of Incomplete Data</u>.

**Maximum Likelihood Estimation**:

The maximum likelihood estimate of the covariance between each pair of items is estimated as the covariance between only the specified entries.
- If there are no users in common between a pair of items, covariance is estimated as $0$.
- The reduced $n \times d$ basis matrix $P_d$ is computed by selecting the top $d$ eigenvectors of the resulting covariance matrix.

To reduce the bias even further, it is possible to project the incomplete matrix $R$ (instead of $R_f$) on the reduced matrix $P_d$.
- The idea is to compute the contribution of each observed rating to the projection on each latent vector of $P_d$, then average the contribution over the number of ratings.
    - Let $\bar{e}_i$ be the $i$-th column (eigenvector) of $P_d$ ($e_{ji}$ is the $j$-th entry).
    - Let $r_{uj}$ be the observed rating by user $u$ for item $j$ in $R$.
    - Thus, the contribution of user $u$ to the projection of latent vector $\bar{e}_i$ is $r_{uj} e_{ji}$.
    - If $I_u$ is the set of indices of the specified ratings of user $u$, then the averaged contribution $a_{ui}$ of $u$ on the $i$-th latent vector is $a_{ui} = \displaystyle\frac{\sum_{j \in I_u} r_{uj}e_{ji}}{|I_u|}$.
- The resulting $m \times d$ matrix $A = [a_{ui}]_{m \times d}$ is used as the reduced representation of the underlying ratings matrix.
- We can apply the same approach to the transpose of $R$ to reduce the dimensionality in the user dimension, rather than item's.

**Direct Matrix Factorization of Incomplete Data**:

If the sparsity level of the ratings matrix is high, the previous solution is not completely effective and the covariance estimates will still be unreliable.
- An alternative is to use matrix factorization methods.

For a moment, let us assume $R$ is fully specified.
- We can [factorize](https://en.wikipedia.org/wiki/Singular_value_decomposition) $R$ as $R = Q \Sigma P^T$.
    - $Q$ is an $m \times m$ matrix whose columns are the $m$ orthonormal eigenvectors of $RR^T$.
    - $P$ is an $n \times n$ matrix whose columns contain the $n$ orthonormal eigenvectors of $R^T R$.
    - $\Sigma$ is an $m \times n$ diagonal matrix (only entries of equal indices are non-zero) containing the square-root of the non-zero eigenvalues of $R^R R$ (or equivalently $R R^T$). These values are also referred to as *singular values*.
- We can *approximately* factorize $R$ using *truncated* SVD, where we use only eigenvectors corresponding to $d \leq \min\{m,n\}$ largest singular values: $R \approx Q_d \Sigma_d P_d^{T}$.
    - $Q_d$ is a $m \times d$ matrix containing the $d$ largest eigenvectors of $RR^T$.
    - $P_d$ is a $n \times d$ matrix containing the $d$ largest eigenvectors of $R^T R$.
    - $\Sigma_d$ is a $d \times d$ matrix containing the square-root of the $d$ largest eigenvalues of either $RR^T$ or $R^T R$ along its diagonal.
    - $P_d$ is the reduced basis representation required for dimensionality reduction. $Q_d \Sigma_d$ contains the transformed and reduced $m \times d$ representation of the original ratings matrix in the basis corresponding to $P_d$.
        - This approximation has the lowest [mean squared error](https://en.wikipedia.org/wiki/Mean_squared_error) of all rank $d$ factorizations.
        - The main problem is that this approach requires a fully specified matrix.
        - It can be recast, though, as an optimization problem, in which the square error of the factorization is optimized *only over the observed entries* of the ratings matrix.

### 2.6 A Regression Modeling View of Neighborhood Methods

Both the user-based and the item-based methods we have seen so far predict ratings as *linear functions* of either the ratings of the same item by similar users or of the same user for similar items.
- User-based neighborhood method: the predicted rating is a *weighted* linear combination of other ratings of the same item.
    - $P_u(j)$ iis the set of $k$ nearest users to target user $u$ who have also rated item $j$. 
    - If $P_u(j)$ contained all ratings for item $j$, then the prediction function becomes similar to a linear regression.

$$
\hat{r}_{uj} = \mu_u + \displaystyle\frac{\sum_{v \in P_u(j)} \text{Sim}(u,v) \cdot (r_{vj} - \mu_v)}{\sum_{v \in P_u(j)} |\text{Sim}(u,v)|}
$$

- Item-based neighborhood method:
    - $Q_t(u)$ represents the set of $k$ closest items to target item $t$.

$$
\hat{r}_{ut} = \displaystyle\frac{\sum_{j \in Q_t(u)} \text{AdjustedCosine}(j,t) \cdot r_{uj}}{\sum_{j \in Q_t(u)} |\text{AdjustedCosine}(j,t)|}
$$

**Neighborhood-based models are <u>heuristic</u> variants of linear regressions models**
- Regression coefficients are heuristically set to similarity values for neighboring items/users and $0$ otherwise.
- Can we do better by *learning* the weights with the use of an optimization formulation?
    - Advantages: better mathematical foundations, predicted ratings are more justifiable.

#### 2.6.1 User-Based Nearest Neighhbor Regression

Replacing the normalized similarity coefficient with the unknown parameter $w^{user}_{vu}$:

$$
\hat{r}_{uj} = \mu_u + \sum_{v \in P_u(j)} w^{user}_{vu} \cdot (r_{vj} - \mu_v)
$$

- Similarly to neighborhood models, we can use Pearson correlation coefficient to define $P_u(j)$.
    - $k$ needs to be set at a much larger value in the regression framework.
- $w^{user}_{uv}$ can be different from $w^{user}_{vu}$.
- $w^{user}_{uv}$ is only defined for the $k$ different values of $v$ (user indices) that are closer to target user $u$.

**Using the observed ratings to set up an optimization problem**

Least-squares objective function for user $u$ (aka decomposed problem):

$$
\text{Minimize } J_u = \displaystyle\sum_{j \in I_u} (r_{uj} - \hat{r}_{uj})^2 \\
= \displaystyle\sum_{j \in I_u} \Bigg( r_{uj} - \bigg[ \mu_u + \displaystyle\sum_{v \in P_u(j)} w^{user}_{vu} \cdot (r_{vj} - \mu_v) \bigg] \Bigg)^2
$$

where $I_u$ is the set of items rated by user $u$.

Consolidated optimization problem:

$$
\text{Minimize } \displaystyle\sum_{u=1}^{m} J_u = \displaystyle\sum_{u=1}^{m}\sum_{j \in I_u} \Bigg( r_{uj} - \bigg[ \mu_u + \displaystyle\sum_{v \in P_u(j)} w^{user}_{vu} \cdot (r_{vj} - \mu_v) \bigg] \Bigg)^2
$$

Both the consolidated and the decomposed versions are [least-squares optimization problems](https://vnav.mit.edu/material/17-18-NonLinearLeastSquares-notes.pdf) and can be solved with any off-the-shelf optimization solver.

**Sparsity and Bias Issues**

Due to the sparsity of ratings matrices, the regression coefficients become heavily dependent on the *number* of peer users that have rated item $j$ along with user $u$.
- We change the prediction function so that the regression only predicts a fraction $\displaystyle\frac{|P_u(j)|}{k}$ of the rating for $j$ by $u$.

$$
\hat{r}_{uj} \cdot \displaystyle\frac{|P_u(j)|}{k} = \mu_u + \displaystyle\sum_{v \in P_u(j)} w^{user}_{vu} \cdot (r_{vj} - \mu_v)
$$

- One can also use a heuristic adjustment factor $\sqrt{\displaystyle\frac{|P_u(j)|}{k}}$, often simplified to $\sqrt{|P_u(j)|}$.
- Another enhancement is replacing the constant $\mu_v$ with a bias *variable* $b_u$, learned on optimization.
    - The model is no longer linear due to the multiplicative term $w^{user}_{vu} \cdot b^{user}_v$.

$$
\hat{r}_{uj} = b^{user}_u + \displaystyle\frac{\displaystyle\sum_{v \in P_u(j)} w^{user}_{vu} \cdot (r_{vj} - b^{user}_{v})}{\sqrt{|P_u(j)|}}
$$

- We can also incorporate an *item* bias:

$$
\hat{r}_{uj} = b^{user}_u + b^{item}_j + \displaystyle\frac{\displaystyle\sum_{v \in P_u(j)} w^{user}_{vu} \cdot (r_{vj} - b^{user}_v + b^{item}_j)}{\sqrt{|P_u(j)|}}
$$

- It is recommended to center the entire ratings matrix around its global mean.
- The main problem with this model is computational: one must pre-compute all user-user relations, which is computationally expensive and requires $\mathcal O (m^2)$ space.

#### 2.6.2 Item-Based Nearest Neighbor Regression

Replacing the (normalized) similarity coefficient $\text{AdjustedCosine}(j,t)$ with the unknown parameter $w^{item}_{jt}$:

$$
\hat{r}_{ut} = \displaystyle\sum_{j \in Q_t(u)} w^{item}_{jt} \cdot r_{uj}
$$

where $Q_t(u)$ is the subset of $k$ nearest neighbors of item $t$ for which $u$ has provided ratings - and can be determined using adjusted cosine.

We can use the known ratings in the matrix t set up an optimization problem over unknown $w^{item}_{jt}$ to minimize overall error.

Least-squares objective function for item $t$ (decomposed):

$$
\text{Minimize } J_t = \displaystyle\sum_{u \in U_t} (r_{ut} - \hat{r}_{ut})^2 \\
= \displaystyle\sum_{u \in U_t} (r_{ut} - \displaystyle\sum_{j \in Q_t(u)} w^{item}_{jt} \cdot r_{uj})^2
$$

where $U_t$ is the set of users that have rated item $t$.

Consolidated optimization problem:

$$
\text{Minimize } \sum_{t=1}^n \sum_{u \in U_t} (r_{ut} - \displaystyle\sum_{j \in Q_t(u)} w^{item}_{jt} \cdot r_{uj})^2
$$

This is a least squares regression problem that cna be solved with any off-the-shelf solver.

Here too adjustment factors and bias variables can be incorporated to improve performance:

$$
\hat{r}_{ut} = b^{user}_u + b^{item}_t + \displaystyle\frac{\displaystyle\sum_{j \in Q_t(u)} w^{item}_{jt} \cdot (r_{uj} - b^{user}_u + b^{item}_j)}{\sqrt{|Q_t(u)|}}
$$

Consolidating $b^{user}_u + b^{item}_j$ into a *constant* term $B_{uj}$:

$$
\hat{r}_{ut} = b^{user}_u + b^{item}_t + \displaystyle\frac{\displaystyle\sum_{j \in Q_t(u)} w^{item}_{jt} \cdot (r_{uj} - B_{uj})}{\sqrt{|Q_t(u)|}}
$$

#### 2.6.3 Combining User-Based and Item-Based Methods

Combining user-based and item-based models in a unified regression framework:

$$
\hat{r}_{uj} = b^{user}_u + b^{item}_j + \displaystyle\frac{\displaystyle\sum_{v \in P_u(j)} w^{user}_{vu} \cdot (r_{vj} - B_{vj})}{\sqrt{|P_u(j)|}} + \displaystyle\frac{\displaystyle\sum_{j \in Q_t(u)} w^{item}_{jt} \cdot (r_{uj} - B_{uj})}{\sqrt{|Q_t(u)|}}
$$

- It is assumed the ratings matrix is centered around its global mean.
- It is no longer possible to decompose the optimization problem into independent subproblems.

#### 2.6.4 Joint Interpolation with Similarity Weighting

**Idea**:
1. predict each rating of target user $u$ with the user-based model (see [section 2.6.1](#261-user-based-nearest-neighhbor-regression)).
2. Instead of comparing it with the observed rating of the *same* item, compare it with the observed ratings of *other* items of that user.

Let $S$ be the set of all *observed* pairs of user-item combinations: $S = \{ (u,t): r_{u,t} \text{ is observed}\}$

Set up an objective function that is penalized when the predicted rating $\hat{r}_{uj}$ of an item $j$ is far away from the observed rating of a similar item $s$ by the same target user $u$:

$$
\text{Minimize } \displaystyle\sum_{s:(u,s) \in S} \displaystyle\sum_{j: j\neq s} \text{AdjustedCosine}(j,s) \cdot (r_{us} - \hat{r}_{uj})^2 \\
= \displaystyle\sum_{s:(u,s) \in S} \displaystyle\sum_{j: j\neq s} \text{AdjustedCosine}(j,s) \cdot \Bigg(r_{us} - \bigg[ \mu_u + \displaystyle\sum_{v \in P_u(j)} w^{user}_{vu} \cdot (r_{vj} - \mu_v) \bigg] \Bigg)^2
$$

where $P_u(j)$ is the set of $k$ closest users to target user $u$ that have also rated $j$.

- Item-item similarities are being used as multiplicative factors, to force predicted ratings to be more similar to observed ratings of similar items.
- User-user similarities are being used for predicting the ratings by restricting the relevant regression coefficients to the relevant peer group $P_u(j)$.
- This model can be solved with any off-the-shelf least-squares solver.

#### 2.6.5 Sparse Linear Models (SLIM)

**Sparse linear models**: based on item-item regression; encourage sparsity in regressions coefficients using regularization methods.
- These methods work on non-negative ratings matrices (therefore, it is not assumed to be mean-centered). Thus, it is more appropriate to deal with implicit feedback.
- These methods do not restrict regression coefficients to only the neighborhood of target item $t$.

**Prediction function**:

$$
\hat{r}_{ut} = \displaystyle\sum_{j=1}^{n} w^{item}_{jt} \cdot r_{uj} \quad \forall u \in \{1, ..., m\}, \forall t \in {1, ..., n}
$$

- Exclude the target item $t$ from the [RHS](https://en.wikipedia.org/wiki/Sides_of_an_equation) to avoid overfitting.
    - Contrain $w^{item}_{tt}$.

Let $\hat{R} = [\hat{r}_{uj}]$ be the predicted ratings matrix and $W^{item} = [w^{item}_{jt}]$ be the item-item regression matrix (whose diagonal elements are all zero, $\text{Diag}(W^{item}) =0$).

**Matrix-based prediction function**:

$$
\hat{R} = R W^{item}
$$

Thus, the main goal is to minimize the norm $||R - RW^{item}||^2$ with some regularization terms.

$$
\text{Minimize } J^{s}_t = \displaystyle\sum_{u=1}^{m} (r_{ut} - \hat{r}_{ut})^2 + \lambda \cdot\displaystyle\sum_{j=1}^{n} (w^{item}_{jt})^2 + \lambda_1 \cdot \displaystyle\sum_{j=1}^{n} |w^{item}_{jt}| \\
= \displaystyle\sum_{u=1}^{m} (r_{ut} - \sum_{j=1}^{n} w^{item}_{jt} \cdot r_{uj})^2 + \lambda \cdot\displaystyle\sum_{j=1}^{n} (w^{item}_{jt})^2 + \lambda_1 \cdot \displaystyle\sum_{j=1}^{n} |w^{item}_{jt}|
$$

subject to

$$
w^{item}_{jt} \geq 0, \quad \forall j \in \{1, ..., n\}, \quad
w^{item}_{tt} = 0
$$

The last two terms in the objective function are related to the [elastic net regularizer](https://en.wikipedia.org/wiki/Elastic_net_regularization).
- $L_1$ regularization component leads to sparse solutions for weights $w_{jt}$, what in turn ensures each predicted rating is expressed as an interpretable linear combination of the ratings of a small number of related items.
- Since the weights are non-negative, the corresponding items are positively related in a very interpretable way.
- The optimization problem is solved using [coordinate descent method](https://en.wikipedia.org/wiki/Coordinate_descent), even though any off-the-self solver can do it.

**Differences between SLIM and and linear regression model**:

1. Regression models restricts non-zero coefficients for each target to at most $k$ neighbors; SLIM can have as many as $|U_t|$ non-zero coefficients.
2. SLIM is primarily designed for implicit feedback datasets (or ratings which arbitrary values to reprensent only positive preferences).
3. In linear regression models there is no non-negativiy constraint.
4. Although SLIM proposes a prediction model for ratings, it is more frequently used for *ranking* the items according to their predicted rating value.
5. SLIM does not explicitly adjust for varying number of specified ratings with heuristic adjustment factors.

### 2.7 Graph Models for Neighborhood-Based Methods

#### 2.7.1 User-Item Graphs

User-item graph: undirected, bipartite graph $G = (N_u \cup N_i, A)$.
- $N_u$ is the set of nodes representing users.
- $N_i$ is the set of nodes representing items.
- All edges exist only between users and items.
- An undirected edge exists in $A$ between user $i$ and item $j$ iff $u$ has rated $j$. Thus, the number of edges is equal to the number of observed ratings.

<p align="center">
<img src="./img/user-item-graph.png" width=500>
</p>

<u>Main advantage</u>: two users do not need to have rated many of the same items to be considered neighbors, as long as many short paths exist between the two users.
- This definition allows the construction of neighborhoods with the notion of [indirect connectivity](https://olizardo.github.io/networks-textbook/lesson-graphs-paths.html).
    - Common methods: [random walk measures](https://en.wikipedia.org/wiki/Random_walk_closeness_centrality), [Katz measure](https://en.wikipedia.org/wiki/Katz_centrality).

**Defining Neighborhoods with Random Walks**

*Neighborhood of a user*: the set of users encountered frequently in random walks starting from the target user.
- Common methods: [PageRank](https://en.wikipedia.org/wiki/PageRank), [SimRank](https://en.wikipedia.org/wiki/SimRank).
- This approach is more effective for sparse matrices because it does not require two users to be *directly* connected (as for Pearson correlation coefficient) to consider them neighbors.

**Defining Neighborhoods with the Katz measure**

<u>Katz measure</u>: let $n^{(t)}_{ij}$ be the number of walks of length $t$ between nodes $i$ and $j$. Then, for a user-defined parameter $\beta < 1$, the Katz measure between nodes $i$ and $j$ is:

$$
\text{Katz}(i,j) = \displaystyle\sum_{t=1}^{\infty} \beta^t \cdot n^{(t)}_{ij}
$$

- $\beta$ is a discount factor that de-emphasizes walks of longer lengths.
- For small enough $\beta$ values, the infinite summation will converge.

Let $K$ be the $m \times m$ matrix of Katz coefficients between pairs of users. If $A$ is the symmetric adjacency matrix of an undirected network, then the pairwise Katz coefficient matrix can be computed as:

$$
K = \displaystyle\sum_{i=1}^{\infty} (\beta A)^i = (I - \beta A)^{-1} - I
$$

- $\beta$ should always be smaller than the inverse of the largest eigenvalue of $A$ to ensure the infinite summation converges.
- The Katz measure is closely rated to [diffusion kernels in graphs](https://people.cs.uchicago.edu/~risi/papers/diffusion-kernels.pdf).

The neighborhood is constructed with the top $k$ nodes with the largest Katz measures to the target node.

A weighted version of the measure can be obtained by replacing $A$ with the weight matrix of the graph.
- This can be useful when one wishes to weight edges in the user-item graph with the corresponding rating.

#### 2.7.2 User-User Graphs

User-user connectivity is defined by an even number of hops in the user-item graph.
- The edges in user-user graphs are more informative than in user-item graphs.

Each node $u$ corresponds to one of the users in the $m \times n$ user-item matrix.
- $I_u$ is the set of items rated by user $u$; $I_v$ is the set of items rated by user $v$.
- Edges are defined by horting: an asymetric relationship between users based on their having rated similar items.

<u>Horting</u>: a user $u$ is said to *hort* over user $v$ at level $(F,G)$ if either of the following are true:

$$
|I_u \cap I_v| \geq F \\
|I_u \cap I_v| / |I_u| \geq G
$$

 where $F$ and $G$ are algorithm parameters.

 <u>Predictability</u>: The user $v$ predicts user $u$, if $u$ horts $v$ and there exists a linear transformation function $f(\cdot)$ such that the following is true:

$$
\displaystyle\frac{\displaystyle\sum_{k \in I_u \cap I_v} |r_{uk} - f(r_{uk})|}{|I_u \cap I_v|} \leq U
$$

where $U$ is an algorithm parameter.
- The LHS term is the *Manhattan segmental distance*, a distance measure between the ratings of user $u$ and the transformed ratings of user $v$, a variant of the [Manhattan distance](https://en.wikipedia.org/wiki/Taxicab_geometry) on their common specified ratings.

<u>User-user predictability graph</u>: A directed graph $G$is defined, in which an edge exists from $u$ to $v$ if $v$ predicts $u$.
- Each edge corresponds to a linear transformation that defines a prediction: the rating at the head of the edge can be used to predict the rating at the tail.
- It is assumed that the linear transformations can be applied [transitively](https://en.wikipedia.org/wiki/Transitive_relation) over a directed path.
- Thus, the rating of a target user $u$ for an item $k$ is computed by determining all the directed shortest paths from user $u$ to all other users who have rated $k$.

<u>Rating prediction</u>: Consider a path of length $r$ from user $u$ to a user $v$ who has rated item $k$.
- Let $f_1 ... f_r$ represent the sequence of linear transformations along the directed path from $u$ to $v$.
- Then, the rating prediction $\hat{r}^{(v)}_{uk}$ of the rating given by $u$ for item $k$ is:

$$
\hat{r}^{(v)}_{uk} = (f_1 \circ f_2 ... \circ f_r)(r_{vk})
$$

$\hat{r}^{(v)}_{uk}$ is based on the rating of user $v$. The final rating prediction is obatined by computing it over all possible users $v$ that have rated $k$ (within a threshold distance $D$ from $u$) and averaging it.

This approach can work for very sparse matrices because it uses transitivity to predict ratings. 

#### 2.7.3 Item-Item Graphs

Item-item-graph (also called *correlation graph*): a weighted, directed graph $G = (N,A)$.
- If items $i$ and $j$ have both been rated by at least one common user, then both the directed edges $(i,j)$ and $(j,i)$ exist.
- The network is asymetric, since the weights of edges $(i,j)$ and $(j,i)$ are not necessarily the same.

Let $U_i$ be the set of users that have rated $i$ and $U_j$, the set of users that rated $j$. Then, the weight $w_{ij}$ of edge $(i,j)$ can be computed as follows:
1. Initialize the weight to $|U_i \cap U_j|$.
2. Normalize the weights so that the sum of the weights of all outgoing edges of a node are $1$.
3. The result is a graph in which the weights on edges are random walk probabilities.
- Note that the rating values are not used in the construction of the correlation graph, only the number of observed ratings in common between two items.

## Chapter 3: Model-Based Collaborative Filtering

### 3.6 Latent Factor Models

Idea: exploit the high correlation between portions of the rows and columns of data matrices.
- Given the built-in redundancies in the data, the resulting data matrix can be approximated quite well by a *fully specified* low rank matrix, using a small subset of the entries in the original matrix.
- The fully specified low rank approximation matrix usually provides a robust estimation for missing entries.

#### 3.6.1 Geometric Intuition for Latent Factor Models

Assume a ratings matrix with three items, all positively correlated.
- Thus, the 3-dimensional scatterplot of the ratings can be roughly arranged in a 1-dimensional line, which means the original matrix has a rank of approximately $1$, set aside the noisy variations.
- When the $m \times n$ ratings matrix has a rank of $p \ll \min\{m,n\}$ (after removing noisy variations), the data can be approximately represented on a $p$ dimensional hyperplane.
    - In such cases, the missing ratings can be robustly estimated with as few as $p$ specified entries as long as the $p$ dimensional hyperplane is known.

<p align="center">
<img src="./img/geometric-intuition.png" width=500>
</p>

#### 3.6.2 Low-Rank Intuition for Latent Factor Models

First, consider the case in which all entries in ratings matrix $R$ are observed.
- Any $m \times n$ matrix $R$ of rank $k \ll \min\{m,n\}$ can always be expressed as a product of rank-$k$ factors: $R = UV^T$.
    - $U$ is an $m \times k$ matrix, $V$ is an $n \times k$ matrix.
    - Each column of $U$ can be viewed as one of the $k$ basis vectors of the $k$ dimensional column space of $R$, while the $j$-th row of $V$ contains the corresponding coefficients to combine these basis vectors into the $j$-th column of $R$ (and vice versa).

Even when matrix $R$ has rank larger than $k$, it can often be approximately expressed as $R \approx UV^T$.
- The error of this approximation is equal to $\|R-UV^T\|^2$, where $\|\cdot\|^2$ is the sum of the squares of the entries in the resulting *residual matrix* $(R-UV^T)$ (see [Frobenius norm](https://en.wikipedia.org/wiki/Matrix_norm#Frobenius_norm)).
- The residual matrix typically represents the noise in the underlying ratings matrix, which cannot be modeled by the low-rank factors.

#### 3.6.3 Basic Matrix Factorization Principles

The $m \times n$ matrix $R$ is approximately factorized into an $m \times k$ matrix $U$ and an $n \times k$ matrix $V$: $R \approx UV^T$.
- Each column of $U$ (or $V$) is referred to as *latent vector* or *latent component*, while each row of $U$ (or $V$) as *latent factor*.
- The $i$-th row $\overline{u_i}$ of $U$ is a *user factor*, and contains $k$ entries corresponding to the affinity of user $i$ towards the $k$ concepts in the ratings matrix.
- Each row $\overline{v_i}$ of $V$ is an *item factor* and represents the affinity of the $i$-th item towards the $k$ concepts.

Each rating $r_{ij}$ can be approximately expressed as the dot product:

$$
r_{ij} \approx \overline{u_i} \cdot \overline{v_j} = \sum_{s=1}^{k} u_{is} \cdot v_{js}
$$

- Each term in the summation can be viewed as the product of the affinity of user $i$ to concept $s$ and the affinity of item $j$ to concept $s$.
- *The notion of concepts is often not semantically interpretable*.

#### 3.6.4 Unconstrained Matrix Factorization

In this case, no constraints are imposed on the factor matrices $U$ and $V$.
- In [SVD](https://en.wikipedia.org/wiki/Singular_value_decomposition), for instance, $U$ and $V$ must be orthogonal.

*Optimization problem* (fully specified ratings matrix):

$$
\text{Minimize } J = \frac{1}{2}\| R-UV^T \|^2
$$

- For a matrix with missing entries, the objective function is undefined.
    - It needs to be re-written in terms of the observed entries only.

Let $S$ denote the set of all user-item pairs $(i,j)$ in $R$ which are observed, so that $i \in \{1...m\}$ indicates the user and $j \in \{1...n\}$, the item: $S = \{(i,j): r_{is} \text{ is observed}\}$.
- If we can factorize the incomplete matrix $R$ into the fully specified factors $U$ and $V$, then all entries in $R$ can be predicted as $\hat{r}_{ij} = \sum_{s=1}^{k} u_{is} \cdot v_{js}$.
- The difference between the observed and predicted value of a specified entry $(i,j)$ is given by $e_{ij} = (r_{ij} - \hat{r}_{ij}) = r_{ij} - \sum_{s=1}^{k} u_{is} \cdot v_{js}$.

*Modified objective function* (for incomplete ratings matrices):

$$
\text{Minimize } J = \frac{1}{2} \sum_{(i,j) \in S} e_{ij}^{2} = \frac{1}{2} \sum_{(i,j) \in S} \Bigg( r_{ij} - \sum_{s=1}^{k} u_{is} \cdot v_{js} \Bigg)^2
$$

- $u_{is}$ and $v_{js}$ are the unknown variables, which need to be learned to minimize the function.
- Partial derivatives of $J$ w.r.t decision variables $u_{iq}$ and $v_{jq}$:

$$
\begin{align*}
\displaystyle\frac{\partial J}{\partial u_{iq}} & = \displaystyle\sum_{j:(i,j) \in S} \Bigg( r_{ij} - \sum_{s=1}^{k} u_{is} \cdot v_{js} \Bigg) (-v_{jq}) \quad \forall i \in \{1...m\},\ \forall q \in \{1...k\} \\
 & = \displaystyle\sum_{j:(i,j) \in S} (e_{ij}) (-v_{jq}) \quad \forall i \in \{1...m\},\ \forall q \in \{1...k\} \\
\displaystyle\frac{\partial J}{\partial v_{jq}} & = \displaystyle\sum_{i:(i,j) \in S} \Bigg( r_{ij} - \sum_{s=1}^{k} u_{is} \cdot v_{js} \Bigg) (-u_{iq}) \quad \forall j \in \{1...n\},\ \forall q \in \{1...k\} \\
  & = \displaystyle\sum_{i:(i,j) \in S} (e_{ij}) (-u_{iq}) \quad \forall j \in \{1...n\},\ \forall q \in \{1...k\}
\end{align*}
$$

**Gradient descent** (batch update method):

The entire vector of partial derivatives provides the gradient $\overline{\nabla J}$ w.r.t. the vector of $(m \cdot k + n \cdot k)$ decision variables in matrices $U$ and $V$ (in turn denoted as $\overline{VAR}$).
- One can update the entire vector of decision variables as $\overline{VAR} \Leftarrow \overline{VAR} - \alpha \cdot \overline{\nabla J}$, where $\alpha > 0$ is the step size (learning rate).

<p align="center">
<img src="./img/gradient-descent.png" width=500>
</p>

Using matrix representation:
- Error matrix: $E = R - UV^T$ (with unobserved entries set to $0$, thus, a very sparse matrix).
- Updates: 

$$
\begin{align*}
& U \Leftarrow U + \alpha EV \\
& V \Leftarrow V + \alpha E^T U
\end{align*}
$$

**Stochastic Gradient Descent**:

The update can be *stochastically approximated* in terms of the error in a (randomly chosen) observed entry $(i,j)$ as follows:

$$
\begin{align*}
& u_{iq} \Leftarrow u_{iq} - \alpha \cdot \bigg[\frac{\partial J}{\partial u_{iq}}\bigg] \quad \forall q \in\{1...k\} \\
& v_{jq} \Leftarrow v_{jq} - \alpha \cdot \bigg[\frac{\partial J}{\partial v_{jq}}\bigg] \quad \forall q \in\{1...k\}
\end{align*}
$$

- Cycle through the observed entries in $R$ one at a time (in random order) and update only the relevant set of $2 \cdot k$ entries in the factor matrices rather than all $(m \cdot k + n \cdot k)$ entries in the factor matrices.
    - $2\times k$ updates specific for observed entries:
    $$
    \begin{align*}
    & u_{iq} \Leftarrow u_{iq} + \alpha \cdot e_{ij} \cdot v_{jq} \quad \forall q \in\{1...k\}\\
    & v_{jq} \Leftarrow v_{jq} + \alpha \cdot e_{ij} \cdot u_{iq} \quad \forall q \in\{1...k\}
    \end{align*}
    $$
    - Vectorized form:
    $$
    \begin{align*}
    & \overline{u_i} \Leftarrow \overline{u_i} + \alpha e_{ij} \overline{v_j} \\
    & \overline{v_j} \Leftarrow \overline{v_j} + \alpha e_{ij} \overline{u_i}
    \end{align*}
    $$

> "In practice, faster convergence is achieved by the stochastic gradient descent method as compared to the batch method, although the convergence is much smoother in the latter." (P. 99)

<p align="center">
<img src="./img/stochastic-gradient-descent.png" width=500>
</p>

Learning rate:
- A typical value is a small constant, such as $\alpha = 0.005$.
- An approach that is more effective in speeding up convergence and avoiding local minima is to use the [bold driver algorithm](https://media.ed.ac.uk/media/%E2%80%9CBold+Driver%E2%80%9D+Gradient+Descent/1_813trhda) to select $\alpha$ adaptatively at each iteration.

**Regularization**:

(P. 100)

## Chapter 7: Evaluating Recommender Systems

### 7.1 Introduction

Online evaluation:
- User reactions are measured in view of presented recommendations. Ex.: conversion rate of users clicking on recommended articles.
- Given the necessity of user participation, it is seldom feasible to use it in benchmarking or research. 

Offline evaluation:
- Due to the usage of historical data, provides more flexibility and less cost.
- By far the most common method in reseaerch and benchmarking.

<u>Designing evaluation methods</u>:
- *Evaluation goals*: although accuracy is the most important part of evaluation, it is also important to take into account dimensions such as novelty, trust, coverage, and serendipity.
- *Experimental design issues*: it is important neither to underestimate nor overestimate the accuracy. For instance, if the same set of ratings is used for model construction and accuracy evaluation, the accuracy will be overestimated.
- *Accuracy metrics*: recommender systems can be evaluated in terms of the accuracy of a rating or of ranking the items.

### 7.2 Evaluation Paradigms

#### 7.2.1 User Studies

-Users are recruited and asked to interact with the recommender system.
- User feedback is collected before and after interaction. Information is also collected during interaction.
- Data is used to infer how the users like the system.
- Limitations:
    - The user's awareness about testing the system might bias their choices and actions.
    - It is difficult and expensive to recruit large cohorts of users for the evaluation.

#### 7.2.2 Online Evaluation

- Similar to user studies, but the users are ofter real users interacting with a fully deployed system.
- This approach is usually less susceptible to bias.
- A very typical metric used to measure the effectiveness of the recommender system on users is the *conversion rate*: the frequency in which a user selects the recommended article.
- [A/B testing](https://en.wikipedia.org/wiki/A/B_testing):
    1. Segment the users into two groups A and B.
    2. Use one algorithm for group A and another one for group B for a period of time, while keeping other conditions across the two groups as similar as possible.
    3. Compare the conversion rate of the two groups.

#### 7.2.3 Offline Evaluation with Historical Data Sets

- Main advantage of using historical data sets: they do not require access to a large user base.
- One can easily use multiple data sets from various domains to test the generalizability of the recommender system.
- The main disadvantage is that offline evalautions do not measure the actual propensity of the user to react to the recommender system in the future.

### 7.3 General Goals of Evaluation Design

#### 7.3.1 Accuracy

Let $R$ be the ratings matrix in which $r_{uj}$ is the known rating of user $u$ for item $j$.
- Given that $\hat{r}_{uj}$ is the estimate of the recommendation algorithm, then, the entry-specific error of the estimation is $e_{uj} = r_{uj} - \hat{r}_{uj}$.
- The overall errors is the average of the entry-specific errors in terms of absolute or squared values.
- If the system outputs a ranking rather than specific ratings, is evaluate with different methods.

**Components of accuracy evaluation**:
1. Designing the accuracy evaluation: if $S is the set of observed entries in the ratings matrix, then a small subset $E \subset S$ is used for evaluation and $S - E$ is used for training.
2. Accuracy metrics: considering the entry-specific error for a rating $e_{uj} = r_{uj} - \hat{r}_{uj}$, the overall error over the set $E of entries can be computed
- Using the [mean squared error](https://en.wikipedia.org/wiki/Mean_squared_error) (MSE): $MSE = \displaystyle\frac{\displaystyle\sum_{(u,j) \in E} e^{2}_{uj}}{|E|}$.
- Or its square root, the [root mean square error](https://en.wikipedia.org/wiki/Root_mean_square_deviation) (RMSE): $RMSE = \sqrt{MSE}$. 

#### 7.3.2 Coverage

Coverage: the ability of a recommender system to recommend a certain proportion of the items or to a certain portion of the users.
- *User-space coverage*: fraction of users for which at least $k$ ratings may be predicted. $k$ is the expected size of the recommendation list.
    - Any algorithm can provide full coverage by simply predicting random ratings for user-item combinations whose ratings it cannot predict.
    - For that reason, user-space coverage needs to be evaluated in terms of the trade-off between accuracy and coverage.
- *Item-space coverage*: fraction of items for which the ratings of at least $k$ users can be predicted. Most used definition, though, is <u>catalog coverage</u>, specifically suited for recommendation lists.
    - Let $T_u$ represent the list of top $k$ items recommended to user $u \in \{1...m\}$, the catalog coverage is the fraction of items recommended to at least one user: $CC = \displaystyle\frac{\Bigg|\displaystyle\bigcup_{u=1}^{m} T_u \Bigg|}{n}$.

#### 7.3.3 Confidence and Trust

Confidence measures the system's faith in the recommendation, trust measures the user's faith in the evaluation.

Recommender systems may report ratings together with confidence estimates, for instance, a confidence interval on the range of predicted ratings.

The simplest way to measure trust is to conduct user surveys during the experiments in which the users are explicitly queried about their trust in the results. 

#### 7.3.4 Novelty

Novelty evaluates the likelihood of a recommender system to give recommendations to the user that they are not aware of, or that they have not seen before.

It is possible to approximately evaluate novelty with offline methods, as long as time stamps are available with ratings.
- One can remove from the training data all ratings created after time $t_0$.

#### 7.3.5 Serendipity

Serendipity is a measure of the level of surprise  in successful recommendations.
- All serendipitious recommendations are novel, but the converse is not always true.

Ways of measuring:
1. Online methods: the recommender system collects user feedback both on how useful and how *unexpected*  a recommendation is. The fraction of recommendations which are both useful and non-obvious can be used as a measure of serendipity.
2. Offline methods: one can use a primitive recommender system, with a high propensity for obvious recommendations, as a benchmark of non-serendipitious recommendation.

#### 7.3.6 Diversity

Diversity implies that the set of proposed recommendations *within a single recommended list* should be as diverse as possible.

Diversity can be measured in terms of the content-centric similarity between pairs of items.
- Ex.: the vector-space representation of each item description can be used for the similarity computation. Lower similarity indicate greater diversity.

#### 7.3.7 Robustness and Stability

> "A recommender system is stable and robust when the recommendations are not significantly affected in the presence of attacks such as fake ratings or when the patterns in the data evolve significantly over time." (p. 235)

#### 7.3.8 Scalability

Measures for determining the scalability of a system:
1. *Training time*: the overall time for training a model (usually offline).
2. *Prediction time*: the time the model takes for generating a recommendation (which determines the latency with which the user perceives the system).
3. *Memory requirements*: When the ratings matrices are large, it is sometimes a challenge to hold the entire matrix in the main memory.

### 7.4 Design Issues in Offline Recommender Evaluation

To avoid overestimating the accuracy by using the same entries for training and evaluating, the data is usually divided into three parts:
1. <u>Training data</u>: used to build the training model. Can be used across multiple models to select the one that works best.
2. <u>Validation data</u>: used for model selection and parameter tuning. If multiple models have been built with the same training data, the validation data are used to determine the accuracy of each model and select the best one.
3. <u>Testing data</u>: used to asses the accuracy of the final (tuned) model, *only once at the very end of the process*, to avoid [data leakage](https://en.wikipedia.org/wiki/Leakage_(machine_learning)).

### 7.5 Accuracy Metrics in Offline Evaluation

#### 7.5.1 Measuring the Accuracy of Ratings Prediction

Let $S$ be the set of observed entries, and $E \subset S$ the set of entries in the test set used for evaluation.
- Each entry in $E is a user-item index pair of the form $(u,j)$ corresponding to a position in the ratings matrix.

Let $r_{uj}$ be the value of the (hidden) rating of entry $(u,j) \in E$.
- Let $\hat{r}_{uj}$ be the predicted rating of the entry $(u,j)$.
- The entry-specific error is given by $e_{uj} = r_{uj} - \hat{r}_{uj}$.

**Mean squared error** (MSE):

$$
MSE = \displaystyle\frac{\displaystyle\sum_{(u,j) \in E} e^2_{uj}}{|E|}
$$

**Root mean squared error** (RMSE):

$$
RMSE = \sqrt{\displaystyle\frac{\displaystyle\sum_{(u,j) \in E} e^2_{uj}}{|E|}}
$$

RMSE tends to penalize disproportionately large errors, because of the squared term in the summation.

**Mean absolute error** (MAE):

$$
MAE = \displaystyle\frac{\displaystyle\sum_{(u,j) \in E} |e_{uj}|}{|E|}
$$

MAE does *not* penalize disproportionately penalize large errors.

**Normalized RMSE and MAE** (NRMSE, NMAE):

$$
NRMSE = \displaystyle\frac{RMSE}{r_{max} - r_{min}} \quad
NMAE = \displaystyle\frac{MAE}{r_{max} - r_{min}}
$$

where $r_{max}$ and $r_{min}$ are the maximum and minimum observed ratings, respectively.

The normalized values of RMSE and MAE always lie in the range $(0,1)$, and therefore more interpretable and appropriate to use while comparing different data sets with varying scales of ratings.

#### 7.5.2 Evaluating Ranking via Correlation

Rank Correlation Coefficients:
1. [Spearman rank correlation coefficient](https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient):
    - Rank all items in both the recommender's prediction and the ground truth and compute Pearson correlation coefficient.
    - Computed values range in $(-1, +1)$ and larger positive values are desirable.
    - It is specific to user $u$ and can be averaged over all users to obtain a global value.
2. [Kendall rank correlation coefficient](https://en.wikipedia.org/wiki/Kendall_rank_correlation_coefficient):
    - For each pair of items $j,k$, compute the credit $C(j,k)$ by comparing the predicted ranking with the ground-truth ranking.
    $$
    C(j,k) =\begin{cases}
    +1 & j, k \text{ concordant (in the same relative order)} \\
    -1 & j, k \text{ discordant (in a different relative order)} \\
    0 & j, k \text{ tied}
    \end{cases}
    $$
    - The coefficient $\tau_{u}$, specific to user $u$, is computed as:
    $$
    \tau_{u} = \displaystyle\frac{\displaystyle\sum_{j < k}C(j,k)}{|I_u| \cdot (|I_u| - 1) / 2}
    $$
    - The user-specific value of $\tau_u$ can be averaged over all users to obtain a global measure.

#### 7.5.3 Evaluating Ranking via Utility

Let $I_u$ be the set of items rated by user $u$ (kept hidden from the recommender system before evaluation).
- For any item $j \in I_u$, its *rating-based* utility is to the user is assumed to be $\max\{r_{uj} - C_u, 0\}$, where $C_u$ is a break-even (neutral) rating for user $u$ (say, its mean rating).
- The *ranking-based* utility of the item is $2^{-(v_j -1)/\alpha}$, where $v_j$ is the rank of item $j$ and $\alpha$ is a half-life parameter.
- The utility $F(u,j)$ of item $j \in I_u$ to user $u$ is defined as the product of both utilities:

$$
F(u,j) = \displaystyle\frac{\max\{r_{uj} - C_u, 0\}}{2^{(v_j - 1)/\alpha}}
$$

- The R-score for user $u$ is the sum of $F(u,j)$ over all hidden ratings in $I_u$:

$$
\text{R-score}(u) = \displaystyle\sum_{j \in I_u,\ v_j \leq L} F(u,j)
$$

where $L < n$ is the size of the recommendation list (expected to be less than the number of items).

- The overall R-score is the sum over all users:

$$
\text{R-score} = \displaystyle\sum_{u=1}^{m} \text{R-score}(u)
$$

**Discounted Cumulative Gain** (DCG):

$$
DCG = \frac{1}{m}\sum_{u=1}^{m} \sum_{j \in I_u} \frac{g_{uj}}{\log_2(v_j + 1)} 
$$

where $g_{uj}$ represents the utility (or gain) of item $j$ for user $u$.
- It is usually set to an exponential function of the relevance $rel_{uj}$: $g_{uj} = 2^{rel_{uj}} - 1$.
- For a recommended list, compute the inner summation over $v_j \leq L$.

The **normalized discounted cumulative gain** (NDCG) is the ratio of DCG to its ideal value IDCG (DCG computed over the ground truth rankings):

$$
NDCG = \frac{DCG}{IDCG}
$$

**Average Reciprocal Hit Rate** (ARHR):

Designed for implicit feedback data sets, in which $r_{uj} \in \{0,1\}$. For user $u$:

$$
ARHR(u) = \sum_{j \in I_u} \frac{r_{uj}}{v_{j}}
$$

- For recommendation lists, compute the summation over $v_j \leq L$.

The global value is the average over all users:

$$
ARHR = \frac{1}{m} \sum_{u=1}^{m} ARHR(u)
$$

- Also known as the **mean reciprocal rank** (MRR).

**Mean Average Precision** ([MAP](https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)#Mean_average_precision)): the fraction of relevant items in a recommended list of length $L$ for a user.

#### 7.5.4 Evaluating Ranking via Receiver Operating Characteristic

**Precision-recall curve**:

For any given size $t$ of a recommended list, the set of recommended items is $\mathcal S (t)$. Let $\mathcal G$ be the true set of relevant items (ground-truth positives) consumed by the user.

*Precision* is then defined as the *percentage of recommended items that turn out to be relevant*:

$$
\text{Precision}(t) = 100 \cdot \frac{|\mathcal S(t) \cap \mathcal G|}{|\mathcal S(t)|}
$$

*Recall* (also known as *True Positive Rate*, or TPR) is defined as the *percentage of ground-truth positives that have been recommended as positive* in a list of size $t$:

$$
\text{Recall}(t) = TPR(t) = 100 \cdot \frac{|\mathcal S(t) \cap \mathcal G|}{|\mathcal G|}
$$

*F1-score* is the harmonic mean of precision and recall:

$$
F_1(t) = \frac{2 \cdot \text{Precision}(t) \cdot \text{Recall}(t)}{\text{Precision}(t) + \text{Recall}(t)}
$$

The *False Positive Rate* is the *percentage of ground-truth **negatives*** hat have been recommended*:

$$
FPR(t) = 100 \cdot \frac{|\mathcal S(t) - \mathcal G|}{|\mathcal U - \mathcal G|}
$$

where $\mathcal U$ represents the universe of all items (consequently, $\mathcal U - \mathcal G$ represents all negatives).

**Receiver Operating Characteristic (ROC) curve**:

The ROC curve is obtained by plotting the FPR on the x-axis and the TPR on the y-axis for varying values of $t$.
- End points of the curve are always going to be $(0,0)$ and $(100, 100)$.
- A random method is expected to exhibit performance along the diagonal line connecting these points.
- The area under the ROC curve (also known as AUC) provides a concrete quantitative evaluation of the effectiveness of a particular method.

<div align="center">
  <img src="./img/roc-curve.png" width="500" alt="ROC Curve">
  <br>
  <sub>Source: <a href="https://www.geeksforgeeks.org/machine-learning/auc-roc-curve/">GeeksforGeeks</a>.</sub>
</div>

### 7.6 Limitations of Evaluation Measures

[Selection bias](https://en.wikipedia.org/wiki/Selection_bias) (or [Missing Not At Random](https://en.wikipedia.org/wiki/Missing_data#Missing_not_at_random)): "the fact that a particular user has chosen not to rate a particular item thus far has a significant impact on what her rating would be if the user were forced to rate all items".
- It can lead to an incorrect relative evaluation of algorithms.
- Possible solutions:
    - To not select missing ratings at random, but select test ratings based on their likelihood to be rated in the future.
    - To not divide ratings at random between training and test, but rather *temporally* with the more recent ratings in the test data.
    - To correct the bias by modeling it in the ratings distribution within evaluation measures. 

(BACK TO CHAPTER 3)