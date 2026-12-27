import numpy as np

def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Calculate the Silhouette Score for clustering evaluation.
    
    X: shape (n_samples, n_features) - data points
    labels: shape (n_samples,) - cluster label for each point
    
    Returns: silhouette score (float between -1 and 1)
    """
    # convert inputs to numpy array
    X = np.array(X)
    lables = np.array(labels)

    # get the unique cluster lables
    unique_labels = np.unique(labels)

    # edge case 1: only one cluster, no other to compare againts
    if len(unique_labels) <= 1:
        return 0.0

    # edge case 2: every point is its own cluster 
    if len(unique_labels) == len(X):
        return 0.0

    # list to store the silhouette coefficient for each sample
    silhouette_values = []

    # loop over each sample i
    for i in range(len(X)):
        # points in the same cluster as sample i
        same_cluster = X[labels == labels[i]]

        # exclude sample i itself (match by row equality)
        same_others = same_cluster[~np.all(same_cluster == X[i], axis=1)]

        # edge case 3: sample i is the only member of its cluster
        if len(same_others) == 0:
            silhouette_values.append(0.0)
            continue

        # a(i): mean dist from i to all other point in its own cluster 
        a_i = np.mean(np.linalg.norm(same_others - X[i], axis=1))

        # b(i): min mean dist to another class
        b_i = np.inf # start with infinity so any real mean will be smaller 

        # for each other class
        for c in unique_labels:
            if c == labels[i]:
                continue # skip i's cluster

            # all points in cluster c
            other_cluster = X[labels == c]

            # mean euclidean dist from i to point in cluster c
            mean_dist = np.mean(np.linalg.norm(other_cluster - X[i], axis=1))

            # keep the min across other clusters
            if mean_dist < b_i:
                b_i = mean_dist

        # compute silhouette coefficient; s(i) = b - a / max(a, b)
        denom = max(a_i, b_i)
        if denom > 0:
            s_i = (b_i - a_i) / denom 
        else:
            s_i = 0.0

        silhouette_values.append(s_i)

    # return overall silhouette_score = mean of all per sample coefficient 
    return round(float(np.mean(silhouette_values)), 4)
    
