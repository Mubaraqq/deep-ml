import numpy as np

def elbow_wcss(X: np.ndarray, k_values: list, max_iters: int = 100) -> list:
    """
    Compute WCSS (inertia) for each k in k_values using K-Means.

    Args:
        X: Data of shape (n_samples, n_features)
        k_values: List of cluster counts to evaluate
        max_iters: Maximum number of Lloyd iterations

    Returns:
        List of WCSS values (rounded to 4 decimals), one per k
    """
    # convert X to a float numpy array so distance math works cleanly
    X = np.asarray(X, dtype=float)

    # store wcss result for each k in k_values, in same order
    wcss_list = []

    # loop over each candidate number of cluster
    for k in k_values:
        # rule 1: initialize centroids as the first k rows of X
        # .copy() prevents modifying the original X rows later
        centroids = X[:k].copy()

        # track previous assignments so we can track convergence 
        prev_assignments = None

        # run lloyd iterations up to max_iters
        for _ in range(max_iters):
            # rule 2a: assign each point to the nearest centroid
            # using squared Euclidean distance
            # X[:, np.newaxis, :] has shape (n_samples, 1, n_features)
            # centroids[np.newaxis, :, :] has shape (1, k, n_features)
            # broadcasting gives shape (n_samples, k, n_features)
            diffs = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]

            # sum squared differences across features -> shape (n_samples, k)
            sq_dists = np.sum(diffs ** 2, axis=2)

            # assign each point to the nearest centroid
            assignments = np.argmin(sq_dists, axis=1)

            # rule 3: stop early when assignments do not change between two consecutive iterations
            if prev_assignments is not None and np.array_equal(assignments, prev_assignments):
                break
            
            # rule 2b: recompute each centroid as the mean of assigned points
            for j in range(k):
                # boolean mask for points assigned to cluster j
                mask = (assignments == j)

                # if cluster j has at least one point, update its centroid
                if np.any(mask):
                    centroids[j] = X[mask].mean(axis=0)

                # rule 2c: if a cluster is empty, leave its centroid unchanged
                # (nothing to do here)

            # save current assignments for convergence check on next iteration
            prev_assignments = assignments

        
        # rule 4: compute WCSS using the final assignments and centroids
        # for each point, difference between point and its assigned centroid
        final_diffs = X - centroids[assignments]
    
        # sum of squared distances across all points and features
        wcss = np.sum(final_diffs ** 2)

        # round to 4 decimals and append to results
        wcss_list.append(round(float(wcss), 4))

    # return WCSS values in the same order as k_values
    return wcss_list


