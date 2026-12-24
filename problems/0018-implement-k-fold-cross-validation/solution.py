import numpy as np
from typing import List, Tuple

def k_fold_cross_validation(
    n_samples: int, 
    k: int = 5, 
    shuffle: bool = True
    ) -> List[Tuple[List[int], List[int]]]:
    """
    Generate train/test index splits for k-fold cross-validation.
    
    Args:
        n_samples: Total number of samples in the dataset
        k: Number of folds (default 5)
        shuffle: Whether to shuffle indices before splitting (default True)
    
    Returns:
        List of (train_indices, test_indices) tuples
    """
    # create indices 0 to n_samples - 1
    indices = np.arange(n_samples)

    # optionally shuffle the indices
    if shuffle:
        np.random.shuffle(indices)

    # base fold size and reminder
    chunk_size = n_samples // k
    reminder = n_samples % k 

    # list to store the (train, test) index pairs
    folds = []

    # track the start position of the current test fold
    start = 0

    # loop over each fold 
    for i in range(k):
        
        # first remainder folds get one extra sample
        fold_size = chunk_size + (1 if i < reminder else 0)

        # the current fold is the test set
        test_indices = indices[start:start + fold_size]
        
        # all other indices form the training set
        if start == 0:
            
            # f the test fold is at the very beginning,  # train is everything after it
            train_indices = indices[fold_size:]
        elif start + fold_size == len(indices):
            
            # if the test fold is at the very end, train # is everything before it
            train_indices = indices[:start]

        else:
            # otherwise, concatenate the indices before
            # and after the test fold
            train_indices = np.concatenate([
                indices[:start],
                indices[start + fold_size:]
            ])


        # convert to python lists and append
        folds.append((
            train_indices.tolist(),
            test_indices.tolist()
        )) 

        # move the start pointer forward    
        start += fold_size

    # return the list of folds
    return folds
