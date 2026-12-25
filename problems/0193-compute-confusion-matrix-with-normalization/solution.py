import numpy as np

def compute_confusion_matrix(y_true, y_pred, num_classes, normalize=None, round_decimals=4):
    """
    Compute a KxK confusion matrix with optional normalization.

    Args:
        y_true: Iterable of true labels in [0, K-1]
        y_pred: Iterable of predicted labels in [0, K-1]
        num_classes: K, number of classes
        normalize: None | 'true' | 'pred' | 'all'
        round_decimals: decimals to round when normalization is applied

    Returns:
        list[list[int|float]] confusion matrix
    """

    # create an empty KxK matrix of integer zeros
    # rows = actual class, col = predicted class
    cm = np.zeros((num_classes, num_classes), dtype=int)

    # tally the pair 
    # for each (true_label, predicted_label) pair,
    # goto row = true_label and col = predicted_labe and 
    # add 1 to that cell
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    # apply nomalization if requested
    # (if normalize is none, we skip this step and 
    #   keep row counts)
    if normalize == 'true':
        # true normalization divide each row by its
        # row_sum
        # row_sum = total sample for that actual class
        # this shows recall-style proportions per 
        # actual class
        row_sum = cm.sum(axis=1, keepdims=True)

        # convert to float and use np.divide with out=cm
        # so positions where row_sums == 0 stay 0 
        # (no garbage values)
        # rows with sum zero stays all zero
        cm = cm.astype(float)
        cm = np.divide(cm, row_sum, where=row_sum != 0)

        # round to requested decimal places
        cm = np.round(cm, round_decimals)

    elif normalize == 'pred':
        # pred normalization divide each column by 
        # its column sum.
        # column_sum = total samples predicted as 
        # that class.
        # this shows precision-style proportions
        # per predicted class.
        col_sums = cm.sum(axis=0, keepdims=True)
        cm = cm.astype(float)
        cm = np.divide(cm, col_sums, where=col_sums != 0)
        cm = np.round(cm, round_decimals)

    elif normalize == 'all':
        # all normalization: divide the entire matrix 
        # by total sample count.
        total = cm.sum()
        
        # avoid division by zero if the matrix is empty.
        if total != 0:
            cm = cm.astype(float) / total

        cm = np.round(cm, round_decimals)

    
    # return as a Python list of lists
    # (not a NumPy array).
    return cm.tolist()


    pass
