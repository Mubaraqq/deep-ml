def macro_f1(y_true: list, y_pred: list) -> float:
    """
    Compute the Macro F1 score over all classes appearing in y_true or y_pred.
    Returns a single float.
    """
    # get the union of all classes in y_true and y_pred
    classes = set(y_true) | set(y_pred)

    # this lis will score the f1 for each class
    f1_scores = []

    # loop over each class label c
    for c in classes:
        # initialize one-vs-rest counts for this class
        tp = fp = fn = 0

        # scan every true and pred pair
        for t, p in zip(y_true, y_pred):
            if t == c and p == c:
                # correctly predicted class c
                tp += 1
            elif t == c and p != c:
                # true was c but predicted another class 
                fn += 1
            elif t != c and p == c:
                # pred c but true was another class
                fp += 1
                
        # compute precision and recall safely
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        # compute f1 safely
        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0
            
        # store the class f1
        f1_scores.append(f1)
    
    # macro_f1 = unweighted average of all
    # per-class f1_scores
    return sum(f1_scores) / len(f1_scores)



