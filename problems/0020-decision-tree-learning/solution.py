import math
from collections import Counter

def calculate_entropy(labels: list) -> float:
    """Calculate the entropy of a list of labels."""
    total = len(labels)
    counts = Counter(labels)
    return -sum((count / total) * math.log2(count / total) for count in counts.values())

def calculate_information_gain(examples: list[dict], attr: str, target_attr: str) -> float:
    """Calculate the information gain of splitting on attr."""

    # base entropy
    base_entropy = calculate_entropy([example[target_attr] for example in examples])

    # split on attr
    subsets = {}
    for example in examples:
        val = example[attr]
        if val not in subsets:
            subsets[val] = []
        subsets[val].append(example)
    
    # calculation of information gain 
    weighted_entropy = sum(len(subset) / len(examples) * calculate_entropy([example[target_attr] for example in subset]) for subset in subsets.values())

    return base_entropy - weighted_entropy

def majority_class(examples: list[dict], target_attr: str) -> str:
    """Return the majority class. Break ties alphabetically."""
    counts = Counter([example[target_attr] for example in examples])
    return counts.most_common(1)[0][0]

def learn_decision_tree(examples: list[dict], attributes: list[str], target_attr: str) -> dict:
    """Build a decision tree using the ID3 algorithm."""
    labels = [example[target_attr] for example in examples]

    if len(set(labels)) == 1:
        return labels[0]
    
    if not attributes:
        return majority_class(examples, target_attr)

    best_attr = max(attributes, key=lambda attr: calculate_information_gain(examples, attr, target_attr))

    tree = {best_attr: {}}
    remaining_attrs = [attr for attr in attributes if attr != best_attr]

    subsets = {}
    for example in examples:
        val = example[best_attr]
        if val not in subsets:
            subsets[val] = []
        subsets[val].append(example)

    for val, subset in subsets.items():
        tree[best_attr][val] = learn_decision_tree(subset, remaining_attrs, target_attr)

    return tree
    