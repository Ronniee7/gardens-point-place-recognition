
import torch
import torch.nn.functional as F


def cosine_distance(features_a, features_b):
    """
    Cosine distance:
    0 means identical direction.
    Larger values indicate less similarity.
    """

    a = features_a.unsqueeze(0)
    b = features_b.unsqueeze(0)

    similarity = F.cosine_similarity(a, b).item()

    return 1.0 - similarity


def euclidean_distance(features_a, features_b):
    """
    Euclidean distance between two feature vectors.
    """

    return torch.dist(
        features_a,
        features_b,
        p=2
    ).item()


def normalized_euclidean_distance(features_a, features_b):
    """
    Euclidean distance after L2 normalization.
    """

    a = F.normalize(features_a, p=2, dim=0)
    b = F.normalize(features_b, p=2, dim=0)

    return torch.dist(a, b, p=2).item()
