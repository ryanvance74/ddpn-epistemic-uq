from enum import Enum


class AcceleratorType(Enum):
    cpu = "cpu"
    gpu = "gpu"
    mps = "mps"
    auto = "auto"


class HeadType(Enum):
    GAUSSIAN = "gaussian"
    LOG_GAUSSIAN = "log_gaussian"
    POISSON = "poisson"
    DOUBLE_POISSON = "double_poisson"
    DOUBLE_POISSON_LAPLACE_KFAC = "double_poisson_laplace_kfac"
    NEGATIVE_BINOMIAL = "negative_binomial"
    POISSON_GLM = "poisson_glm"
    NEGATIVE_BINOMIAL_GLM = "negative_binomial_glm"
    DOUBLE_POISSON_GLM = "double_poisson_glm"
    FAITHFUL_GAUSSIAN = "faithful_gaussian"
    LOG_FAITHFUL_GAUSSIAN = "log_faithful_gaussian"
    NATURAL_GAUSSIAN = "natural_gaussian"
    DOUBLE_POISSON_SGMCMC = "double_poisson_sgmcmc"
    DOUBLE_POISSON_HMC = "double_poisson_hmc"


class OptimizerType(Enum):
    ADAM = "adam"
    SGD = "sgd"
    ADAM_W = "adam_w"


class LRSchedulerType(Enum):
    COSINE_ANNEALING = "cosine_annealing"


class BetaSchedulerType(Enum):
    COSINE_ANNEALING = "cosine_annealing"
    LINEAR = "linear"


class DatasetType(Enum):
    TABULAR = "tabular"
    IMAGE = "image"
    TEXT = "text"


class ImageDatasetName(Enum):
    MNIST = "mnist"
    COCO_PEOPLE = "coco_people"


class TextDatasetName(Enum):
    REVIEWS = "reviews"
