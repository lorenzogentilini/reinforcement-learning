import numpy as np

class Welford:
    def __init__(self):
        self.count = 0
        self.shape = None
        self.m     = None
        self.s     = None

    @property
    def mean(self):
        return self.m

    @property
    def sample_variance(self):
        return self.getvar(index_ = 1)

    @property
    def population_variance(self):
        return self.getvar(index_ = 0)

    def add(self, element_):
        if self.shape is None:
            # Initialize If Not Yet
            self.shape = element_.shape
            self.m     = np.zeros(element_.shape)
            self.s     = np.zeros(element_.shape)
        else:
            # Argument Check if Already Initialized
            assert element_.shape == self.shape

        # Welford Algorithm
        self.count += 1

        delta   = element_ - self.m
        self.m += delta/(self.count)
        self.s += delta*(element_ - self.m)

    def getvar(self, index_):
        if self.count <= 0:
            return None
        
        if self.count <= index_:
            return np.full(self.shape, np.nan)
        else:
            return self.s/(self.count - index_)
        