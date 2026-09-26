#!/usr/bin/env python3

import signal as sg
sg.signal(sg.SIGINT, sg.SIG_DFL)

import os
import sys
sys.path.append ( \
                    os.path.split   ( \
                                        os.path.dirname(sys.path[0])
                                    )[0]
                )

import pickle
import numpy as np

class Welford:
    def __init__(self):
        self.count = 0
        self.shape = None
        self.m     = None
        self.s     = None

    def reset(self):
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
    
    def load(self, path_):
        if os.path.exists(path_):
            data       = pickle.load(open(path_ + "/welford.pkl", "rb"))
            self.shape = data["shape"]
            self.count = data["count"]
            self.m     = data["m"    ]
            self.s     = data["s"    ]

    def save(self, path_):
        if not os.path.exists(path_):
            os.makedirs(path_, exist_ok = True)

        pickle.dump ( \
                        { \
                            "shape": self.shape,
                            "count": self.count,
                            "m"    : self.m,
                            "s"    : self.s
                        },
                        open(path_ + "/welford.pkl", "wb")
                    )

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
