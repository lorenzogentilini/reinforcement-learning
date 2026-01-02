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
    def __init__(self_):
        self_.count = 0
        self_.shape = None
        self_.m     = None
        self_.s     = None

    def reset(self_):
        self_.count = 0
        self_.shape = None
        self_.m     = None
        self_.s     = None
        
    @property
    def mean(self_):
        return self_.m

    @property
    def sample_variance(self_):
        return self_.getvar(index_ = 1)

    @property
    def population_variance(self_):
        return self_.getvar(index_ = 0)
    
    def load(self_, path_):
        if os.path.exists(path_):
            data        = pickle.load(open(path_ + "/welford.pkl", "rb"))
            self_.shape = data["shape"]
            self_.m     = data["m"    ]
            self_.s     = data["s"    ]

    def save(self_, path_):
        if not os.path.exists(path_):
            os.makedirs(path_, exist_ok = True)

        pickle.dump ( \
                        { \
                            "shape": self_.shape,
                            "m"    : self_.m,
                            "s"    : self_.s
                        },
                        open(path_ + "/welford.pkl", "wb")
                    )

    def add(self_, element_):
        if self_.shape is None:
            # Initialize If Not Yet
            self_.shape = element_.shape
            self_.m     = np.zeros(element_.shape)
            self_.s     = np.zeros(element_.shape)
        else:
            # Argument Check if Already Initialized
            assert element_.shape == self_.shape

        # Welford Algorithm
        self_.count += 1

        delta   = element_ - self_.m
        self_.m += delta/(self_.count)
        self_.s += delta*(element_ - self_.m)

    def getvar(self_, index_):
        if self_.count <= 0:
            return None
        
        if self_.count <= index_:
            return np.full(self_.shape, np.nan)
        else:
            return self_.s/(self_.count - index_)
