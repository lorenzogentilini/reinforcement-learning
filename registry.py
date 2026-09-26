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

class Registry(object):
    def __init__(self, name_):
        self.name       = name_
        self.dictionary = dict()

    def add(self, module_):
        if module_.__name__ in self.dictionary:
            raise KeyError('{} Already Registered in {}'.format(module_.__name__, self.name))
        
        # Add New Module to Dictionary
        self.dictionary[module_.__name__] = module_

        return module_

    def build(self, module_, config_ = {}):
        arguments = config_.copy()

        if isinstance(module_, str):
            if module_ not in self.dictionary:
                raise KeyError('{} Not in the {} Registry'.format(module_, self.name))
            
            # Everything OK - Return the Module
            return self.dictionary[module_](**arguments)
        else:
            raise TypeError('Module Must Be a String')

# Add a New Registry
environments = Registry('environments')
agents       = Registry('agents'      )
